"""Phase 1 report: data platform + event-driven backtester + overfitting statistics.

For each curated universe (A nifty / B sp500 / C global-USD):

1. **Engine validation (exit gate)** - 1/N and min-variance are run through
   three independent implementations: the share-based event engine (close
   execution, execution sizing, flat 10 bps), the vectorised reference
   engine and the Phase 0 weight simulator. Daily returns must agree to
   1e-9 on the single-exchange universes A and B. (C trades each leg on its
   own exchange's sessions, which weight engines cannot express; its
   difference is reported for information.)
2. **Headline backtests** - the 10-configuration classical family through the
   event engine with realistic settings: next-session open, orders sized at
   decision, commission + half-spread + square-root impact.
3. **Cost sensitivity** - 0x / 0.5x / 1x / 2x the cost model.
4. **Survivorship** - equal weight / min-variance on the point-in-time
   universe vs. on "today's top-K" held over the whole history.
5. **Overfitting statistics** across the family - PBO (CSCV), deflated
   Sharpe of the best configuration, Hansen SPA vs equal weight and vs the
   index, and the CPCV path distribution of "pick the in-sample best".

Usage::

    pfo-phase1 --source curated                 # after pfo-download + pfo-curate
    pfo-phase1 --source synthetic --quick       # offline smoke run (CI)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from pfo.backtest import metrics as M
from pfo.backtest import stats as S
from pfo.backtest.costs import LinearCostModel, MarketImpactCostModel, ProportionalCostModel
from pfo.backtest.cpcv import cpcv_select_best
from pfo.backtest.engine import simulate
from pfo.backtest.events import EngineConfig, EngineInputs, EventResult, run_events
from pfo.backtest.reference import reference_backtest
from pfo.backtest.runner import decision_rows, strategy_family, target_schedule
from pfo.data.curate import CuratedData, curate, load_curated, save_curated
from pfo.data.universes import CURATED
from pfo.strategies.classical import EqualWeight, MinVariance

GATE_TOL = 1e-9
SINGLE_EXCHANGE = ("A", "B")
COST_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0)


def _metrics(res: EventResult, n_boot: int, seed: int) -> dict[str, Any]:
    r = res.net_returns
    out = M.summary(r, res.turnover, res.costs)
    lo, hi = M.sharpe_confidence_interval(r, n_boot=n_boot, seed=seed)
    out.update({"sharpe_ci_95": [lo, hi], "psr_0": S.probabilistic_sharpe_ratio(r),
                "forced_exits": len(res.forced_exits), "min_cash_frac": res.min_cash_frac})
    return out


def validation_inputs(d: CuratedData) -> tuple[EngineInputs, pd.DataFrame]:
    """Inputs for the engine-mechanics check: prices carried after a series ends.

    Delisting policy (the event engine's suspension / forced exit) is not
    expressible in weight engines and is unit-tested separately; carrying the
    last price gives all three engines the same economic input.
    """
    close = d.close.ffill()
    inp = EngineInputs.from_curated(d)
    opened = np.column_stack([d.calendar[f"open_{ex}"].to_numpy(bool) for ex in inp.exchange])
    inp.close = close.to_numpy(float)
    inp.open = inp.close.copy()
    inp.session = opened & np.isfinite(inp.close)
    return inp, close.pct_change(fill_method=None)


def validate_engines(d: CuratedData, rows: list[int], bps: float = 10.0) -> dict[str, Any]:
    """Three-way check: event engine vs vectorised reference vs Phase 0 simulator."""
    inp, rets = validation_inputs(d)
    cfg = EngineConfig(execution="close", sizing="execution", lag=1, suspend_limit=10**9)
    out: dict[str, Any] = {}
    for name, strat in (("equal_weight", EqualWeight()), ("min_variance", MinVariance(252, 0.2))):
        w = target_schedule(rets, strat, rows, d.eligible)
        ev = run_events(w, inp, ProportionalCostModel(bps), cfg).net_returns
        exec_w = w.copy()
        exec_w.index = d.dates[d.dates.get_indexer(w.index) + 1]
        ref = reference_backtest(exec_w, rets, bps)["net"]
        sim = simulate(w, rets, LinearCostModel(bps), execution_lag=1).net_returns.reindex(ref.index).fillna(0.0)
        ev = ev.reindex(ref.index)
        out[name] = {
            "max_abs_diff_event_vs_reference": float(np.nanmax(np.abs(ev - ref))),
            "max_abs_diff_simulator_vs_reference": float(np.nanmax(np.abs(sim - ref))),
            "sharpe_event": M.sharpe(ev.fillna(0.0)), "sharpe_reference": M.sharpe(ref),
            "sharpe_simulator": M.sharpe(sim),
        }
    worst = max(max(v["max_abs_diff_event_vs_reference"], v["max_abs_diff_simulator_vs_reference"])
                for v in out.values())
    out["max_abs_diff"] = worst
    out["passed"] = bool(worst <= GATE_TOL)
    return out


def analyse_universe(d: CuratedData, args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    rets = d.returns
    start = d.first_investable()
    rows = decision_rows(len(d.dates), start, args.rebalance)
    family = strategy_family(quick=args.quick)
    logger.info(f"{d.key}: {len(family)} strategies, {len(rows)} decisions from {d.dates[start].date()}")

    schedules = {name: target_schedule(rets, f(), rows, d.eligible) for name, f in family.items()}
    validation = validate_engines(d, rows)
    verdict = ("PASS" if validation["passed"] else "FAIL") if d.key in SINGLE_EXCHANGE else "informational"
    logger.info(f"{d.key}: engine validation max |diff| = {validation['max_abs_diff']:.2e} ({verdict})")

    inp = EngineInputs.from_curated(d)
    cfg = EngineConfig(execution=args.execution, sizing="decision", lag=1)
    base_cost = MarketImpactCostModel()
    results: dict[str, EventResult] = {}
    sens: dict[str, dict[str, dict[str, float]]] = {}
    for name, w in schedules.items():
        sens[name] = {}
        for mult in COST_MULTIPLIERS:
            res = run_events(w, inp, base_cost.scaled(mult), cfg)
            if mult == 1.0:
                results[name] = res
            sens[name][f"{mult:g}x"] = {"sharpe": M.sharpe(res.net_returns), "cagr": M.cagr(res.net_returns),
                                       "annual_cost_drag": float(res.costs.sum() / (len(res.costs) / 252))}
    strat_metrics = {n: _metrics(r, args.n_boot, args.seed) for n, r in results.items()}

    common = results["equal_weight"].net_returns.index
    bench_r = d.benchmark.pct_change(fill_method=None).reindex(common).fillna(0.0)
    bench = M.summary(bench_r)
    bench["source"] = d.card.get("benchmark", {})
    if d.benchmark_price is not None:
        bench["price_index"] = M.summary(d.benchmark_price.pct_change(fill_method=None).reindex(common).fillna(0.0))

    # Survivorship: same strategies on today's top-K (static) vs the PIT universe.
    surv: dict[str, Any] = {}
    for name, strat in (("equal_weight", EqualWeight()), ("min_var_252_cap20", MinVariance(252, 0.2))):
        w_static = target_schedule(rets, strat, rows, d.static_eligible)
        r_static = run_events(w_static, inp, base_cost, cfg).net_returns
        r_dyn = results[name].net_returns if name in results else run_events(
            target_schedule(rets, strat, rows, d.eligible), inp, base_cost, cfg).net_returns
        surv[name] = {
            "pit_sharpe": M.sharpe(r_dyn), "static_sharpe": M.sharpe(r_static),
            "pit_cagr": M.cagr(r_dyn), "static_cagr": M.cagr(r_static),
            "cagr_inflation": M.cagr(r_static) - M.cagr(r_dyn),
        }

    # Overfitting statistics on the net returns of the family (common dates).
    R = pd.DataFrame({n: r.net_returns for n, r in results.items()}).reindex(common).fillna(0.0)
    srs = np.array([S.sharpe_per_period(R[c]) for c in R.columns])
    best = R.columns[int(np.argmax(srs))]
    over: dict[str, Any] = {
        "n_configurations": int(R.shape[1]),
        "best_in_sample": best,
        "dsr_best": S.deflated_sharpe_ratio(R[best], srs),
        "spa_vs_index": S.hansen_spa((R.to_numpy() - bench_r.to_numpy()[:, None]), args.spa_boot,
                                     seed=args.seed),
    }
    others = [c for c in R.columns if c != "equal_weight"]
    if others:
        over["spa_vs_equal_weight"] = S.hansen_spa(R[others].to_numpy() - R[["equal_weight"]].to_numpy(),
                                                   args.spa_boot, seed=args.seed)
        over["spa_vs_equal_weight"]["candidates"] = others
    if R.shape[1] >= 2:
        over["pbo"] = S.pbo_cscv(R.to_numpy(), args.pbo_splits, max_combinations=args.pbo_max, seed=args.seed)
        cp_res = cpcv_select_best(R, args.cpcv_groups, args.cpcv_k)
        over["cpcv"] = cp_res.summary()
        over["cpcv"]["split_sharpe_quantiles"] = {
            c: [float(q) for q in np.quantile(cp_res.split_sharpe[c], [0.05, 0.5, 0.95])] for c in R.columns}

    out_dir = Path(args.out) / d.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({n: r.equity for n, r in results.items()} | {"benchmark": (1 + bench_r).cumprod()}).to_csv(
        out_dir / "equity.csv")
    pd.DataFrame(strat_metrics).T.to_csv(out_dir / "metrics.csv")
    pd.DataFrame({n: {k: v["sharpe"] for k, v in s.items()} for n, s in sens.items()}).T.to_csv(
        out_dir / "cost_sensitivity_sharpe.csv")
    d.eligible.sum(axis=1).rename("n_eligible").to_csv(out_dir / "eligible_count.csv")

    logger.info(f"{d.key}: done in {time.time() - t0:.0f}s")
    return {
        "card": {k: d.card.get(k) for k in ("name", "base_currency", "exchanges", "k", "rows", "first", "last",
                                             "loaded", "pool_size", "ever_eligible", "eligible_per_day",
                                             "first_investable", "quality_summary", "missing_or_empty")},
        "n_decisions": len(rows), "evaluation_start": str(common[0].date()), "evaluation_end": str(common[-1].date()),
        "validation": validation, "strategies": strat_metrics, "benchmark": bench,
        "cost_sensitivity": sens, "survivorship": surv, "overfitting": over,
    }


# ------------------------------------------------------------------ rendering
def _f(x: Any, pct: bool = False, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.{nd}f}"


def render(summary: dict[str, Any]) -> str:
    lines = ["# Phase 1 report - data platform, event-driven backtester, overfitting statistics", ""]
    cfg = summary["config"]
    lines += [f"Source: **{cfg['source']}** - execution: next-session **{cfg['execution']}**, orders sized at "
              "decision, costs = commission + half-spread + k*sigma*sqrt(Q/ADV) - rebalance every "
              f"{cfg['rebalance']} sessions - generated {summary['generated_utc']}.", ""]
    g = summary["gate"]
    lines += ["## Exit gate", "",
              f"* Engine validation (1/N and min-variance; event vs reference vs Phase 0 simulator, "
              f"|diff| <= {GATE_TOL:g} on {', '.join(g['universes'])}): **{'PASS' if g['passed'] else 'FAIL'}** "
              f"(max |diff| {g['max_abs_diff']:.1e})", ""]
    for key, u in summary["universes"].items():
        c = u["card"]
        lines += [f"## {key} - {c['name']} ({c['base_currency']}, {', '.join(c['exchanges'])})", "",
                  f"{c['loaded']}/{c['pool_size']} pool names loaded, {c['rows']} calendar rows {c['first']} -> "
                  f"{c['last']}; K = {c['k']}, eligible per day median {c['eligible_per_day']['median']:.0f}, "
                  f"{c['ever_eligible']} names ever eligible. Evaluation {u['evaluation_start']} -> "
                  f"{u['evaluation_end']} ({u['n_decisions']} decisions).", ""]
        v = u["validation"]
        lines += [f"Engine validation: max |diff| {v['max_abs_diff']:.1e} "
                  f"({'pass' if v['passed'] else 'fail' if key in SINGLE_EXCHANGE else 'informational'}).", ""]
        lines += ["| Strategy | Sharpe | 95% CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost drag/yr |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for n, m in sorted(u["strategies"].items(), key=lambda kv: -kv[1]["sharpe"]):
            lo, hi = m["sharpe_ci_95"]
            lines.append(f"| {n} | {_f(m['sharpe'])} | [{_f(lo)}, {_f(hi)}] | {_f(m['psr_0'])} | "
                         f"{_f(m['cagr'], True)} | {_f(m['ann_vol'], True)} | {_f(m['max_drawdown'], True)} | "
                         f"{_f(m['annual_turnover'])} | {_f(m['annual_cost_drag'], True)} |")
        b = u["benchmark"]
        lines.append(f"| *benchmark, total return* | {_f(b['sharpe'])} | | | {_f(b['cagr'], True)} | "
                     f"{_f(b['ann_vol'], True)} | {_f(b['max_drawdown'], True)} | | |")
        if "price_index" in b:
            bp = b["price_index"]
            lines.append(f"| *price index (no dividends)* | {_f(bp['sharpe'])} | | | {_f(bp['cagr'], True)} | "
                         f"{_f(bp['ann_vol'], True)} | {_f(bp['max_drawdown'], True)} | | |")
        if b.get("source"):
            lines += ["", "Benchmark: " + "; ".join(f"{k}: {v}" for k, v in b["source"].items()) + "."]
        lines += ["", "Cost sensitivity (net Sharpe):", "",
                  "| Strategy | " + " | ".join(f"{m:g}x" for m in COST_MULTIPLIERS) + " |",
                  "|---|" + "---|" * len(COST_MULTIPLIERS)]
        for n, s in u["cost_sensitivity"].items():
            lines.append(f"| {n} | " + " | ".join(_f(s[f'{m:g}x']['sharpe']) for m in COST_MULTIPLIERS) + " |")
        lines += ["", "Survivorship (point-in-time universe vs today's top-K held throughout):", "",
                  "| Strategy | PIT Sharpe | Static Sharpe | PIT CAGR | Static CAGR | CAGR inflation |",
                  "|---|---|---|---|---|---|"]
        for n, s in u["survivorship"].items():
            lines.append(f"| {n} | {_f(s['pit_sharpe'])} | {_f(s['static_sharpe'])} | {_f(s['pit_cagr'], True)} | "
                         f"{_f(s['static_cagr'], True)} | {_f(s['cagr_inflation'], True)} |")
        o = u["overfitting"]
        dsr = o["dsr_best"]
        lines += ["", f"Overfitting statistics over {o['n_configurations']} configurations:", ""]
        lines.append(f"* Best in-sample: **{o['best_in_sample']}**; deflated Sharpe ratio "
                     f"**{_f(dsr['dsr'])}** (SR0 = {dsr['sr0_per_period'] * np.sqrt(252):.2f} annualised)")
        if "pbo" in o:
            p = o["pbo"]
            lines.append(f"* PBO (CSCV, {p['n_combinations']} combinations): **{_f(p['pbo'])}**; "
                         f"P(OOS loss of IS winner) {_f(p['prob_oos_loss'])}")
        if "spa_vs_equal_weight" in o:
            lines.append(f"* Hansen SPA vs equal weight: p = **{_f(o['spa_vs_equal_weight']['p_consistent'], nd=3)}** "
                         "(small p = some configuration genuinely beats 1/N)")
        lines.append(f"* Hansen SPA vs the total-return benchmark: p = **{_f(o['spa_vs_index']['p_consistent'], nd=3)}**")
        if "cpcv" in o:
            cp = o["cpcv"]
            lines.append(f"* CPCV ({cp['n_paths']} paths) of 'pick the in-sample best': Sharpe mean "
                         f"{_f(cp['path_sharpe_mean'])}, range [{_f(cp['path_sharpe_min'])}, "
                         f"{_f(cp['path_sharpe_max'])}]; chosen {cp['chosen_counts']}")
        lines.append("")
    lines += ["## Reading this report", "",
              "* Every number is out of sample in the sense that each decision uses data up to its "
              "decision instant only; there is no fitted model in Phase 1 - the 'training' is the "
              "choice among configurations, which PBO / DSR / SPA / CPCV account for.",
              "* Universe C trades each leg on its own exchange; NSE prices are converted at the last "
              "USD/INR fix published before the decision.",
              "* Data limitations are listed in each `data/curated/<name>/card.json`.", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    keys = list(CURATED) if "all" in args.universe else args.universe
    if args.source == "synthetic":
        from pfo.data.synthetic import write_synthetic_raw

        base = Path(args.out) / "_synthetic"
        write_synthetic_raw(base / "raw", n_per_region=args.synthetic_assets, seed=args.seed)
        datasets = {k: curate(k, base / "raw") for k in keys}
        for dset in datasets.values():
            save_curated(dset, base / "curated")
    else:
        datasets = {k: load_curated(k, Path(args.curated)) for k in keys}

    universes = {k: analyse_universe(d, args) for k, d in datasets.items()}
    gate_keys = [k for k in keys if k in SINGLE_EXCHANGE]
    gate_diff = max((universes[k]["validation"]["max_abs_diff"] for k in gate_keys), default=0.0)
    summary = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "config": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
        "gate": {"universes": gate_keys, "max_abs_diff": gate_diff, "passed": bool(gate_diff <= GATE_TOL)},
        "universes": universes,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    logger.info(f"wrote {out / 'report.md'} and summary.json in {summary['runtime_seconds']}s; "
                f"exit gate {'PASS' if summary['gate']['passed'] else 'FAIL'}")
    return 0 if summary["gate"]["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["curated", "synthetic"], default="curated")
    p.add_argument("--universe", nargs="+", default=["A", "B", "C"], choices=[*CURATED, "all"])
    p.add_argument("--curated", default="data/curated")
    p.add_argument("--execution", choices=["open", "close"], default="open")
    p.add_argument("--rebalance", type=int, default=21)
    p.add_argument("--quick", action="store_true", help="4 strategies instead of 10 (smoke runs)")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--spa-boot", type=int, default=1000)
    p.add_argument("--pbo-splits", type=int, default=16)
    p.add_argument("--pbo-max", type=int, default=4000, help="cap on CSCV combinations (16 splits = 12870)")
    p.add_argument("--cpcv-groups", type=int, default=10)
    p.add_argument("--cpcv-k", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic-assets", type=int, default=40, help="names per region (synthetic source)")
    p.add_argument("--out", default="reports/phase1")
    return p


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
