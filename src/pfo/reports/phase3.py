"""Phase 3 report: classical optimisers and redesigned RL, judged out of sample (RQ1, RQ2).

For each curated universe, on data **before the locked holdout** only:

1. **Walk-forward signals** (deployment test of Phase 2): Ridge, LightGBM and
   12-1 momentum retrained each January on an expanding window, blended by the
   point-in-time ensemble, converted to expected 21-day excess returns and
   80 % conformal widths.
2. **Strategy family** on the share-based event engine (next-open execution,
   commission + spread + impact): equal weight, min-variance, risk parity,
   HRP, mean-variance (2 risk aversions), robust MV, CVaR, Black-Litterman,
   cardinality-constrained MIQP (SCIP) - monthly - and two RL agents (asset
   allocator, meta-allocator) - weekly, retrained per 2-year walk-forward fold
   with several seeds.
3. **Statistics** over the evaluation window (2016 -> holdout): Sharpe with
   CI, PSR, deflated Sharpe of the best, PBO (CSCV), CPCV "pick the best",
   Hansen SPA vs 1/N, paired monthly tests for RQ1 (signals + optimiser vs
   1/N and min-variance) and RQ2 (RL vs mean-variance with the same signals;
   meta-allocator vs the best convex strategy).

Usage::

    pfo-phase3 --source curated                 # after pfo-download + pfo-curate (+ pfo-features)
    pfo-phase3 --source synthetic --quick       # offline smoke run (CI)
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

from pfo import holdout
from pfo.backtest import metrics as M
from pfo.backtest import stats as S
from pfo.backtest.costs import MarketImpactCostModel
from pfo.backtest.cpcv import cpcv_select_best
from pfo.backtest.events import EngineConfig, EngineInputs, run_events
from pfo.backtest.runner import decision_rows, target_schedule
from pfo.data.curate import CuratedData, curate, load_curated, save_curated
from pfo.data.universes import CURATED
from pfo.optimizers.convex import FAILURES
from pfo.risk.regimes import market_features, walk_forward_regimes
from pfo.rl.allocator import (
    AllocatorEnv,
    MarketTape,
    MetaAllocatorEnv,
    RLConfig,
    allocator_slots,
    market_state,
    run_walk_forward,
)
from pfo.signals.panel import build_panel
from pfo.signals.walkforward import SignalBook, build_signal_book
from pfo.strategies.base import Strategy
from pfo.strategies.classical import EqualWeight, MinVariance
from pfo.strategies.optimized import (
    HRP,
    BlackLitterman,
    CardinalityMV,
    CVaR,
    MeanVariance,
    RiskParity,
    RobustMV,
)

EVAL_START = "2016-01-01"
FOLD_YEARS = (2016, 2018, 2020, 2022, 2024)
META_BASE = ("equal_weight", "min_var", "risk_parity", "mvo_g5", "robust_mvo_g5_d1")


def convex_family(miqp_time: float) -> list[Strategy]:
    return [EqualWeight(), MinVariance(252, 0.2, name="min_var"), RiskParity(), HRP(), MeanVariance(5),
            MeanVariance(20), RobustMV(5, 1), CVaR(2), BlackLitterman(5), CardinalityMV(10, 5, miqp_time)]


def _metrics(r: pd.Series, res: Any, n_boot: int) -> dict[str, Any]:
    out = M.summary(r, res.turnover.reindex(r.index).fillna(0), res.costs.reindex(r.index).fillna(0))
    lo, hi = M.sharpe_confidence_interval(r, n_boot=n_boot)
    out.update({"sharpe_ci_95": [lo, hi], "psr_0": S.probabilistic_sharpe_ratio(r)})
    return out


def _rl(d: CuratedData, book: SignalBook, panel: Any, base: dict[str, pd.DataFrame],
        base_returns: dict[str, pd.Series], args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    """Train both RL agents walk-forward; returns weekly target schedules (index = decision dates)."""
    oos = np.flatnonzero(book.dates >= book.first_oos)
    last_ok = len(d.dates) - 1 - 1 - 5  # room for lag + one step
    ks = oos[book.rows[oos] <= last_ok]
    rows = book.rows[ks]
    probs = walk_forward_regimes(market_features(d.benchmark), k=2)["risk_off"].to_numpy()
    state = market_state(d.benchmark.to_numpy(float), probs, rows)
    tape = MarketTape(d.returns.to_numpy(float), rows, state)
    dates = d.dates[rows]
    folds = []
    for i, y in enumerate(FOLD_YEARS):
        a = int(np.searchsorted(dates, pd.Timestamp(f"{y}-01-01")))
        b = int(np.searchsorted(dates, pd.Timestamp(f"{FOLD_YEARS[i + 1]}-01-01"))) if i + 1 < len(FOLD_YEARS) \
            else len(rows)
        if b > a:
            folds.append((a, b))
    cfg = RLConfig(timesteps=args.rl_timesteps, seeds=args.rl_seeds)
    out: dict[str, pd.DataFrame] = {}
    elig = d.eligible.to_numpy(bool)[rows]
    jmom = panel.feature_names.index("mom_12_1")
    feats = [book.score[ks], book.width[ks], panel.vol[ks], panel.X[ks][:, :, jmom]]
    k_max = int(d.card.get("k", 30))
    slot_f, slot_ids = allocator_slots(elig, np.arange(len(rows)), feats, k_max)

    def make_alloc(**kw: Any) -> AllocatorEnv:
        return AllocatorEnv(tape, slot_f, slot_ids, **kw)

    w = run_walk_forward(make_alloc, folds, 0, cfg, f"{d.key} rl_allocator")
    if w:
        idx = sorted(w)
        out["rl_allocator"] = pd.DataFrame([w[i] for i in idx], index=dates[idx], columns=d.tickers)

    # meta-allocator over the convex strategies' (monthly) targets, refreshed weekly
    names = [n for n in META_BASE if n in base]
    bt = np.zeros((len(rows), len(names), len(d.tickers)))
    bs = np.zeros((len(rows), len(names), 2))
    for j, n in enumerate(names):
        sched = base[n].reindex(columns=d.tickers).fillna(0.0)
        pos = np.searchsorted(sched.index, dates, side="right") - 1
        bt[:, j] = np.where(pos[:, None] >= 0, sched.to_numpy()[np.clip(pos, 0, None)], 0.0)
        r = base_returns[n].reindex(d.dates).fillna(0.0).to_numpy()
        for k, t in enumerate(rows):
            win = r[max(0, t - 62):t + 1]
            bs[k, j] = [win.sum() * 10, win.std() * np.sqrt(252) * 5]

    def make_meta(**kw: Any) -> MetaAllocatorEnv:
        return MetaAllocatorEnv(tape, bt, bs, **kw)

    w = run_walk_forward(make_meta, folds, 0, cfg, f"{d.key} rl_meta")
    if w:
        idx = sorted(w)
        out["rl_meta_allocator"] = pd.DataFrame([w[i] for i in idx], index=dates[idx], columns=d.tickers)
    return out


def simulate_universe(d: CuratedData, raw_dir: Path, args: argparse.Namespace, rl: bool = True) -> dict[str, Any]:
    """Signals, schedules and event-engine results of every strategy on ``d`` (all of its rows).

    Everything is walk-forward: a decision on day t only uses rows <= t (signals retrained each January on past
    data, RL folds trained on earlier years). Phase 3 calls this on data truncated at the holdout start; Phase 7
    calls it once on data that include the holdout.
    """
    panel = build_panel(d, raw_dir, horizons=(21,), step=5, features_root=Path(args.features) if args.features else None)
    book = build_signal_book(panel, 21, seed=args.seed)
    deploy = book.deployment_ic(panel, n_boot=args.n_boot)

    def ctx(row: int) -> dict | None:
        got = book.at_row(row)
        return None if got is None else {"mu": got[0], "width": got[1]}

    rows = decision_rows(len(d.dates), d.first_investable(), 21)
    inp = EngineInputs.from_curated(d)
    cost = MarketImpactCostModel()
    cfg = EngineConfig()
    schedules: dict[str, pd.DataFrame] = {}
    results: dict[str, Any] = {}
    miqp_status: list[str] = []
    for s in convex_family(args.miqp_time):
        ts = time.time()
        schedules[s.name] = target_schedule(d.returns, s, rows, d.eligible, ctx)
        results[s.name] = run_events(schedules[s.name], inp, cost, cfg)
        if isinstance(s, CardinalityMV):
            miqp_status = s.statuses
        logger.info(f"{d.key}: {s.name} in {time.time() - ts:.0f}s")

    base_returns = {n: r.net_returns for n, r in results.items()}
    if rl and args.rl_timesteps > 0:
        for name, sched in _rl(d, book, panel, schedules, base_returns, args).items():
            schedules[name] = sched
            results[name] = run_events(sched, inp, cost, cfg)
    return {"book": book, "deploy": deploy, "schedules": schedules, "results": results, "miqp_status": miqp_status}


def analyse_universe(d: CuratedData, raw_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    end = holdout.research_end(d.dates)
    d = d.until(end)
    holdout.assert_outside_holdout(d.dates)
    logger.info(f"{d.key}: research data {d.dates[0].date()} -> {d.dates[-1].date()} (holdout locked)")

    sim = simulate_universe(d, raw_dir, args)
    book, deploy, results, miqp_status = sim["book"], sim["deploy"], sim["results"], sim["miqp_status"]

    ev = pd.Timestamp(EVAL_START)
    rets = {n: r.net_returns[r.net_returns.index >= ev] for n, r in results.items()}
    common = rets["equal_weight"].index
    for n in rets:
        rets[n] = rets[n].reindex(common).fillna(0.0)
    holdout.assert_outside_holdout(common)
    metrics = {n: _metrics(rets[n], results[n], args.n_boot) for n in rets}

    R = pd.DataFrame(rets)
    srs = np.array([S.sharpe_per_period(R[c]) for c in R.columns])
    best = R.columns[int(np.argmax(srs))]
    others = [c for c in R.columns if c != "equal_weight"]
    spa = S.hansen_spa(R[others].to_numpy() - R[["equal_weight"]].to_numpy(), args.spa_boot, seed=args.seed)
    cp_res = cpcv_select_best(R, args.cpcv_groups, 2)
    over = {"n_strategies": int(R.shape[1]), "best_in_sample": best, "dsr_best": S.deflated_sharpe_ratio(R[best], srs),
            "pbo": S.pbo_cscv(R.to_numpy(), 16, max_combinations=args.pbo_max, seed=args.seed),
            "spa_vs_equal_weight": spa, "cpcv": cp_res.summary()}

    def paired(a: str, b: str) -> dict[str, Any] | None:
        if a not in R or b not in R:
            return None
        out = M.paired_monthly_test(R[a], R[b])
        out["sharpe_a"], out["sharpe_b"] = M.sharpe(R[a]), M.sharpe(R[b])
        out["a"], out["b"] = a, b
        return out

    signal_fed = [n for n in ("mvo_g5", "mvo_g20", "robust_mvo_g5_d1", "cvar_l2", "black_litterman_g5", "miqp_k10")
                  if n in R]
    best_signal = max(signal_fed, key=lambda n: M.sharpe(R[n]))
    convex = [n for n in R if not n.startswith("rl_")]
    best_convex = max(convex, key=lambda n: M.sharpe(R[n]))
    rq = {
        "rq1": {"best_signal_fed": best_signal, "vs_equal_weight": paired(best_signal, "equal_weight"),
                "vs_min_var": paired(best_signal, "min_var"),
                "spa_signal_fed_vs_ew": S.hansen_spa(R[signal_fed].to_numpy() - R[["equal_weight"]].to_numpy(),
                                                     args.spa_boot, seed=args.seed)},
        "rq2": {"rl_vs_mvo_same_signals": paired("rl_allocator", "mvo_g5"),
                "meta_vs_best_convex": paired("rl_meta_allocator", best_convex), "best_convex": best_convex},
    }
    out_dir = Path(args.out) / d.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).T.to_csv(out_dir / "metrics.csv")
    (1 + R).cumprod().to_csv(out_dir / "equity.csv")
    logger.info(f"{d.key}: done in {time.time() - t0:.0f}s")
    return {
        "name": d.name, "research_end": str(d.dates[-1].date()), "evaluation": [str(common[0].date()),
                                                                                  str(common[-1].date())],
        "signals_first_oos": str(book.first_oos.date()), "deployment_ic": deploy, "metrics": metrics,
        "overfitting": over, "rq": rq,
        "solver": {"miqp_status": pd.Series(miqp_status).value_counts().to_dict() if miqp_status else {},
                   "fallbacks": dict(FAILURES)},
        "seconds": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------ rendering
def _f(x: Any, nd: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.{nd}f}"


def _pair(p: dict | None) -> str:
    if not p:
        return "n/a"
    return (f"{p['a']} {_f(p['sharpe_a'])} vs {p['b']} {_f(p['sharpe_b'])}: mean monthly difference "
            f"{_f(p.get('mean_monthly_excess'), 2, True)}, Newey-West t {_f(p.get('t_stat_nw'))}, p {_f(p.get('p_value'), 3)}")


def render(summary: dict[str, Any]) -> str:
    g = summary["gate"]
    lines = ["# Phase 3 report - classical optimisers and redesigned RL", "",
             f"Source: **{summary['config']['source']}**; evaluation {EVAL_START} -> research end (holdout from "
             f"**{summary['holdout_start']}** locked); event engine (next open, commission + spread + impact); "
             f"generated {summary['generated_utc']}.", "", "## Exit gate", "",
             f"* Strategy CPCV report with DSR and PBO for every universe, holdout untouched: "
             f"**{'PASS' if g['passed'] else 'FAIL'}** ({', '.join(g['checks'])}).", ""]
    for key, u in summary["universes"].items():
        lines += [f"## {key} - {u['name']}", "", f"Evaluation {u['evaluation'][0]} -> {u['evaluation'][1]}; "
                  f"walk-forward signals from {u['signals_first_oos']}.", "", "Walk-forward (deployment) rank IC "
                  "of the 21-day signals:", "", "| Signal | Rank IC | 95 % CI |", "|---|---|---|"]
        for n, v in u["deployment_ic"].items():
            lines.append(f"| {n} | {_f(v['rank_ic'], 4)} | [{_f(v['ci'][0], 4)}, {_f(v['ci'][1], 4)}] |")
        lines += ["", "| Strategy | Sharpe | 95 % CI | PSR(0) | CAGR | Vol | MaxDD | Turnover/yr | Cost/yr |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for n, m in sorted(u["metrics"].items(), key=lambda kv: -kv[1]["sharpe"]):
            lo, hi = m["sharpe_ci_95"]
            lines.append(f"| {n} | {_f(m['sharpe'])} | [{_f(lo)}, {_f(hi)}] | {_f(m['psr_0'])} | {_f(m['cagr'], pct=True)}"
                         f" | {_f(m['ann_vol'], pct=True)} | {_f(m['max_drawdown'], pct=True)} | "
                         f"{_f(m['annual_turnover'])} | {_f(m['annual_cost_drag'], pct=True)} |")
        o = u["overfitting"]
        lines += ["", f"* Best in sample: **{o['best_in_sample']}**; deflated Sharpe **{_f(o['dsr_best']['dsr'])}**; "
                      f"PBO **{_f(o['pbo']['pbo'])}**; SPA vs 1/N p = **{_f(o['spa_vs_equal_weight']['p_consistent'], 3)}**; "
                      f"CPCV 'pick the best' mean path Sharpe {_f(o['cpcv']['path_sharpe_mean'])} "
                      f"[{_f(o['cpcv']['path_sharpe_min'])}, {_f(o['cpcv']['path_sharpe_max'])}].",
                  f"* **RQ1** (signals + optimiser vs 1/N / min-variance): {_pair(u['rq']['rq1']['vs_equal_weight'])}; "
                  f"{_pair(u['rq']['rq1']['vs_min_var'])}; SPA of all signal-fed optimisers vs 1/N p = "
                  f"{_f(u['rq']['rq1']['spa_signal_fed_vs_ew']['p_consistent'], 3)}.",
                  f"* **RQ2** (RL vs convex): {_pair(u['rq']['rq2']['rl_vs_mvo_same_signals'])}; "
                  f"{_pair(u['rq']['rq2']['meta_vs_best_convex'])}.",
                  f"* Solvers: MIQP status {u['solver']['miqp_status']}; fallbacks {u['solver']['fallbacks'] or 'none'}.", ""]
    lines += ["## Reading this report", "",
              "* All signals are walk-forward (retrained yearly on past data only); all optimiser inputs are point-in-time.",
              "* RL agents are retrained for each 2-year test fold on earlier data, several seeds, early stopping on the "
              "tail of the training data, seed-ensembled; they rebalance weekly, the convex strategies monthly.",
              "* The last 12 months (holdout) are not used anywhere in this report; they are opened once in Phase 7.", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    keys = list(CURATED) if "all" in args.universe else args.universe
    raw_dir = Path(args.raw)
    if args.source == "synthetic":
        from pfo.data.synthetic import write_synthetic_raw

        base = Path(args.out) / "_synthetic"
        write_synthetic_raw(base / "raw", start="2011-01-01", end="2025-11-01", n_per_region=args.synthetic_assets,
                            seed=args.seed)
        raw_dir = base / "raw"
        args.features = ""
        datasets = {k: curate(k, raw_dir) for k in keys}
        for dset in datasets.values():
            save_curated(dset, base / "curated")
    else:
        datasets = {k: load_curated(k, Path(args.curated)) for k in keys}
    universes = {k: analyse_universe(d, raw_dir, args) for k, d in datasets.items()}
    checks = []
    ok = True
    for k, u in universes.items():
        has = np.isfinite(u["overfitting"]["dsr_best"]["dsr"]) and np.isfinite(u["overfitting"]["pbo"]["pbo"])
        before = pd.Timestamp(u["evaluation"][1]) < holdout.holdout_start()
        ok &= bool(has and before)
        checks.append(f"{k}: DSR+PBO {'ok' if has else 'missing'}, holdout {'untouched' if before else 'TOUCHED'}")
    summary = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "holdout_start": str(holdout.holdout_start().date()),
        "config": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
        "gate": {"passed": ok, "checks": checks}, "universes": universes, "runtime_seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    logger.info(f"wrote {out / 'report.md'} in {summary['runtime_seconds']}s; exit gate {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating):
        return o.item()
    return str(o)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["curated", "synthetic"], default="curated")
    p.add_argument("--universe", nargs="+", default=["A", "B", "C"], choices=[*CURATED, "all"])
    p.add_argument("--curated", default="data/curated")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--features", default="data/features")
    p.add_argument("--rl-timesteps", type=int, default=20_000, help="PPO timesteps per seed and fold (0 = no RL)")
    p.add_argument("--rl-seeds", type=int, default=3)
    p.add_argument("--miqp-time", type=float, default=20.0, help="SCIP time limit per MIQP solve (seconds)")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--spa-boot", type=int, default=1000)
    p.add_argument("--pbo-max", type=int, default=4000)
    p.add_argument("--cpcv-groups", type=int, default=10)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic-assets", type=int, default=25)
    p.add_argument("--out", default="reports/phase3")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.quick:
        args.rl_timesteps, args.rl_seeds, args.n_boot, args.spa_boot = 1024, 1, 100, 200
        args.pbo_max, args.miqp_time = 300, 5.0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
