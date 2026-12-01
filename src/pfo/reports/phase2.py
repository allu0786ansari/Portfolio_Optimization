"""Phase 2 report: return forecasts with uncertainty, and the risk-model package.

Per curated universe (A nifty / B sp500 / C global):

1. **Signal leaderboard** for 5- and 21-day excess returns: factor rules,
   Ridge, LightGBM, PatchTST, a zero-shot Chronos model (optional) and a
   point-in-time IC-weighted ensemble, all scored out of sample by CPCV over
   decision dates: IC, rank IC with a stationary-bootstrap CI, ICIR, hit rate,
   top-minus-bottom quintile spread, IC decay, CPCV path distribution.
2. **Admission rule** (proposal section 7.1, the Phase 2 exit gate): a
   forecaster is admitted if its CPCV mean rank IC is positive and the
   bootstrap CI excludes zero. Holm-adjusted p-values over every signal
   tested are reported next to it (multiple testing).
3. **Conformal intervals** for the best forecaster: coverage at 80 % / 90 %,
   static and adaptive, overall and by volatility tercile.
4. **Risk models**: out-of-sample GMV volatility of five covariance
   estimators and the point-in-time selection; co-skewness / co-kurtosis
   (sample vs single-factor vs shrunk; split-half stability; storage);
   walk-forward HMM regimes (filtered probabilities only); stress windows
   and bootstrap scenarios for the equal-weight portfolio.

Usage::

    pfo-phase2 --source curated                        # after pfo-download + pfo-curate (+ pfo-features)
    pfo-phase2 --source curated --tsfm amazon/chronos-bolt-small
    pfo-phase2 --source synthetic --quick              # offline smoke run (CI)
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

from pfo.backtest.runner import decision_rows
from pfo.data.curate import CuratedData, curate, load_curated, save_curated
from pfo.data.universes import CURATED
from pfo.risk import comoments as CM
from pfo.risk.covariance import evaluate_estimators
from pfo.risk.regimes import market_features, regime_summary, walk_forward_regimes
from pfo.risk.scenarios import STRESS_WINDOWS, block_bootstrap, stress_test
from pfo.signals.conformal import conformal_intervals
from pfo.signals.evaluate import EvalConfig, evaluate_panel
from pfo.signals.metrics import SignalScore, holm_adjust
from pfo.signals.models import Forecaster, LGBMForecaster, RidgeForecaster, baseline_rules
from pfo.signals.panel import build_panel
from pfo.signals.sequence import ChronosForecaster, PatchTSTForecaster

LEARNED = ("ridge", "lightgbm", "patchtst")


def make_forecasters(args: argparse.Namespace) -> list[Forecaster]:
    fs: list[Forecaster] = list(baseline_rules())
    fs += [RidgeForecaster(), LGBMForecaster(seed=args.seed),
           PatchTSTForecaster(epochs=args.patchtst_epochs, seed=args.seed)]
    if args.tsfm and args.tsfm.lower() != "none":
        fs.append(ChronosForecaster(args.tsfm))
    return fs


def _signals(d: CuratedData, args: argparse.Namespace, raw_dir: Path) -> dict[str, Any]:
    panel = build_panel(d, raw_dir, horizons=tuple(args.horizons), step=args.step,
                        features_root=Path(args.features) if args.features else None)
    cfg = EvalConfig(n_groups=args.cpcv_groups, k_test=args.cpcv_k, n_boot=args.n_boot, seed=args.seed)
    fs = make_forecasters(args)
    members = [f.name for f in fs if f.name in LEARNED or f.name.startswith("chronos")]
    results, scores = evaluate_panel(panel, fs, cfg, ensemble_members=members)

    conformal: dict[str, Any] = {}
    for h, ss in scores.items():
        learned = [s for s in ss if not s.name.startswith("rule_")]
        best = max(learned or ss, key=lambda s: s.rank_ic)
        res = results[best.name]
        assert panel.vol is not None
        rows = {}
        for alpha in (0.1, 0.2):
            for adaptive in (False, True):
                c = conformal_intervals(res.oos[h], panel.y[h], panel.vol, h, panel.purge(h), alpha=alpha,
                                        adaptive=adaptive)
                rows[f"{int((1 - alpha) * 100)}%{'_adaptive' if adaptive else ''}"] = c.summary()
        conformal[str(h)] = {"model": best.name, "intervals": rows}

    out_dir = Path(args.out) / d.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for h in panel.horizons:
        pd.DataFrame([s.to_dict() for s in scores[h]]).to_csv(out_dir / f"signals_h{h}.csv", index=False)
        ens = results.get("ensemble_ic_weighted")
        if ens is not None:
            pd.DataFrame(ens.oos[h], index=panel.dates, columns=panel.tickers).to_csv(
                out_dir / f"ensemble_scores_h{h}.csv")
    return {
        "n_dates": panel.n_dates, "first_date": str(panel.dates[0].date()), "last_date": str(panel.dates[-1].date()),
        "n_features": len(panel.feature_names), "features": panel.feature_names, "step": panel.step,
        "lag": panel.lag, "cpcv": {"groups": cfg.n_groups, "k": cfg.k_test, "purge_dates": max(
            panel.purge(h) for h in panel.horizons)},
        "seconds": {n: round(r.seconds, 1) for n, r in results.items()},
        "scores": {str(h): [s.to_dict() for s in ss] for h, ss in scores.items()},
        "conformal": conformal,
    }


def _risk(d: CuratedData, args: argparse.Namespace) -> dict[str, Any]:
    rets = d.returns
    start = d.first_investable()
    rows = decision_rows(len(d.dates), start, 21)
    cov = evaluate_estimators(rets, d.eligible, rows, lookback=252, horizon=21)
    out: dict[str, Any] = {"covariance": cov.summary()}

    feats = market_features(d.benchmark)
    probs = walk_forward_regimes(feats, k=2)
    out["regimes"] = regime_summary(probs, np.log(d.benchmark).diff())
    out_dir = Path(args.out) / d.name
    probs.to_csv(out_dir / "regime_probs.csv")
    cov.losses.to_csv(out_dir / "covariance_oos_vol.csv")

    # co-moments on the last year of the current eligible names (capped for the N^4 tensor)
    t = len(d.dates) - 1
    names = np.flatnonzero(d.eligible.iloc[t].to_numpy(bool))
    win = rets.iloc[t - 251:t + 1, names].to_numpy(float)
    keep = np.isfinite(win).all(axis=0)
    win = win[:, keep][:, : args.comoment_max_n]
    n = win.shape[1]
    half = len(win) // 2
    s_samp, s_fac = CM.sample_coskewness(win), CM.factor_coskewness(win)
    k_samp, k_fac = CM.sample_cokurtosis(win), CM.factor_cokurtosis(win)
    s_shr, k_shr = CM.shrink(s_samp, s_fac, 0.5), CM.shrink(k_samp, k_fac, 0.5)

    def stability(fn: Any) -> float:
        a, b = CM.to_unique(fn(win[:half])).values, CM.to_unique(fn(win[half:])).values
        return float(np.corrcoef(a, b)[0, 1])

    w = np.full(n, 1.0 / n)
    rp = win @ w - (win @ w).mean()
    u3, u4 = CM.to_unique(s_shr), CM.to_unique(k_shr)
    out["comoments"] = {
        "n_assets": n, "window_days": len(win),
        "split_half_stability": {
            "coskew_sample": stability(CM.sample_coskewness), "coskew_factor": stability(CM.factor_coskewness),
            "cokurt_sample": stability(CM.sample_cokurtosis), "cokurt_factor": stability(CM.factor_cokurtosis)},
        "ew_portfolio": {"m3_direct": float(np.mean(rp**3)), "m3_sample_tensor": CM.portfolio_m3(s_samp, w),
                         "m3_factor_tensor": CM.portfolio_m3(s_fac, w), "m4_direct": float(np.mean(rp**4)),
                         "m4_sample_tensor": CM.portfolio_m4(k_samp, w), "m4_factor_tensor": CM.portfolio_m4(k_fac, w)},
        "storage": {"coskew_full": n**3, "coskew_unique": len(u3.values),
                    "coskew_unique_sparse_1e-3": CM.sparsify(u3, 1e-3).nnz,
                    "cokurt_full": n**4, "cokurt_unique": len(u4.values),
                    "cokurt_unique_sparse_1e-3": CM.sparsify(u4, 1e-3).nnz},
    }

    # stress windows and bootstrap scenarios for the equal-weight portfolio of the names eligible at each start
    stress = {}
    for name, (a, b) in STRESS_WINDOWS.items():
        if pd.Timestamp(a) < d.dates[0] or pd.Timestamp(b) > d.dates[-1]:
            continue
        loc = d.dates.searchsorted(pd.Timestamp(a))
        el = d.eligible.iloc[max(0, loc - 1)]
        wts = pd.Series(1.0 / max(el.sum(), 1), index=el.index[el])
        res = stress_test(wts, rets, {name: (a, b)})
        bench = stress_test(pd.Series({"_b": 1.0}), d.benchmark.pct_change().to_frame("_b"), {name: (a, b)})
        if name in res:
            stress[name] = {"equal_weight": res[name], "benchmark": bench.get(name)}
    scen = block_bootstrap(rets.iloc[t - 755:t + 1, names].to_numpy(float), n_scenarios=4000, horizon=21,
                           seed=args.seed)
    ew = scen @ np.full(scen.shape[1], 1.0 / scen.shape[1])
    var95 = float(np.quantile(ew, 0.05))
    out["scenarios"] = {"stress": stress, "bootstrap_21d_ew": {
        "n_scenarios": len(ew), "mean": float(ew.mean()), "var_95": var95, "cvar_95": float(ew[ew <= var95].mean())}}
    return out


# ------------------------------------------------------------------ rendering
def _f(x: Any, nd: int = 3, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.{nd}f}"


def render(summary: dict[str, Any]) -> str:
    g = summary["gate"]
    lines = ["# Phase 2 report - signals with uncertainty, and risk models", "",
             f"Source: **{summary['config']['source']}**; horizons {summary['config']['horizons']} sessions; "
             f"decision dates every {summary['config']['step']} sessions; CPCV "
             f"{summary['config']['cpcv_groups']} groups / {summary['config']['cpcv_k']} test; generated "
             f"{summary['generated_utc']}.", "", "## Exit gate", "",
             f"* At least one forecaster passes the rank-IC admission rule (CPCV mean rank IC > 0, bootstrap 95 % CI "
             f"excluding 0): **{'PASS' if g['passed'] else 'FAIL'}** - {g['n_admitted']} of {g['n_tested']} "
             f"(universe, horizon, forecaster) tests admitted; learned models admitted: {g['n_admitted_learned']}; "
             f"still significant after Holm adjustment over all {g['n_tested']} tests: {g['n_holm_significant']}.",
             ""]
    for key, u in summary["universes"].items():
        s = u["signals"]
        lines += [f"## {key} - {u['name']}", "",
                  f"{s['n_dates']} decision dates {s['first_date']} -> {s['last_date']}, {s['n_features']} features, "
                  f"purge/embargo {s['cpcv']['purge_dates']} dates.", ""]
        for h, rows in s["scores"].items():
            lines += [f"### {h}-day excess return", "",
                      "| Forecaster | Rank IC | 95 % CI | p (Holm) | CPCV paths | ICIR | Hit rate | Q5-Q1 / period | Admitted |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for r in sorted(rows, key=lambda r: -r["rank_ic"]):
                paths = r["path_rank_ic"]
                lines.append(
                    f"| {r['name']} | {_f(r['rank_ic'], 4)} | [{_f(r['rank_ic_ci'][0], 4)}, {_f(r['rank_ic_ci'][1], 4)}] "
                    f"| {_f(r['rank_ic_p'])} ({_f(r.get('p_holm'))}) | {_f(min(paths), 3)}..{_f(max(paths), 3)} | "
                    f"{_f(r['rank_icir'], 2)} | {_f(r['hit_rate'], 3)} | {_f(r['spread_q5'], 2, True)} | "
                    f"{'**yes**' if r['admitted'] else 'no'} |")
            best = max(rows, key=lambda r: r["rank_ic"])
            dec = ", ".join(f"{k}d {_f(v, 3)}" for k, v in sorted(best["decay"].items(), key=lambda kv: int(kv[0])))
            lines += ["", f"IC decay of {best['name']} (rank IC vs excess return over k days): {dec}.", ""]
            c = s["conformal"][h]
            lines += [f"Conformal intervals for **{c['model']}** (time-ordered calibration, vol-scaled):", "",
                      "| Target | Coverage | Mean width | Coverage by vol tercile (low / mid / high) |", "|---|---|---|---|"]
            for k, v in c["intervals"].items():
                terc = " / ".join(_f(x, 1, True) for x in v["coverage_by_vol_tercile"])
                lines.append(f"| {k} | {_f(v['coverage'], 1, True)} | {_f(v['mean_width'], 1, True)} | {terc} |")
            lines.append("")
        r = u["risk"]
        cov = r["covariance"]
        lines += ["### Risk models", "", "Out-of-sample annualised volatility of the GMV portfolio (monthly, 252-day window):", "",
                  "| Estimator | OOS vol |", "|---|---|"]
        for k, v in cov.items():
            if k != "selection_counts":
                lines.append(f"| {k} | {_f(v, 1, True)} |")
        lines += ["", f"Point-in-time selection used: {cov['selection_counts']}.", ""]
        rg = r["regimes"]
        lines += [f"Regimes (2-state Gaussian HMM, filtered, refitted yearly): risk-off {_f(rg['share_risk_off'], 1, True)} "
                  f"of days; next-day market return/vol risk-on {_f(rg['risk_on']['ann_return'], 1, True)} / "
                  f"{_f(rg['risk_on']['ann_vol'], 1, True)}, risk-off {_f(rg['risk_off']['ann_return'], 1, True)} / "
                  f"{_f(rg['risk_off']['ann_vol'], 1, True)}.", ""]
        cm = r["comoments"]
        st = cm["split_half_stability"]
        lines += [f"Co-moments ({cm['n_assets']} names, {cm['window_days']} days): split-half stability (correlation of "
                  f"entries) co-skewness sample {_f(st['coskew_sample'], 2)} vs factor {_f(st['coskew_factor'], 2)}; "
                  f"co-kurtosis sample {_f(st['cokurt_sample'], 2)} vs factor {_f(st['cokurt_factor'], 2)}. Storage: "
                  f"co-kurtosis {cm['storage']['cokurt_full']:,} entries -> {cm['storage']['cokurt_unique']:,} unique "
                  f"-> {cm['storage']['cokurt_unique_sparse_1e-3']:,} after sparsification.", ""]
        sc = r["scenarios"]
        if sc["stress"]:
            lines += ["| Stress window | Equal weight | Benchmark |", "|---|---|---|"]
            for k, v in sc["stress"].items():
                b = v["benchmark"] or {}
                lines.append(f"| {k} | {_f(v['equal_weight']['return'], 1, True)} | {_f(b.get('return'), 1, True)} |")
        bs = sc["bootstrap_21d_ew"]
        lines += ["", f"Bootstrap (4,000 x 21-day) equal-weight scenarios: VaR95 {_f(bs['var_95'], 1, True)}, "
                      f"CVaR95 {_f(bs['cvar_95'], 1, True)}.", ""]
    lines += ["## Reading this report", "",
              "* Scores are cross-sectional (which names beat the universe average), not market timing.",
              "* CPCV trains on data before *and after* each test block (purged and embargoed); this is the "
              "proposal's admission test. A walk-forward deployment test of admitted signals follows in Phase 3.",
              "* Chronos is zero-shot; its pretraining corpus may overlap the test period, so its IC is weaker "
              "evidence than that of the re-trained models.",
              "* The rule forecasters (momentum, low volatility, reversal) are textbook factors, not discoveries.", ""]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    keys = list(CURATED) if "all" in args.universe else args.universe
    raw_dir = Path(args.raw)
    if args.source == "synthetic":
        from pfo.data.synthetic import write_synthetic_raw

        base = Path(args.out) / "_synthetic"
        write_synthetic_raw(base / "raw", start="2012-01-01", end="2021-01-01", n_per_region=args.synthetic_assets,
                            seed=args.seed)
        raw_dir = base / "raw"
        args.features = ""  # never mix synthetic features into the real feature cache
        datasets = {k: curate(k, raw_dir) for k in keys}
        for dset in datasets.values():
            save_curated(dset, base / "curated")
    else:
        datasets = {k: load_curated(k, Path(args.curated)) for k in keys}

    universes: dict[str, Any] = {}
    for k, d in datasets.items():
        logger.info(f"{k} {d.name}: signals")
        sig = _signals(d, args, raw_dir)
        logger.info(f"{k} {d.name}: risk models")
        universes[k] = {"name": d.name, "signals": sig, "risk": _risk(d, args)}

    tests = [(k, h, r) for k, u in universes.items() for h, rows in u["signals"]["scores"].items() for r in rows
             if r["name"] != "ensemble_ic_weighted"]
    holm = holm_adjust([r["rank_ic_p"] if np.isfinite(r["rank_ic_p"]) else 1.0 for _, _, r in tests])
    for (_, _, r), p in zip(tests, holm, strict=True):
        r["p_holm"] = p
    for u in universes.values():
        for rows in u["signals"]["scores"].values():
            for r in rows:
                r.setdefault("p_holm", float("nan"))
    admitted = [(k, h, r["name"]) for k, h, r in tests if r["admitted"]]
    gate = {
        "n_tested": len(tests), "n_admitted": len(admitted),
        "n_admitted_learned": sum(1 for _, _, n in admitted if not n.startswith("rule_")),
        "n_holm_significant": sum(1 for (_, _, r) in tests if r["admitted"] and r["p_holm"] < 0.05),
        "admitted": [f"{k}/{h}d/{n}" for k, h, n in admitted],
        "passed": bool(admitted),
    }
    summary = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "config": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
        "gate": gate, "universes": universes, "runtime_seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    logger.info(f"wrote {out / 'report.md'} in {summary['runtime_seconds']}s; exit gate "
                f"{'PASS' if gate['passed'] else 'FAIL'} ({gate['n_admitted']}/{gate['n_tested']} admitted)")
    return 0 if (gate["passed"] or not args.strict) else 1


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, SignalScore):
        return o.to_dict()
    return str(o)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["curated", "synthetic"], default="curated")
    p.add_argument("--universe", nargs="+", default=["A", "B", "C"], choices=[*CURATED, "all"])
    p.add_argument("--curated", default="data/curated")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--features", default="data/features", help="feature cache root ('' = compute in memory)")
    p.add_argument("--horizons", type=int, nargs="+", default=[5, 21])
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--cpcv-groups", type=int, default=6)
    p.add_argument("--cpcv-k", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--patchtst-epochs", type=int, default=6)
    p.add_argument("--tsfm", default="none", help="Chronos model id, e.g. amazon/chronos-bolt-small ('none' = skip)")
    p.add_argument("--comoment-max-n", type=int, default=30)
    p.add_argument("--quick", action="store_true", help="smaller settings for smoke runs")
    p.add_argument("--strict", action="store_true", help="exit code 1 when the exit gate fails")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic-assets", type=int, default=30)
    p.add_argument("--out", default="reports/phase2")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.quick:
        args.cpcv_groups, args.n_boot, args.patchtst_epochs = 4, 300, 2
        args.comoment_max_n = min(args.comoment_max_n, 12)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
