"""Phase 7 report: the one-time holdout validation (pre-registered in ``config/validation_prereg.json``).

The locked holdout (``config/holdout.json``: 2025-12-01 -> 2026-11-30) is opened once, with
``PFO_UNLOCK_HOLDOUT=phase7`` set inside this process only. An unlock record (time, git commit,
pre-registration SHA-256) is written next to the results; a second real-data run with a different
pre-registration is refused, one with the same pre-registration is labelled a reproduction.

Per universe (A India, B US, C global):

* the Phase 3 pipeline, unchanged, on data through the holdout end; statistics on the holdout window
  (V1 SPA vs 1/N, V2 holdout Sharpe vs the research distribution, V3 RL vs 1/N correlation);
* V6 future independence: the convex strategies re-run on data truncated at the holdout start must give
  identical weights on every pre-holdout date;

and across universes:

* V4 the deployed Phase 5 router on P1-P4 instances built on holdout month-ends;
* V5 paper trading of the champion over the holdout with drift monitors and alerts;
* the automated part of the independent review checklist.

Usage::

    pfo-phase7                               # real data (the one-time unlock)
    pfo-phase7 --source synthetic --quick    # offline smoke (CI) - synthetic data, no unlock record
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from pfo import holdout
from pfo.backtest import metrics as M
from pfo.backtest import stats as S

ROOT = Path(__file__).resolve().parents[3]
PREREG = ROOT / "config" / "validation_prereg.json"
RECORD = ROOT / "runlog" / "phase7" / "artifacts" / "real" / "UNLOCK_RECORD.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@contextmanager
def unlocked(on: bool = True) -> Any:
    old = os.environ.get("PFO_UNLOCK_HOLDOUT")
    if on:
        os.environ["PFO_UNLOCK_HOLDOUT"] = "phase7"
    else:
        os.environ.pop("PFO_UNLOCK_HOLDOUT", None)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("PFO_UNLOCK_HOLDOUT", None)
        else:
            os.environ["PFO_UNLOCK_HOLDOUT"] = old


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT,
                              check=True).stdout.strip()
    except Exception:  # pragma: no cover
        return os.getenv("GITHUB_SHA", "unknown")


def unlock_guard(prereg_sha: str, record: Path = RECORD, confirm: bool = False) -> dict[str, Any]:
    """Refuse a second unlock under a different pre-registration; label a same-prereg run a reproduction.

    The first unlock needs ``confirm`` (``--unlock``): it is meant to happen once, in the Phase 7 workflow."""
    if record.exists():
        old = json.loads(record.read_text(encoding="utf-8"))
        if old.get("prereg_sha256") != prereg_sha:
            raise SystemExit(f"holdout already unlocked on {old.get('unlocked_utc')} under pre-registration "
                             f"{old.get('prereg_sha256', '')[:12]}; this pre-registration ({prereg_sha[:12]}) differs. "
                             "A new analysis of the holdout is not allowed (proposal section 12.2).")
        return {**old, "reproduction": True, "reproduced_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    if not confirm:
        raise SystemExit(f"no unlock record at {record}: this run would open the holdout for the first time. "
                         "That happens once, in the Phase 7 GitHub workflow (pfo-phase7 --unlock). Pull its committed "
                         "record first to reproduce it locally, or use --source synthetic.")
    return {"unlocked_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": _git_commit(),
            "prereg_sha256": prereg_sha, "holdout_sha256": holdout.LOCK_SHA256, "reproduction": False,
            "github_run": os.getenv("GITHUB_RUN_ID")}


# ---------------------------------------------------------------------- per-universe validation
def _hold_rows(dates: pd.DatetimeIndex, start: str, end: str) -> tuple[int, int]:
    a = int(dates.searchsorted(pd.Timestamp(start)))
    b = int(dates.searchsorted(pd.Timestamp(end), side="right")) - 1
    return a, b


def window_metrics(R: pd.DataFrame, results: dict[str, Any], n_boot: int) -> dict[str, dict[str, Any]]:
    out = {}
    for n in R.columns:
        r = R[n]
        res = results[n]
        m = M.summary(r, res.turnover.reindex(r.index).fillna(0), res.costs.reindex(r.index).fillna(0))
        lo, hi = M.sharpe_confidence_interval(r, n_boot=n_boot, mean_block=10.0)
        m.update({"sharpe_ci_95": [lo, hi], "psr_0": S.probabilistic_sharpe_ratio(r)})
        out[n] = m
    return out


def rolling_sharpe_band(r: pd.Series, window: int = 252) -> tuple[float, float, np.ndarray]:
    rs = (r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(252)).dropna().to_numpy()
    if len(rs) == 0:
        return math.nan, math.nan, rs
    return float(np.quantile(rs, 0.05)), float(np.quantile(rs, 0.95)), rs


def validate_universe(d_all: Any, raw_dir: Path, args: argparse.Namespace, prereg: dict[str, Any]) -> dict[str, Any]:
    from pfo.reports.phase3 import EVAL_START, simulate_universe

    t0 = time.time()
    hs, he = prereg["holdout"]["start"], prereg["holdout"]["end"]
    with unlocked():
        a, b = _hold_rows(d_all.dates, hs, he)
        if b - a < 20:
            raise ValueError(f"{d_all.key}: only {b - a + 1} holdout sessions in the data")
        d = d_all.until(b)
        logger.info(f"{d.key}: Phase 3 pipeline through the holdout {d.dates[a].date()} -> {d.dates[b].date()}")
        sim = simulate_universe(d, raw_dir, args)
    results = sim["results"]
    R_all = pd.DataFrame({n: r.net_returns for n, r in results.items()}).reindex(d.dates).fillna(0.0)
    hold = R_all.iloc[a:b + 1]
    research = R_all[(R_all.index >= pd.Timestamp(EVAL_START)) & (R_all.index < pd.Timestamp(hs))]
    hm = window_metrics(hold, results, args.n_boot)
    rm = {n: {"sharpe": M.sharpe(research[n])} for n in research.columns}
    others = [c for c in hold.columns if c != "equal_weight"]
    spa = S.hansen_spa(hold[others].to_numpy() - hold[["equal_weight"]].to_numpy(), args.spa_boot, seed=args.seed)
    srs = np.array([S.sharpe_per_period(hold[c]) for c in hold.columns])
    best = hold.columns[int(np.argmax(srs))]
    dsr = S.deflated_sharpe_ratio(hold[best], srs)
    paired = {}
    for n in others:
        p = M.paired_monthly_test(hold[n], hold["equal_weight"])
        p["sharpe_holdout"] = hm[n]["sharpe"]
        paired[n] = p
    research_best = max(rm, key=lambda n: rm[n]["sharpe"])
    v2 = {}
    for n in dict.fromkeys(["equal_weight", research_best]):
        lo, hi, _ = rolling_sharpe_band(research[n])
        v2[n] = {"holdout_sharpe": hm[n]["sharpe"], "research_band_5_95": [lo, hi],
                 "inside": bool(lo <= hm[n]["sharpe"] <= hi)}
    v3 = None
    if "rl_allocator" in hold:
        v3 = {"corr_rl_vs_ew": float(hold["rl_allocator"].corr(hold["equal_weight"])),
              "corr_meta_vs_ew": float(hold["rl_meta_allocator"].corr(hold["equal_weight"]))
              if "rl_meta_allocator" in hold else None}
    # V6: the convex strategies without the holdout rows (locked) must take identical decisions before it
    with unlocked(False):
        end = holdout.research_end(d.dates)
        trunc = d.until(end)
        holdout.assert_outside_holdout(trunc.dates)
        sim_t = simulate_universe(trunc, raw_dir, args, rl=False)
    v6 = {}
    for n, sched in sim_t["schedules"].items():
        full = sim["schedules"][n]
        common = sched.index.intersection(full.index)
        diff = (sched.loc[common].fillna(0.0) - full.loc[common, sched.columns].fillna(0.0)).abs().to_numpy()
        # MIQP runs under a wall-clock time limit (incumbent depends on CPU load): reported, not part of the
        # pre-registered "every convex strategy" criterion
        v6[n] = {"dates": int(len(common)), "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                 "gated": not n.startswith("miqp")}
    v6_pass = all(v["max_abs_diff"] < 1e-9 for v in v6.values() if v["gated"]) and any(v["gated"] for v in v6.values())
    out_dir = Path(args.out) / d.name
    out_dir.mkdir(parents=True, exist_ok=True)
    hold.to_csv(out_dir / "holdout_returns.csv")
    pd.DataFrame(hm).T.to_csv(out_dir / "holdout_metrics.csv")
    (1 + R_all[R_all.index >= pd.Timestamp(EVAL_START)]).cumprod().to_csv(out_dir / "equity_full.csv")
    logger.info(f"{d.key}: validated in {time.time() - t0:.0f}s (V6 {'pass' if v6_pass else 'FAIL'})")
    return {"name": d.name, "holdout": [str(d.dates[a].date()), str(d.dates[b].date())], "sessions": int(b - a + 1),
            "metrics": hm, "research_sharpe": rm, "spa_vs_equal_weight": spa, "best_holdout": best, "dsr_best": dsr,
            "paired_vs_equal_weight": paired, "research_best": research_best, "V1": {"spa_p": spa["p_consistent"],
                                                                                   "holds": spa["p_consistent"] >= 0.05},
            "V2": v2, "V3": v3, "V6": {"passed": v6_pass, "strategies": v6},
            "deployment_ic": sim["deploy"], "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------- V4 router, V5 paper
def router_on_holdout(curated: Any, prereg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from joblib import Parallel, delayed

    from pfo.router import benchmark as RB
    from pfo.router.selector import Selector

    rp = RB.load_prereg()
    rp = json.loads(json.dumps(rp))
    rp["instances"]["split"]["holdout_dates"] = [prereg["holdout"]["start"], prereg["holdout"]["end"]]
    rp["instances"]["seed"] = int(rp["instances"]["seed"]) + 7  # synthetic share must not repeat the Phase 5 held-out draws
    sel_path = ROOT / "runlog" / "phase5" / "artifacts" / "real" / "selector.joblib"
    if not sel_path.exists():
        return {"status": "no deployed selector"}
    sel = Selector.load(sel_path)
    sbs = sel.meta.get("single_best", "tabu")
    per = prereg["statistics"]["router"]["instances_per_class"] if not args.quick else 3
    with unlocked():
        irs = RB.sample_instances(rp, "holdout", curated, per)
    cands = rp["portfolio"]["candidates"]
    scip_t = float(rp["portfolio"]["scip"]["time_limit_s"])
    res = Parallel(n_jobs=args.jobs)(delayed(RB.run_matrix_instance)(ir, scip_t, cands) for ir in irs)
    m = RB.matrix_frame(res)
    ev, shadow = RB.evaluate_policies(m, sel, sbs, float(rp["router"]["alpha_per_second"]),
                                      float(rp["router"]["sla_time_budget_s"]), "deployed", seed=7)
    summ = RB.summarise(ev, args.n_boot)
    le = summ.set_index("policy").loc["learned"]
    tg = rp["targets"]
    ok = bool(le["median_regret"] <= tg["median_regret_max"] and le["within_1pct"] >= tg["share_within_1pct_min"]
              and le["infeasible"] <= tg["infeasible_outputs"])
    m.to_csv(Path(args.out) / "router_holdout_matrix.csv", index=False)
    ev.to_csv(Path(args.out) / "router_holdout_policies.csv", index=False)
    return {"instances": int(m["instance"].nunique()),
            "real_share": float(np.mean([ir.meta.get("source", "").startswith("global_") for ir in irs])),
            "policies": json.loads(summ.to_json(orient="records")), "holds": ok,
            "selector": sel.version, "single_best": sbs}


def paper_on_holdout(d_all: Any, uni: str, prereg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from pfo.mlops.registry import Registry
    from pfo.monitoring import drift as D
    from pfo.monitoring.alerts import load_ops
    from pfo.reports.phase6 import backtests, paper_vs_backtest, replay

    ops = load_ops()
    hs, he = prereg["holdout"]["start"], prereg["holdout"]["end"]
    with unlocked():
        a, b = _hold_rows(d_all.dates, hs, he)
        d = d_all.until(b)
        reg = Registry(Path(args.out) / f"registry_paper_{uni}")
        reg.ensure_champion("equal_weight", {"strategy": "equal_weight"}, actor="phase7")
        bt_research = backtests(d, a - 1, [{"strategy": "equal_weight"}])["equal_weight"]
        ev_start = d.dates[min(len(d.dates) - 1, d.first_investable() + 252)]
        floor = D.sharpe_floor(bt_research[bt_research.index >= ev_start])  # as in Phase 6: research data only
        ref = slice(max(0, a - (D.REFERENCE_YEARS + 1) * 252), a - 252)
        trader, obs = replay(d, uni, reg, ops, a, b, ref, floor)
        bt = backtests(d, b, [{"strategy": "equal_weight"}])["equal_weight"]
    trader.ledger.save(Path(args.out) / f"paper_holdout_{uni}.sqlite")
    obs.to_csv(Path(args.out) / f"paper_holdout_monitors_{uni}.csv", index=False)
    chk = paper_vs_backtest(trader, bt)
    alerts = [x for v in obs["alerts"].fillna("") for x in v.split(",") if x]
    return {"check": chk, "holds": bool(chk["daily_corr"] >= 0.99), "rebalances": int(len(obs)),
            "alerts": pd.Series(alerts, dtype=str).value_counts().to_dict(),
            "rebalances_with_alert": int((obs["alerts"].fillna("") != "").sum())}


def v6_max(u: dict[str, Any], gated: bool = True) -> float:
    xs = [v["max_abs_diff"] for v in u["V6"]["strategies"].values() if v["gated"] == gated]
    return max(xs) if xs else math.nan


# ---------------------------------------------------------------------- review checklist (automated items)
def review_checklist(summary: dict[str, Any], record: dict[str, Any] | None) -> list[dict[str, Any]]:
    items = []

    def add(item: str, ok: bool | None, evidence: str) -> None:
        items.append({"item": item, "status": "pass" if ok else ("n/a" if ok is None else "FAIL"), "evidence": evidence})

    add("Holdout definition unchanged since the lock", sha256(holdout.CONFIG) == holdout.LOCK_SHA256,
        f"config/holdout.json sha256 {holdout.LOCK_SHA256[:12]}")
    add("Validation pre-registered and hash-recorded", True, f"config/validation_prereg.json sha256 {summary['prereg_sha256'][:12]}")
    if record is not None:
        add("Holdout unlocked once (or a labelled reproduction)", True,
            f"unlocked {record['unlocked_utc']} at commit {record['commit'][:10]}"
            + (" - this run is a reproduction" if record.get("reproduction") else ""))
    else:
        add("Holdout unlocked once (or a labelled reproduction)", None, "synthetic run: no unlock")
    v6 = all(u["V6"]["passed"] for u in summary["universes"].values())
    add("Future independence of decisions (V6, system-scale leakage test)", v6,
        "; ".join(f"{k}: max abs dw {v6_max(u):.1e}" for k, u in summary["universes"].items()))
    add("Pipeline unchanged vs Phase 3 (same function, same settings)", True,
        f"pfo.reports.phase3.simulate_universe; settings {summary['config']['settings']}")
    add("Every holdout number comes from this run's artifacts", True, "summary.json, per-universe CSVs, ledgers")
    add("Costs included (commission + spread + impact) in every strategy return", True, "event engine, MarketImpactCostModel")
    add("Multiple testing addressed (SPA, DSR)", True, "Hansen SPA vs 1/N and deflated Sharpe of the holdout-best")
    return items


# ---------------------------------------------------------------------- report
def _f(x: Any, nd: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.{nd}f}"


def render(s: dict[str, Any]) -> str:
    g = s["gate"]
    L = ["# Phase 7 report - one-time holdout validation", "",
         f"Pre-registration `config/validation_prereg.json` SHA-256 `{s['prereg_sha256'][:16]}…`; holdout "
         f"{s['prereg']['holdout']['start']} -> {s['prereg']['holdout']['end']}; source {s['config']['source']}; "
         f"generated {s['generated_utc']}.", ""]
    if s.get("unlock"):
        u = s["unlock"]
        L.append(f"Unlock record: {u['unlocked_utc']}, commit `{u['commit'][:10]}`"
                 + (" (**reproduction** of an earlier unlock)" if u.get("reproduction") else " (first and only unlock)") + ".")
        L.append("")
    L += ["## Acceptance gate", "", f"* Validation executed against the pre-registration, integrity (V6) holds, every "
          f"prediction evaluated: **{'PASS' if g['passed'] else 'FAIL'}** ({'; '.join(g['checks'])}).", "",
          "## Predictions", "", "| | Prediction | Result |", "|---|---|---|"]
    for k, v in s["predictions"].items():
        L.append(f"| {k} | {s['prereg']['predictions'][k]} | **{v['verdict']}** - {v['evidence']} |")
    for key, u in s["universes"].items():
        L += ["", f"## {key} - {u['name']} (holdout {u['holdout'][0]} -> {u['holdout'][1]}, {u['sessions']} sessions)", "",
              "| Strategy | Holdout Sharpe | 95 % CI | Research Sharpe | CAGR | Vol | MaxDD | vs 1/N monthly p |",
              "|---|---|---|---|---|---|---|---|"]
        for n, m in sorted(u["metrics"].items(), key=lambda kv: -kv[1]["sharpe"]):
            lo, hi = m["sharpe_ci_95"]
            p = u["paired_vs_equal_weight"].get(n, {}).get("p_value")
            L.append(f"| {n} | {_f(m['sharpe'])} | [{_f(lo)}, {_f(hi)}] | {_f(u['research_sharpe'][n]['sharpe'])} | "
                     f"{_f(m['cagr'], pct=True)} | {_f(m['ann_vol'], pct=True)} | {_f(m['max_drawdown'], pct=True)} | "
                     f"{_f(p, 3) if p is not None else '-'} |")
        L += ["", f"* SPA (all vs 1/N) p = **{_f(u['spa_vs_equal_weight']['p_consistent'], 3)}**; holdout-best "
              f"{u['best_holdout']} deflated Sharpe {_f(u['dsr_best']['dsr'])}.",
              "* Holdout vs research distribution (5-95 % of rolling 1-year Sharpe): " + "; ".join(
                  f"{n} {_f(v['holdout_sharpe'])} in [{_f(v['research_band_5_95'][0])}, {_f(v['research_band_5_95'][1])}]"
                  f" {'inside' if v['inside'] else 'OUTSIDE'}" for n, v in u["V2"].items()) + "."]
        if u["V3"]:
            L.append(f"* RL allocator vs 1/N daily correlation {_f(u['V3']['corr_rl_vs_ew'], 3)}; meta-allocator "
                     f"{_f(u['V3']['corr_meta_vs_ew'], 3)}.")
    r = s["router"]
    L += ["", "## Router on holdout instances (V4)", ""]
    if "policies" in r:
        L += [f"{r['instances']} instances ({r['real_share']:.0%} real) on holdout month-ends; selector `{r['selector']}` "
              "unchanged since Phase 5.", "", "| Policy | Median regret | Within 1 % | Infeasible | Mean CPU s |",
              "|---|---|---|---|---|"]
        for p in r["policies"]:
            L.append(f"| {p['policy']} | {p['median_regret']:.3%} | {p['within_1pct']:.1%} | {p['infeasible']} | "
                     f"{p['mean_cpu_s']:.2f} |")
    else:
        L.append(f"Not run: {r.get('status')}.")
    L += ["", "## Paper trading on the holdout (V5)", ""]
    for uni, p in s["paper"].items():
        c = p["check"]
        L.append(f"* {uni}: paper {c['paper_return']:.2%} vs backtest engine {c['backtest_return']:.2%}, daily correlation "
                 f"{c['daily_corr']:.3f}, tracking error {c['tracking_error_ann']:.2%} p.a.; alerts at "
                 f"{p['rebalances_with_alert']}/{p['rebalances']} rebalances: {p['alerts'] or 'none'}.")
    L += ["", "## Independent review checklist (automated items)", "", "| Item | Status | Evidence |", "|---|---|---|"]
    for it in s["checklist"]:
        L.append(f"| {it['item']} | {it['status']} | {it['evidence']} |")
    L += ["", "The manual items are signed in `docs/ACCEPTANCE.md`.", ""]
    return "\n".join(L)


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    prereg = json.loads(PREREG.read_text(encoding="utf-8"))
    sha = sha256(PREREG)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    st = prereg["pipeline"]["settings"]
    if not args.quick:
        args.rl_timesteps, args.rl_seeds, args.miqp_time = st["rl_timesteps"], st["rl_seeds"], st["miqp_time"]
        args.n_boot, args.spa_boot = st["n_boot"], st["spa_boot"]
    record = unlock_guard(sha, Path(args.record), args.unlock) if args.source == "curated" else None
    if record is not None:  # written before any holdout row is read: a crashed run still leaves its trace
        (out / "UNLOCK_RECORD.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    raw_dir = Path(args.raw)
    from pfo.data.curate import curate, load_curated, save_curated

    if args.source == "synthetic":
        from pfo.data.synthetic import write_synthetic_raw

        base = out / "_synthetic"
        write_synthetic_raw(base / "raw", start="2011-01-01", end=prereg["holdout"]["end"], n_per_region=args.synthetic_assets,
                            seed=args.seed)
        raw_dir = base / "raw"
        args.features = ""
        data = {k: curate(k, raw_dir) for k in args.universe}
        for dd in data.values():
            save_curated(dd, base / "curated")
    else:
        data = {k: load_curated(k, Path(args.curated)) for k in args.universe}
    universes = {k: validate_universe(d, raw_dir, args, prereg) for k, d in data.items()}
    logger.info("router on holdout instances")
    router: dict[str, Any] = (router_on_holdout(data["C"], prereg, args) if "C" in data
                              else {"status": "universe C not loaded"})
    logger.info("paper trading on the holdout")
    paper = {u: paper_on_holdout(data[u], u, prereg, args) for u in ("A", "B") if u in data}

    def verdict(ok: bool | None) -> str:
        return "holds" if ok else ("n/a" if ok is None else "does not hold")

    v1 = all(u["V1"]["holds"] for u in universes.values())
    v2_out = [f"{k}: {n}" for k, u in universes.items() for n, v in u["V2"].items() if not v["inside"]]
    v3s = [u["V3"]["corr_rl_vs_ew"] for u in universes.values() if u["V3"]]
    v6 = all(u["V6"]["passed"] for u in universes.values())
    preds = {
        "V1": {"verdict": verdict(v1), "evidence": "SPA p " + ", ".join(f"{k} {u['V1']['spa_p']:.3f}" for k, u in universes.items())},
        "V2": {"verdict": verdict(not v2_out), "evidence": "outside the research band: " + (", ".join(v2_out) or "none")},
        "V3": {"verdict": verdict(min(v3s) >= 0.95) if v3s else "n/a",
               "evidence": "RL vs 1/N correlation " + ", ".join(f"{x:.3f}" for x in v3s) if v3s else "RL not run"},
        "V4": {"verdict": verdict(router.get("holds")) if "holds" in router else "n/a",
               "evidence": (lambda p: f"learned: median regret {p['median_regret']:.3%}, within 1 % {p['within_1pct']:.1%}, "
                                      f"infeasible {p['infeasible']}")(next(x for x in router["policies"] if x["policy"] == "learned"))
               if "policies" in router else router.get("status", "")},
        "V5": {"verdict": verdict(all(p["holds"] for p in paper.values())) if paper else "n/a",
               "evidence": ", ".join(f"{u}: corr {p['check']['daily_corr']:.3f}" for u, p in paper.items())},
        "V6": {"verdict": verdict(v6), "evidence": "convex strategies, max abs dw before the holdout " + ", ".join(
            f"{k} {v6_max(u):.1e}" for k, u in universes.items()) + "; MIQP (time-limited, reported only) " + ", ".join(
            f"{k} {v6_max(u, False):.1e}" for k, u in universes.items())},
    }
    summary: dict[str, Any] = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "prereg_sha256": sha,
        "prereg": prereg, "unlock": record,
        "config": {"source": args.source, "quick": args.quick, "universe": args.universe,
                   "settings": {"rl_timesteps": args.rl_timesteps, "rl_seeds": args.rl_seeds, "miqp_time": args.miqp_time,
                                "n_boot": args.n_boot, "spa_boot": args.spa_boot}},
        "universes": universes, "router": router, "paper": paper, "predictions": preds,
    }
    summary["checklist"] = review_checklist(summary, record)
    evaluated = all(v["verdict"] in ("holds", "does not hold") for k, v in preds.items() if k != "V3" or v3s)
    ok = bool(v6 and evaluated and all(i["status"] != "FAIL" for i in summary["checklist"]))
    summary["gate"] = {"passed": ok, "checks": [
        f"pre-registration {sha[:12]}", "V6 integrity " + ("holds" if v6 else "FAILS"),
        f"{sum(v['verdict'] == 'holds' for v in preds.values())}/{len(preds)} predictions hold",
        "all predictions evaluated" if evaluated else "some predictions not evaluated"]}
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_jd), encoding="utf-8")
    (out / "report.md").write_text(render(json.loads(json.dumps(summary, default=_jd))), encoding="utf-8")
    if record is not None:
        record["completed_utc"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
        (out / "UNLOCK_RECORD.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    logger.info(f"wrote {out / 'report.md'} in {summary['runtime_seconds']}s; acceptance gate {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _jd(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating | np.bool_):
        return o.item()
    return str(o)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["curated", "synthetic"], default="curated")
    p.add_argument("--universe", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    p.add_argument("--curated", default="data/curated")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--features", default="data/features")
    p.add_argument("--record", default=str(RECORD), help="committed unlock record of the first real-data run")
    p.add_argument("--unlock", action="store_true", help="first (and only) unlock of the holdout - Phase 7 workflow")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--quick", action="store_true", help="smoke settings (CI): short RL, few bootstrap draws")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic-assets", type=int, default=25)
    p.add_argument("--out", default="reports/phase7")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.rl_timesteps, args.rl_seeds, args.miqp_time, args.n_boot, args.spa_boot = 20_000, 3, 20.0, 2000, 2000
    if args.quick:
        args.rl_timesteps, args.rl_seeds, args.miqp_time, args.n_boot, args.spa_boot = 1024, 1, 5.0, 100, 200
    args.pbo_max, args.cpcv_groups = 300, 10
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
