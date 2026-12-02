"""Phase 5 report: Solver Router evaluation (RQ4), pre-registered in ``config/router_prereg.json``.

1. Sample the training and held-out instance sets (P1-P4; real global-universe windows, synthetic otherwise).
2. Run every capable candidate on every instance through the router's code path (cached per instance).
3. Train the learned selector on the training split only; pick the single best solver on training data.
4. Evaluate the policies offline on the held-out split (deployed: certificate + polish + safety net; and raw).
5. Run the real router end to end on a held-out subset (online check), save the selector, write the report.

Usage::

    pfo-phase5                              # full pre-registered run (data/curated if present)
    pfo-phase5 --quick                      # 8 + 4 instances per class
    pfo-phase5 --source synthetic --quick   # offline CI smoke run
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from pfo import holdout
from pfo.router import benchmark as RB
from pfo.router.selector import Selector


def _pct(x: float) -> str:
    return "inf" if not math.isfinite(x) else f"{x:.3%}"


def render(s: dict[str, Any]) -> str:
    g = s["gate"]
    t = s["targets"]
    L = ["# Phase 5 report - Solver Router (RQ4)", "",
         f"Pre-registration `config/router_prereg.json` SHA-256 `{s['prereg_sha256'][:16]}…`; "
         f"{s['n_train']} training and {s['n_heldout']} held-out instances; candidates: {', '.join(s['candidates'])}; "
         f"generated {s['generated_utc']}.", "", "## Exit gate", "",
         f"* Router regret target met on held-out instances: **{'PASS' if g['passed'] else 'FAIL'}** "
         f"({'; '.join(g['checks'])}).", "",
         f"Targets (learned policy, deployed): median regret <= {t['median_regret_max']:.1%}, >= "
         f"{t['share_within_1pct_min']:.0%} of instances within 1 %, {t['infeasible_outputs']} infeasible outputs, "
         "mean CPU cost below race-all.", ""]
    for mode, title in (("deployed", "Deployed router (certificate + polish + safety net)"),
                        ("raw", "Selection quality alone (raw certified samples, no polish, no safety net)")):
        L += [f"## {title}", "",
              "| Policy | Median regret | 95 % CI | Mean | P90 | Within 1 % | Infeasible | Mean CPU s | Median / P95 latency s | Most chosen |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in s["policies"][mode]:
            ch = ", ".join(f"{k} {v}" for k, v in list(r["choices"].items())[:4])
            L.append(f"| {r['policy']} | {_pct(r['median_regret'])} | [{_pct(r['median_ci'][0])}, {_pct(r['median_ci'][1])}] | "
                     f"{_pct(r['mean_regret'])} | {_pct(r['p90_regret'])} | {r['within_1pct']:.1%} | {r['infeasible']} | "
                     f"{r['mean_cpu_s']:.2f} | {r['median_latency_s']:.2f} / {r['p95_latency_s']:.2f} | {ch} |")
        pt = s["paired"][mode]
        L += ["", f"Learned vs single best ({s['single_best'][mode]}), one-sided Wilcoxon on per-instance regret: "
              f"p = {pt.get('p', float('nan')):.3g} over {pt.get('pairs', 0)} instances.", ""]
    L += ["## By class (deployed, learned policy)", "", "| Class | Instances | Median regret | Within 1 % | Mean CPU s | Race-all CPU s |",
          "|---|---|---|---|---|---|"]
    for r in s["by_class"]:
        L.append(f"| {r['problem']} | {r['instances']} | {_pct(r['median_regret'])} | {r['within_1pct']:.1%} | "
                 f"{r['cpu_learned']:.2f} | {r['cpu_race']:.2f} |")
    L += ["", "## Per-solver results on the held-out set (polished gap to the per-instance best)", "",
          "| Solver | Instances | Median gap | Best on | Median raw gap | Median seconds |", "|---|---|---|---|---|---|"]
    for r in s["solvers"]:
        L.append(f"| {r['solver']} | {r['instances']} | {_pct(r['median_gap'])} | {r['best_share']:.0%} | "
                 f"{_pct(r['median_raw_gap'])} | {r['median_seconds']:.2f} |")
    o = s["online"]
    L += ["", "## Online check (real router, learned policy, parallel candidates)", "",
          f"{o['n']} held-out instances: {o['feasible']} feasible, decision = offline top choice on {o['agree']:.0%}, "
          f"fallback used {o['fallback']} times, latency median {o['latency_median_s']:.2f} s / max {o['latency_max_s']:.2f} s.",
          "", f"Thompson-sampling shadow: {s['shadow']['logged']} decisions logged, "
          f"{s['shadow']['agree']} agree with the deployed choice.", "",
          "## Reading this report", "",
          "* Regret = (certified objective of the policy's answer - best certified objective of any solver on that instance) "
          "/ |best|. The best is taken over every candidate plus the safety net, all polished.",
          "* *Deployed* is what the service returns. *Raw* removes polishing and the safety net, to show how much the "
          "choice of solver matters by itself.",
          "* CPU seconds add up every solver run for a request (racing pays for all of them); latency is the slowest "
          "run (parallel execution).",
          f"* Training instances end before the held-out ones start; both end before the locked holdout ({s['holdout_start']}).",
          ""]
    return "\n".join(L)


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records")) if len(df) else []


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    prereg = RB.load_prereg(Path(args.prereg))
    sha = RB.prereg_sha256(Path(args.prereg))
    cands = prereg["portfolio"]["candidates"]
    scip_t = float(prereg["portfolio"]["scip"]["time_limit_s"])
    curated = None
    if args.source == "curated":
        from pfo.data.curate import load_curated

        try:
            curated = load_curated("C", Path(args.curated))
        except FileNotFoundError:
            logger.warning("no curated global universe found: every instance is synthetic")
    per = {"train": args.per_class_train, "heldout": args.per_class_heldout}
    lib = {sp: RB.sample_instances(prereg, sp, curated, per[sp]) for sp in ("train", "heldout")}
    allirs = lib["train"] + lib["heldout"]
    out = Path(args.out)
    cache = out / "results"
    cache.mkdir(parents=True, exist_ok=True)
    key = {"prereg_sha256": sha, "scip_time": scip_t, "candidates": cands}
    done: dict[str, dict] = {}
    for ir in allirs:
        f = cache / f"{ir.name}.json"
        if f.exists():
            blob = json.loads(f.read_text(encoding="utf-8"))
            if blob.get("key") == key and blob["result"].get("params") == json.loads(json.dumps(ir.meta["params"])):
                done[ir.name] = blob["result"]
    todo = [ir for ir in allirs if ir.name not in done and (not args.classes or ir.problem in args.classes)]
    if args.report_only:
        todo = []
    logger.info(f"{len(allirs)} instances ({len(done)} cached, {len(todo)} to run), {args.jobs} worker(s)")
    from joblib import Parallel, delayed

    def _one(ir: Any) -> dict:
        r = RB.run_matrix_instance(ir, scip_t, cands)
        (cache / f"{ir.name}.json").write_text(json.dumps({"key": key, "result": r}, default=_jd), encoding="utf-8")
        return r

    for r in Parallel(n_jobs=args.jobs, verbose=5)(delayed(_one)(ir) for ir in todo):
        done[r["instance"]] = r
    if args.run_only:
        logger.info(f"--run-only: {len(todo)} instance results written to {cache}")
        return 0
    missing = [ir.name for ir in allirs if ir.name not in done]
    m = RB.matrix_frame([done[ir.name] for ir in allirs if ir.name in done])
    m.to_csv(out / "matrix.csv", index=False)
    train, test = m[m["split"] == "train"], m[m["split"] == "heldout"]
    alpha = float(prereg["router"]["alpha_per_second"])
    beta = float(prereg["router"]["beta_per_usd"])
    sla_s = float(prereg["router"]["sla_time_budget_s"])
    trn = train[train["solver"] != "safety_net"]
    sel = {"deployed": Selector.fit(trn, alpha, beta, n_boot=args.n_models, gap_col="gap", time_col="seconds"),
           "raw": Selector.fit(trn, alpha, beta, n_boot=args.n_models, gap_col="raw_gap", time_col="raw_seconds")}
    sbs = {"deployed": RB.single_best_solver(train, alpha, "gap", "seconds"),
           "raw": RB.single_best_solver(train, alpha, "raw_gap", "raw_seconds")}
    policies, paired, evs, shadow = {}, {}, {}, {}
    for mode in ("deployed", "raw"):
        ev, sh = RB.evaluate_policies(test, sel[mode], sbs[mode], alpha, sla_s, mode, seed=1)
        ev.to_csv(out / f"policy_eval_{mode}.csv", index=False)
        evs[mode] = ev
        shadow[mode] = sh
        policies[mode] = _records(RB.summarise(ev, args.n_boot))
        paired[mode] = RB.paired_test(ev)
    sel["deployed"].meta.update({"prereg_sha256": sha, "trained_on": "train split", "single_best": sbs["deployed"]})
    sel["deployed"].save(out / "selector.joblib")
    ev = evs["deployed"]
    by_class = []
    for prob, g in ev.groupby("problem"):
        le, ra = g[g["policy"] == "learned"], g[g["policy"] == "race_all"]
        by_class.append({"problem": prob, "instances": len(le), "median_regret": float(le["regret"].median()),
                         "within_1pct": float((le["regret"] <= 0.01).mean()), "cpu_learned": float(le["cpu_s"].mean()),
                         "cpu_race": float(ra["cpu_s"].mean())})
    solvers = []
    for sv, g in test.groupby("solver"):
        best_share = float((g["gap"] <= 1e-9).mean())
        solvers.append({"solver": sv, "instances": int(g["instance"].nunique()), "median_gap": float(g["gap"].median()),
                        "best_share": best_share, "median_raw_gap": float(g["raw_gap"].replace(np.inf, 10).median()),
                        "median_seconds": float(g["seconds"].median())})
    # online check: real router on a stratified held-out subset
    sub = []
    for cls in ("P1", "P2", "P3", "P4"):
        sub += [ir for ir in lib["heldout"] if ir.problem == cls and ir.name in done][: args.online_per_class]
    on = RB.online_check(sub, sel["deployed"], sla_s, cands, scip_t) if sub else pd.DataFrame()
    on.to_csv(out / "online_check.csv", index=False)
    online = {"n": len(on), "feasible": int(on["feasible"].sum()) if len(on) else 0,
              "agree": float((on["chosen"].eq(on["decision"]) | on["fallback"]).mean()) if len(on) else math.nan,
              "fallback": int(on["fallback"].sum()) if len(on) else 0,
              "latency_median_s": float(on["latency_s"].median()) if len(on) else math.nan,
              "latency_max_s": float(on["latency_s"].max()) if len(on) else math.nan}
    # gate
    tg = prereg["targets"]
    pol = {r["policy"]: r for r in policies["deployed"]}
    le, ra = pol["learned"], pol["race_all"]
    checks = [f"prereg sha256 {sha[:12]}",
              f"median regret {_pct(le['median_regret'])} (<= {tg['median_regret_max']:.1%})",
              f"within 1 % {le['within_1pct']:.1%} (>= {tg['share_within_1pct_min']:.0%})",
              f"infeasible {le['infeasible']}", f"CPU {le['mean_cpu_s']:.2f} s vs race-all {ra['mean_cpu_s']:.2f} s",
              f"online check: {online['feasible']}/{online['n']} feasible"]
    ok = (le["median_regret"] <= tg["median_regret_max"] and le["within_1pct"] >= tg["share_within_1pct_min"]
          and le["infeasible"] == tg["infeasible_outputs"] and le["mean_cpu_s"] < ra["mean_cpu_s"]
          and online["feasible"] == online["n"] and not missing)
    if missing:
        checks.append(f"{len(missing)} instances without results")
    leak = [ir.name for ir in allirs if ir.meta.get("source", "").startswith("global_")
            and pd.Timestamp(ir.meta["source"].split("_")[1]) >= holdout.holdout_start()]
    late_train = [ir.name for ir in lib["train"] if ir.meta.get("source", "").startswith("global_")
                  and pd.Timestamp(ir.meta["source"].split("_")[1]) > pd.Timestamp(prereg["instances"]["split"]["train_dates"][1])]
    checks.append("instances before holdout, train before held-out" if not leak and not late_train
                  else f"SPLIT VIOLATION {leak + late_train}")
    ok = bool(ok and not leak and not late_train)
    summary = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "prereg_sha256": sha,
        "holdout_start": str(holdout.holdout_start().date()), "candidates": cands,
        "n_train": int(train["instance"].nunique()), "n_heldout": int(test["instance"].nunique()),
        "real_share": float(np.mean([ir.meta.get("source", "").startswith("global_") for ir in allirs])),
        "targets": tg, "gate": {"passed": ok, "checks": checks}, "single_best": sbs, "policies": policies,
        "paired": paired, "by_class": by_class, "solvers": solvers, "online": online, "shadow": shadow["deployed"],
        "selector": {"path": "selector.joblib", "version": sel["deployed"].version, **sel["deployed"].meta},
        "config": {"source": args.source, "per_class": per, "jobs": args.jobs},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_jd), encoding="utf-8")
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    logger.info(f"wrote {out / 'report.md'} in {summary['runtime_seconds']}s; exit gate {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _jd(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating | np.bool_):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["curated", "synthetic"], default="curated")
    p.add_argument("--curated", default="data/curated")
    p.add_argument("--prereg", default=str(RB.PREREG))
    p.add_argument("--per-class-train", type=int, default=None, help="default: pre-registered (60)")
    p.add_argument("--per-class-heldout", type=int, default=None, help="default: pre-registered (30)")
    p.add_argument("--classes", nargs="+", default=None, choices=["P1", "P2", "P3", "P4"])
    p.add_argument("--run-only", action="store_true", help="run and cache the matrix, no report (CI matrix)")
    p.add_argument("--report-only", action="store_true", help="report from cached results only")
    p.add_argument("--jobs", type=int, default=None)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-models", type=int, default=20, help="bootstrap models for the Thompson shadow")
    p.add_argument("--online-per-class", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="8 training + 4 held-out instances per class")
    p.add_argument("--out", default="reports/phase5")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pr = RB.load_prereg(Path(args.prereg))["instances"]["per_class"]
    if args.quick:
        args.per_class_train = args.per_class_train or 8
        args.per_class_heldout = args.per_class_heldout or 4
        args.n_boot, args.n_models, args.online_per_class = 200, 5, 2
    args.per_class_train = args.per_class_train or pr["train"]
    args.per_class_heldout = args.per_class_heldout or pr["heldout"]
    if args.jobs is None:
        from pfo.quantum.benchmark import default_jobs

        args.jobs = default_jobs()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
