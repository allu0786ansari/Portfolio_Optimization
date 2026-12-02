"""Phase 4 report: pre-registered quantum / quantum-inspired benchmark (RQ3).

Runs the benchmark fixed in ``config/quantum_prereg.json`` (its SHA-256 is recorded):
instance library P1-P4 (real global-universe windows before the locked holdout,
5-factor synthetic otherwise), SCIP best-known baseline, penalty tuning, every
applicable solver x evaluation seeds with separately timed post-processing,
gate-model circuit statistics, statistics for H1-H4, and the credential-gated
hardware stage (IBM Quantum, D-Wave).

Usage::

    pfo-phase4                               # full pre-registered run (uses data/curated if present)
    pfo-phase4 --quick                       # small sizes, 3 seeds (smoke)
    pfo-phase4 --source synthetic --quick    # offline CI smoke run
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
from pfo.quantum import benchmark as B
from pfo.quantum.instances import PREREG, instance_library, load_prereg, prereg_sha256

QUICK_MAX = {"P1": 20, "P2": 10, "P3": 8, "P4": 10}


def _f(x: Any, nd: int = 3, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else "inf"
    return f"{x:.2%}" if pct else f"{x:.{nd}g}"


def select_instances(lib: list, quick: bool, max_vars: int | None) -> list:
    out = []
    for ir in lib:
        if quick and ir.n_assets > QUICK_MAX[ir.problem]:
            continue
        if max_vars and ir.n_vars > max_vars:
            continue
        out.append(ir)
    return out


def render(s: dict[str, Any]) -> str:
    g = s["gate"]
    h = s["statistics"]["hypotheses"]
    L = ["# Phase 4 report - pre-registered quantum benchmark (RQ3)", "",
         f"Pre-registration `config/quantum_prereg.json` SHA-256 `{s['prereg_sha256'][:16]}…`; "
         f"{s['n_instances']} instances, {len(s['config']['seeds'])} seeds per solver and instance, "
         f"SCIP limit {s['config']['scip_time']} s; generated {s['generated_utc']}.", "",
         "## Exit gate", "", f"* Pre-registered benchmark executed, results stored: **{'PASS' if g['passed'] else 'FAIL'}** "
         f"({'; '.join(g['checks'])}).", "", "## Instances", "",
         "| Instance | Vars | Degree | Terms | Source | SCIP | SCIP gap | Best known from | Penalty × |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in s["tables"]["instances"]:
        L.append(f"| {r['instance']} | {r['n_vars']} | {r['degree']} | {r['terms']} | {r['source']} | {r['scip_status']} "
                 f"({r['scip_seconds']:.0f} s) | {_f(r['scip_gap'], pct=True)} | {r['best_known_from']} | {r['penalty_mult']} |")
    L += ["", "## Results by class (median over instances of the per-instance median over seeds)", "",
          "| Class | Solver | Inst. | Raw gap | 95 % CI | After post-proc. | P(hit 0.1 %) | Feasible | Time (s) | TTS99 (s) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["statistics"]["by_class"]:
        L.append(f"| {r['problem']} | {r['solver']} | {r['instances']} | {_f(r['median_raw_gap'], pct=True)} | "
                 f"[{_f(r['ci_low'], pct=True)}, {_f(r['ci_high'], pct=True)}] | {_f(r['median_pp_gap'], pct=True)} | "
                 f"{_f(r['mean_p_hit'], 2)} | {_f(r['mean_feasible_rate'], 2)} | {_f(r['median_seconds'])} | "
                 f"{_f(r['median_tts99_s'])} |")
    L += ["", "Raw gaps are capped at 1000 % for runs without a feasible sample.", "", "## Hypotheses", ""]
    h1 = h["H1"]
    L.append(f"* **H1** (no solver beats SA on P1/P2): **{'supported' if h1['supported'] else 'rejected'}** - "
             f"{h1['n_tests']} tests ({h1['n_with_power']} with >= 6 paired instances); beating SA: "
             f"{', '.join(h1['solvers_beating_sa']) or 'none'}. {h1['note']}")
    h2 = h["H2"]
    parts = [f"{k}: native {_f(v['median_native'], pct=True)} on {v['median_vars_native']:.0f} vars vs quadratized "
             f"{_f(v['median_quadratized'], pct=True)} on {v['median_vars_quadratized']:.0f} vars (p worse {_f(v['p_native_worse'])})"
             for k, v in h2["by_class"].items()]
    L.append(f"* **H2** (native HUBO no worse than quadratized): **{'supported' if h2['supported'] else 'rejected'}** - "
             f"{'; '.join(parts) or 'not run'}.")
    h3 = h["H3"]
    clos = ", ".join(f"{k} {v:.0%}" for k, v in sorted(h3["median_gap_closed_by_postprocessing"].items()))
    L.append(f"* **H3** (post-processing closes most of every gap): **{'supported' if h3['supported'] else 'rejected'}** - "
             f"median share of the gap closed: {clos}. Gate-model simulators with more raw hits than random sampling "
             f"(Fisher p < 0.05): {', '.join(h3['quantum_better_than_random']) or 'none'}.")
    h4 = h["H4"]
    if h4.get("supported") is None:
        L.append("* **H4** (XY mixer feasibility): not run.")
    else:
        L.append(f"* **H4** (XY-mixer QAOA more feasible than penalty QAOA on P1): **{'supported' if h4['supported'] else 'rejected'}**"
                 f" - mean feasible rate {h4['mean_feasible_xy']:.2f} vs {h4['mean_feasible_penalty']:.2f} over {h4['pairs']} "
                 f"runs (p {_f(h4['p'])}).")
    L += ["", "## Solver vs SA (one-sided Wilcoxon, Holm over all tests)", "",
          "| Class | Solver | Pairs | Median gap diff | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for t in s["statistics"]["tests"]:
        L.append(f"| {t['problem']} | {t['solver']} | {t['pairs']} | {_f(t['median_diff'], pct=True)} | {_f(t['p'])} | "
                 f"{_f(t.get('p_holm'))} |")
    if s["tables"]["circuits"]:
        L += ["", "## Gate-model circuits (transpiled to {rz, sx, x, cz}, all-to-all)", "",
              "| Instance | Solver | Qubits | p | Pauli terms | Depth | Two-qubit gates |", "|---|---|---|---|---|---|---|"]
        for c in s["tables"]["circuits"]:
            L.append(f"| {c['instance']} | {c['solver']} | {c['qubits']} | {c['p']} | {c['pauli_terms']} | {c['depth']} | "
                     f"{c['two_qubit_gates']} |")
    L += ["", "## Hardware", ""]
    for r in s["hardware"]:
        L.append(f"* {r['provider']}{' ' + r['instance'] if r.get('instance') else ''}"
                 f"{' ' + r['mode'] if r.get('mode') else ''}: {r['status']}"
                 + (f" - feasible {r['feasible_rate']:.2f}, raw gap {_f(r['raw_gap'], pct=True)}" if r["status"] == "run" else ""))
    L += ["", "## Reading this report", "",
          "* The raw gap judges the solver; post-processing (repair + lot moves) is classical and reported separately, "
          "because it reaches the optimum even from random samples on most instances.",
          "* Gate-model solvers (QAOA, XY-QAOA, CVaR-VQA, BF-DCQO open approximation) run on an exact statevector "
          "simulator up to 16 qubits; their wall-clock time is simulator time, not device time.",
          "* `bf_dcqo_open` is our open re-implementation of the published idea (bias fields + first-order "
          "counterdiabatic terms); it is not Kipu Quantum's product.",
          "* Their classical angle optimisation uses exact (noise-free, infinite-shot) expectation values; only the final "
          "samples are drawn with finite shots. On hardware both would be noisy, so simulator results are an upper bound.",
          "* Transpiled depths are for all-to-all connectivity; the XY-QAOA depth is dominated by generic state "
          "preparation of the Dicke state (`initialize`), which a dedicated Dicke circuit would shrink to O(n k) gates.",
          f"* Instances use data before the locked holdout ({s['holdout_start']}); P5 (QOBLIB) is deferred.", ""]
    return "\n".join(L)


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records")) if len(df) else []


def run(args: argparse.Namespace) -> int:
    t0 = time.time()
    prereg = load_prereg(Path(args.prereg))
    sha = prereg_sha256(Path(args.prereg))
    seeds = B.parse_seeds(prereg["seeds"]["evaluation"])[: args.seeds] if args.seeds else B.parse_seeds(
        prereg["seeds"]["evaluation"])
    root = Path(args.curated) if args.source == "curated" else None
    lib = select_instances(instance_library(prereg, root), args.quick, args.max_vars)
    out = Path(args.out)
    (out / "instances").mkdir(parents=True, exist_ok=True)
    for ir in lib:
        ir.save(out / "instances" / f"{ir.name}.npz")
    key = {"prereg_sha256": sha, "seeds": seeds, "scip_time": args.scip_time, "solvers": args.solvers}
    cache = out / "results"
    cache.mkdir(exist_ok=True)
    done: dict[str, dict] = {}
    for ir in lib:
        # match by instance name (deterministic: class, size, replicate, data date); the content digest is
        # recorded but not required to match bit for bit, because BLAS reductions differ in the last bits
        # across CPUs. Re-running on the same curated data therefore reuses the cache.
        for f in sorted(cache.glob(f"{ir.name}_*.json")):
            blob = json.loads(f.read_text(encoding="utf-8"))
            if blob.get("key") == key:
                done[ir.name] = blob["result"]
                break
    todo = [ir for ir in lib if ir.name not in done and (not args.classes or ir.problem in args.classes)
            and (not args.only or any(ir.name.startswith(o) for o in args.only))]
    missing_results = []
    if args.report_only:
        missing_results = [ir.name for ir in todo]
        todo = []
    logger.info(f"{len(lib)} instances ({len(done)} cached, {len(todo)} to run), {len(seeds)} seeds, {args.jobs} worker(s)")
    from joblib import Parallel, delayed

    def _one(ir: Any) -> dict:
        r = B.run_instance(ir, prereg, seeds, args.scip_time, args.solvers, B.scip_memory_per_job(args.jobs))
        (cache / f"{ir.name}_{ir.digest()}.json").write_text(json.dumps({"key": key, "result": r}, default=_json_default),
                                                             encoding="utf-8")
        return r

    for r in Parallel(n_jobs=args.jobs, verbose=5)(delayed(_one)(ir) for ir in todo):
        done[r["instance"]] = r
    if args.classes:
        lib = [ir for ir in lib if ir.problem in args.classes]
        if args.run_only:
            logger.info(f"--run-only: {len(todo)} instance results written to {cache}")
            return 0
    results = [done[ir.name] for ir in lib if ir.name in done]
    lib_run = [ir for ir in lib if ir.name in done]
    tables = B.finalise(results)
    stats = B.statistics(tables, args.n_boot, prereg["statistics"]["alpha"])
    hw = B.hardware_stage(lib_run, tables, prereg, results) if not args.no_hardware else [
        {"provider": "all", "status": "not run: --no-hardware"}]
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    inst = tables["instances"]
    expected = {(ir.name, sv.name) for ir in lib_run for sv in B.solver_registry(prereg)
                if not args.solvers or sv.name in args.solvers}
    cells = set(zip(tables["runs"]["instance"], tables["runs"]["solver"], strict=True)) if len(tables["runs"]) else set()
    skipped = set(zip(tables["skipped"]["instance"], tables["skipped"]["solver"], strict=True)) if len(
        tables["skipped"]) else set()
    missing = expected - cells - skipped
    checks = [f"prereg sha256 {sha[:12]}", f"{len(cells)} solver x instance cells run, {len(skipped)} not applicable, "
              f"{len(missing)} missing"]
    ok = not missing and not missing_results
    if missing_results:
        checks.append(f"{len(missing_results)} instances without results: {', '.join(missing_results)}")
    bad = inst[inst["solver_beats_proven_optimum"] | ~inst["brute_matches_scip"]]
    checks.append("exact baseline consistent" if bad.empty else f"baseline inconsistent on {list(bad['instance'])}")
    ok &= bad.empty
    leak = [ir.name for ir in lib if ir.meta.get("source", "").startswith("global_")
            and np.datetime64(ir.meta["source"].split("_")[1]) >= np.datetime64(holdout.holdout_start().date())]
    checks.append("instances before holdout" if not leak else f"HOLDOUT TOUCHED by {leak}")
    ok &= not leak
    checks.append("hardware: " + "; ".join(sorted({r["status"] for r in hw if r["status"].startswith("not run")}) or ["run"]))
    summary = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "prereg_sha256": sha, "holdout_start": str(holdout.holdout_start().date()), "n_instances": len(lib),
        "config": {"source": args.source, "quick": args.quick, "seeds": seeds, "scip_time": args.scip_time,
                   "jobs": args.jobs, "solvers": args.solvers or "all", "max_vars": args.max_vars},
        "gate": {"passed": bool(ok), "checks": checks}, "statistics": stats, "hardware": hw,
        "tables": {"instances": _records(inst), "circuits": _records(tables["circuits"])},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
    (out / "report.md").write_text(render(summary), encoding="utf-8")
    logger.info(f"wrote {out / 'report.md'} in {summary['runtime_seconds']}s; exit gate {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating | np.bool_):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return str(o)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["curated", "synthetic"], default="curated",
                   help="curated: real global-universe windows where available (falls back to synthetic per instance)")
    p.add_argument("--curated", default="data/curated")
    p.add_argument("--prereg", default=str(PREREG))
    p.add_argument("--seeds", type=int, default=0, help="use only the first N evaluation seeds (0 = all, as registered)")
    p.add_argument("--scip-time", type=float, default=None, help="default: the pre-registered limit")
    p.add_argument("--solvers", nargs="+", default=None, help="subset of solvers (default: all registered)")
    p.add_argument("--max-vars", type=int, default=None, help="skip instances with more binary variables")
    p.add_argument("--jobs", type=int, default=B.default_jobs())
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--no-hardware", action="store_true", help="skip the credential-gated hardware stage")
    p.add_argument("--classes", nargs="+", default=None, choices=["P1", "P2", "P3", "P4"],
                   help="run only these classes (results are cached per instance in <out>/results)")
    p.add_argument("--run-only", action="store_true", help="with --classes: run and cache, no report (CI matrix)")
    p.add_argument("--only", nargs="+", default=None,
                   help="with --run-only: run only instances whose name starts with one of these (e.g. P3_N20_r0)")
    p.add_argument("--report-only", action="store_true", help="report from cached results only; never run solvers")
    p.add_argument("--quick", action="store_true", help="small sizes, 3 seeds, 15 s SCIP limit")
    p.add_argument("--out", default="reports/phase4")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prereg = load_prereg(Path(args.prereg))
    if args.scip_time is None:
        args.scip_time = 15.0 if args.quick else float(prereg["exact_baseline"]["time_limit_s"])
    if args.n_boot is None:
        args.n_boot = 200 if args.quick else int(prereg["statistics"]["bootstrap_resamples"])
    if args.quick and not args.seeds:
        args.seeds = 3
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
