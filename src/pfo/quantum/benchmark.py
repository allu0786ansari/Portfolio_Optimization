"""Pre-registered benchmark runner (Phase 4, RQ3).

Pipeline per instance (one worker process each):

1. best-known baseline: SCIP in integer lot space (time limit from the pre-registration),
   cross-checked by brute force for <= 20 variables;
2. penalty tuning: A x {1, 0.3, 0.1} with SA on the tuning seeds, scored by feasible-rate x (1 - median gap);
3. every applicable solver x 30 evaluation seeds; raw samples scored on the *true* objective
   (penalty-free, feasible samples only); the 10 best samples (penalised energy) post-processed
   and timed separately;
4. gate-model circuit statistics (depth, two-qubit gates after transpilation) for the QAOA variants.

Gaps are computed afterwards against the best known value (SCIP optimum when proven, otherwise the best
of SCIP and every solver). Statistics: bootstrap CIs, paired Wilcoxon against SA with Holm, H1-H4.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as st

from pfo.quantum import heuristics as H
from pfo.quantum import qsim as Q
from pfo.quantum.exact import brute_force, scip_exact
from pfo.quantum.ir import Compiled, PortfolioIR, auto_penalty, compile_ir

TARGET = 1e-3  # raw gap <= 0.1 % counts as a hit
GAP_CAP = 10.0  # gaps of runs without any feasible sample (inf) are capped for paired tests
TOP_PP = 10


@dataclass
class Solver:
    name: str
    run: Callable[[Compiled, int], H.SampleSet]
    applies: Callable[[Compiled], bool]
    gate_model: bool = False


def _classes(p: dict) -> Callable[[Compiled], bool]:
    allowed = set(p.get("classes", ["P1", "P2", "P3", "P4"]))
    max_q = p.get("max_qubits")
    max_v = p.get("max_vars")

    def ok(c: Compiled) -> bool:
        n = c.objective.n
        return (c.ir.problem in allowed and (max_q is None or n <= max_q) and (max_v is None or n <= max_v))

    return ok


def solver_registry(prereg: dict) -> list[Solver]:
    s = prereg["solvers"]
    return [
        Solver("sa", lambda c, seed: H.simulated_annealing(c, s["sa"]["reads"], s["sa"]["sweeps"], seed),
               _classes(s["sa"])),
        Solver("tabu", lambda c, seed: H.tabu(c, s["tabu"]["reads"], s["tabu"]["timeout_ms"], seed),
               _classes(s["tabu"])),
        Solver("sb", lambda c, seed: H.simulated_bifurcation(c, s["sb"]["agents"], s["sb"]["max_steps"], seed),
               _classes(s["sb"])),
        Solver("poly_sa_native", lambda c, seed: H.polynomial_annealing(c, s["poly_sa_native"]["reads"],
                                                                        s["poly_sa_native"]["sweeps"], seed),
               _classes(s["poly_sa_native"])),
        Solver("random", lambda c, seed: H.random_sampling(c, s["random"]["reads"], seed), _classes(s["random"])),
        Solver("qaoa", lambda c, seed: Q.qaoa(c, s["qaoa"]["p"], "x", s["qaoa"]["alpha_cvar"], s["qaoa"]["maxiter"],
                                              s["qaoa"]["shots"], seed), _classes(s["qaoa"]), True),
        Solver("xy_qaoa", lambda c, seed: Q.qaoa(c, s["xy_qaoa"]["p"], "xy", s["xy_qaoa"]["alpha_cvar"],
                                                 s["xy_qaoa"]["maxiter"], s["xy_qaoa"]["shots"], seed),
               _classes(s["xy_qaoa"]), True),
        Solver("cvar_vqa", lambda c, seed: Q.cvar_vqa(c, s["cvar_vqa"]["reps"], s["cvar_vqa"]["alpha_cvar"],
                                                      s["cvar_vqa"]["maxiter"], s["cvar_vqa"]["shots"], seed),
               _classes(s["cvar_vqa"]), True),
        Solver("bf_dcqo_open", lambda c, seed: Q.bf_dcqo(c, s["bf_dcqo_open"]["iterations"],
                                                         s["bf_dcqo_open"]["steps"], shots=s["bf_dcqo_open"]["shots"],
                                                         seed=seed), _classes(s["bf_dcqo_open"]), True),
    ]


def parse_seeds(spec: str) -> list[int]:
    a, b = spec.split(" ")[0].split("-")
    return list(range(int(a), int(b) + 1))


# ---------------------------------------------------------------------- scoring
def score_samples(c: Compiled, x: np.ndarray) -> dict[str, Any]:
    """Feasible rate and best true objective of a sample set (duplicates evaluated once)."""
    ir = c.ir
    uniq, counts = np.unique(np.asarray(x, dtype=np.uint8), axis=0, return_counts=True)
    feas = ir.feasible(uniq)
    rate = float(counts[feas].sum() / counts.sum())
    best = float(ir.objective(uniq[feas]).min()) if feas.any() else math.inf
    return {"feasible_rate": rate, "best": best, "uniq": uniq}


def top_by_energy(c: Compiled, uniq: np.ndarray, k: int = TOP_PP) -> np.ndarray:
    e = c.penalised.energy(uniq)
    return uniq[np.argsort(e, kind="stable")[:k]]


def tts99(seconds: float, p_hit: float) -> float:
    if p_hit <= 0:
        return math.inf
    if p_hit >= 1:
        return seconds
    return seconds * math.log(0.01) / math.log(1 - p_hit)


# ---------------------------------------------------------------------- per-instance worker
def best_known_baseline(c: Compiled, time_limit: float, memory_mb: float = 4000.0) -> dict[str, Any]:
    r = scip_exact(c, time_limit=time_limit, memory_mb=memory_mb)
    out = {"scip_value": r.value, "scip_bound": r.bound, "scip_status": r.status, "scip_seconds": r.seconds,
           "scip_gap": r.gap if math.isfinite(r.value) else math.nan, "brute_value": math.nan}
    if c.objective.n <= 20:
        b = brute_force(c)
        out["brute_value"] = b.value
    return out


def tune_penalty(ir: PortfolioIR, prereg: dict, ref: float, seeds: list[int]) -> dict[str, Any]:
    base = auto_penalty(compile_ir(ir, penalty=1.0).objective)
    s = prereg["solvers"]["sa"]
    rows = []
    for mult in (1.0, 0.3, 0.1):
        c = compile_ir(ir, penalty=base * mult)
        rates, gaps = [], []
        for seed in seeds:
            sc = score_samples(c, H.simulated_annealing(c, s["reads"], s["sweeps"], seed).x)
            rates.append(sc["feasible_rate"])
            gaps.append(_gap(sc["best"], ref))
        g = float(np.median(np.minimum(gaps, 1.0)))
        rows.append({"mult": mult, "penalty": base * mult, "feasible_rate": float(np.mean(rates)),
                     "median_gap": g, "score": float(np.mean(rates)) * (1 - g)})
    best = max(rows, key=lambda r: (r["score"], r["mult"]))
    return {"base": base, "chosen_mult": best["mult"], "penalty": best["penalty"], "grid": rows}


def _gap(value: float, ref: float) -> float:
    if not math.isfinite(value):
        return math.inf
    return max(value - ref, 0.0) / max(abs(ref), 1e-12)


def run_instance(ir: PortfolioIR, prereg: dict, seeds: list[int], scip_time: float,
                 solvers: list[str] | None = None, scip_memory_mb: float = 4000.0) -> dict[str, Any]:
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # pragma: no cover - torch is part of the quantum extra
        pass
    t0 = time.perf_counter()
    c0 = compile_ir(ir)
    base = best_known_baseline(c0, scip_time, scip_memory_mb)
    ref = base["scip_value"] if math.isfinite(base["scip_value"]) else math.nan
    if not math.isfinite(ref):  # no SCIP incumbent: provisional reference from a long SA run
        ref = score_samples(c0, H.simulated_annealing(c0, 200, 2000, 99).x)["best"]
    pen = tune_penalty(ir, prereg, ref, parse_seeds(prereg["seeds"]["tuning"]))
    c = compile_ir(ir, penalty=pen["penalty"])
    runs, skipped, circuits = [], [], []
    for solver in solver_registry(prereg):
        if solvers and solver.name not in solvers:
            continue
        if not solver.applies(c):
            skipped.append({"instance": ir.name, "solver": solver.name,
                            "reason": f"not applicable ({ir.problem}, {c.objective.n} variables)"})
            continue
        for seed in seeds:
            ss = solver.run(c, seed)
            sc = score_samples(c, ss.x)
            pp_x, pp_info = H.postprocess(c, top_by_energy(c, sc["uniq"]))
            pp = score_samples(c, pp_x)
            runs.append({"instance": ir.name, "problem": ir.problem, "n_assets": ir.n_assets, "n_vars": c.objective.n,
                         "solver": solver.name, "solver_variant": ss.solver, "seed": seed,
                         "solver_vars": int(ss.info.get("n_qubo_vars", c.objective.n)),
                         "samples": int(len(ss.x)), "seconds": ss.seconds, "pp_seconds": pp_info["seconds"],
                         "feasible_rate": sc["feasible_rate"], "raw_best": sc["best"], "pp_best": pp["best"]})
            if solver.gate_model and seed == seeds[0] and solver.name in ("qaoa", "xy_qaoa"):
                circuits.append(_circuit_stats(c, solver.name, ss, prereg))
    return {"instance": ir.name, "problem": ir.problem, "n_assets": ir.n_assets, "n_vars": c0.objective.n,
            "digest": ir.digest(), "source": ir.meta.get("source", ""), "degree": c0.objective.degree,
            "terms": len(c0.objective.terms), **base, "penalty": pen, "runs": runs, "skipped": skipped,
            "circuits": circuits, "seconds": time.perf_counter() - t0}


def _circuit_stats(c: Compiled, name: str, ss: H.SampleSet, prereg: dict) -> dict[str, Any]:
    p = prereg["solvers"][name]["p"]
    poly = c.objective if name == "xy_qaoa" else c.penalised
    t0 = time.perf_counter()
    qc = Q.qaoa_circuit(poly, ss.info["angles"], p, "xy" if name == "xy_qaoa" else "x", c.ir.k)
    s = Q.transpile_stats(qc)
    return {"instance": c.ir.name, "solver": name, "qubits": c.objective.n, "p": p, "depth": s["depth"],
            "two_qubit_gates": s["two_qubit_gates"], "pauli_terms": len(poly.terms),
            "transpile_seconds": time.perf_counter() - t0}


# ---------------------------------------------------------------------- aggregation
def finalise(results: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    inst_rows, run_frames = [], []
    for r in results:
        df = pd.DataFrame(r["runs"])
        solver_best = float(np.nanmin(df[["raw_best", "pp_best"]].to_numpy())) if len(df) else math.inf
        proven = r["scip_status"] == "optimal"
        best_known = r["scip_value"] if proven else min(r["scip_value"], solver_best)
        violation = proven and solver_best < r["scip_value"] - 1e-9 * max(1.0, abs(r["scip_value"]))
        inst_rows.append({k: r[k] for k in ("instance", "problem", "n_assets", "n_vars", "degree", "terms", "digest",
                                            "source", "scip_value", "scip_bound", "scip_status", "scip_seconds",
                                            "scip_gap", "brute_value", "seconds")}
                         | {"best_known": best_known, "best_known_from": "scip_optimal" if proven else
                            ("scip_incumbent" if r["scip_value"] <= solver_best else "solver"),
                            "solver_beats_proven_optimum": bool(violation),
                            "brute_matches_scip": (math.isnan(r["brute_value"]) or not proven
                                                   or abs(r["brute_value"] - r["scip_value"])
                                                   <= 1e-9 * max(1.0, abs(r["scip_value"]))),
                            "penalty": r["penalty"]["penalty"], "penalty_mult": r["penalty"]["chosen_mult"]})
        if len(df):
            df["raw_gap"] = [_gap(v, best_known) for v in df["raw_best"]]
            df["pp_gap"] = [_gap(v, best_known) for v in df["pp_best"]]
            df["hit"] = df["raw_gap"] <= TARGET
            df["pp_hit"] = df["pp_gap"] <= TARGET
            run_frames.append(df)
    runs = pd.concat(run_frames, ignore_index=True) if run_frames else pd.DataFrame()
    instances = pd.DataFrame(inst_rows)
    per = (runs.groupby(["problem", "instance", "solver"], sort=False)
           .agg(n_vars=("n_vars", "first"), solver_vars=("solver_vars", "first"), seeds=("seed", "size"),
                median_raw_gap=("raw_gap", "median"), median_pp_gap=("pp_gap", "median"),
                p_hit=("hit", "mean"), p_pp_hit=("pp_hit", "mean"), feasible_rate=("feasible_rate", "median"),
                median_seconds=("seconds", "median"), median_pp_seconds=("pp_seconds", "median"))
           .reset_index()) if len(runs) else pd.DataFrame()
    if len(per):
        per["tts99_s"] = [tts99(s, p) for s, p in zip(per["median_seconds"], per["p_hit"], strict=True)]
    skipped = pd.DataFrame([s for r in results for s in r["skipped"]])
    circuits = pd.DataFrame([s for r in results for s in r["circuits"]])
    penalties = pd.DataFrame([{"instance": r["instance"], **g} for r in results for g in r["penalty"]["grid"]])
    return {"instances": instances, "runs": runs, "per_instance": per, "skipped": skipped, "circuits": circuits,
            "penalty_tuning": penalties}


def _boot_median_ci(v: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    v = np.asarray(v, float)
    if len(v) < 2:
        return (float(v[0]), float(v[0])) if len(v) else (math.nan, math.nan)
    b = np.median(rng.choice(v, (n_boot, len(v))), axis=1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def holm(p: list[float]) -> list[float]:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def _wilcoxon(a: np.ndarray, b: np.ndarray, alternative: str) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    return float(st.wilcoxon(a, b, alternative=alternative, zero_method="zsplit").pvalue)


def statistics(tables: dict[str, pd.DataFrame], n_boot: int = 2000, alpha: float = 0.05,
               seed: int = 0) -> dict[str, Any]:
    per = tables["per_instance"].copy()
    runs = tables["runs"]
    rng = np.random.default_rng(seed)
    if per.empty:
        return {"by_class": [], "tests": [], "hypotheses": {}}
    per["g"] = per["median_raw_gap"].clip(upper=GAP_CAP)
    per["gpp"] = per["median_pp_gap"].clip(upper=GAP_CAP)
    by_class = []
    for (prob, solver), g in per.groupby(["problem", "solver"], sort=True):
        lo, hi = _boot_median_ci(g["g"].to_numpy(), n_boot, rng)
        by_class.append({"problem": prob, "solver": solver, "instances": len(g), "median_raw_gap": float(g["g"].median()),
                         "ci_low": lo, "ci_high": hi, "median_pp_gap": float(g["gpp"].median()),
                         "mean_p_hit": float(g["p_hit"].mean()), "mean_feasible_rate": float(g["feasible_rate"].mean()),
                         "median_seconds": float(g["median_seconds"].median()),
                         "median_tts99_s": float(g["tts99_s"].median())})
    # solver-vs-SA paired tests (one-sided: solver has lower gap), Holm over all of them
    tests = []
    for prob, g in per.groupby("problem"):
        wide = g.pivot(index="instance", columns="solver", values="g")
        if "sa" not in wide:
            continue
        for solver in wide.columns:
            if solver == "sa":
                continue
            pair = wide[["sa", solver]].dropna()
            tests.append({"problem": prob, "solver": solver, "vs": "sa", "pairs": len(pair),
                          "median_diff": float((pair[solver] - pair["sa"]).median()) if len(pair) else math.nan,
                          "p": _wilcoxon(pair[solver].to_numpy(), pair["sa"].to_numpy(), "less")})
    if tests:
        for t, a in zip(tests, holm([t["p"] for t in tests]), strict=True):
            t["p_holm"] = a
            t["significant"] = a < alpha
    hyp = {"H1": _h1(tests, alpha), "H2": _h2(per, alpha), "H3": _h3(per, runs, alpha), "H4": _h4(runs, alpha)}
    return {"by_class": by_class, "tests": tests, "hypotheses": hyp}


def _h1(tests: list[dict], alpha: float) -> dict[str, Any]:
    rel = [t for t in tests if t["problem"] in ("P1", "P2")]
    beats = [t for t in rel if t.get("significant")]
    testable = [t for t in rel if t["pairs"] >= 6]
    return {"supported": not beats, "n_tests": len(rel), "n_with_power": len(testable),
            "solvers_beating_sa": [f"{t['solver']} on {t['problem']}" for t in beats],
            "note": "Wilcoxon needs >= 6 paired instances to reach p < 0.05; quantum simulators run only on the "
                    "smallest sizes, so their comparisons are descriptive."}


def _h2(per: pd.DataFrame, alpha: float) -> dict[str, Any]:
    out = {}
    for prob in ("P3", "P4"):
        g = per[per["problem"] == prob]
        wide = g.pivot(index="instance", columns="solver", values="g")
        if not {"poly_sa_native", "sa"} <= set(wide.columns):
            continue
        pair = wide[["poly_sa_native", "sa"]].dropna()
        vars_ = g.pivot(index="instance", columns="solver", values="solver_vars").loc[pair.index]
        p_worse = _wilcoxon(pair["poly_sa_native"].to_numpy(), pair["sa"].to_numpy(), "greater")
        out[prob] = {"pairs": len(pair), "median_native": float(pair["poly_sa_native"].median()),
                     "median_quadratized": float(pair["sa"].median()), "p_native_worse": p_worse,
                     "median_vars_native": float(vars_["poly_sa_native"].median()),
                     "median_vars_quadratized": float(vars_["sa"].median())}
    sup = bool(out) and all(v["p_native_worse"] >= alpha for v in out.values())
    return {"supported": sup, "by_class": out}


def _h3(per: pd.DataFrame, runs: pd.DataFrame, alpha: float) -> dict[str, Any]:
    closure = {}
    for solver, g in per.groupby("solver"):
        raw = g["g"].to_numpy()
        pp = g["gpp"].to_numpy()
        m = raw > TARGET
        closure[solver] = float(np.median(1 - pp[m] / raw[m])) if m.any() else 1.0
    # quantum raw hits vs the random-sampling control (pooled seeds, one-sided Fisher), per class
    gm = {"qaoa", "xy_qaoa", "cvar_vqa", "bf_dcqo_open"}
    vs_random = []
    for (prob, inst), g in runs.groupby(["problem", "instance"]):
        r = g[g["solver"] == "random"]
        for solver in sorted(gm & set(g["solver"])):
            s = g[g["solver"] == solver]
            table = [[int(s["hit"].sum()), int((~s["hit"]).sum())], [int(r["hit"].sum()), int((~r["hit"]).sum())]]
            p = float(st.fisher_exact(table, alternative="greater").pvalue) if len(r) else math.nan
            vs_random.append({"problem": prob, "instance": inst, "solver": solver, "p_hit": float(s["hit"].mean()),
                              "p_hit_random": float(r["hit"].mean()) if len(r) else math.nan, "p": p})
    sup = bool(closure) and all(v >= 0.9 for v in closure.values())
    return {"supported": sup, "median_gap_closed_by_postprocessing": closure, "quantum_vs_random": vs_random,
            "quantum_better_than_random": sorted({f"{v['solver']} ({v['problem']})" for v in vs_random
                                                  if v["p"] < alpha})}


def _h4(runs: pd.DataFrame, alpha: float) -> dict[str, Any]:
    g = runs[(runs["problem"] == "P1") & runs["solver"].isin(["qaoa", "xy_qaoa"])]
    if g.empty or g["solver"].nunique() < 2:
        return {"supported": None, "note": "not run"}
    w = g.pivot_table(index=["instance", "seed"], columns="solver", values="feasible_rate")
    p = _wilcoxon(w["xy_qaoa"].to_numpy(), w["qaoa"].to_numpy(), "greater")
    return {"supported": p < alpha, "pairs": len(w), "mean_feasible_xy": float(w["xy_qaoa"].mean()),
            "mean_feasible_penalty": float(w["qaoa"].mean()), "p": p}


# ---------------------------------------------------------------------- hardware (credential-gated)
def hardware_stage(instances: list[PortfolioIR], tables: dict[str, pd.DataFrame], prereg: dict,
                   results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from pfo.quantum import hardware as HW

    hw = prereg["hardware"]
    rows: list[dict[str, Any]] = []
    by_name = {r["instance"]: r for r in results}
    inst_tab = tables["instances"].set_index("instance")
    if not HW.ibm_available():
        rows.append({"provider": "ibm", "status": "not run: no credentials (QISKIT_IBM_TOKEN)"})
    else:
        rows += _ibm(HW, instances, tables, hw, by_name, inst_tab)
    if not HW.dwave_available():
        rows.append({"provider": "dwave", "status": "not run: no credentials (DWAVE_API_TOKEN)"})
    else:
        rows += _dwave(HW, instances, hw, by_name, inst_tab)
    return rows


def _ibm(HW: Any, instances: list[PortfolioIR], tables: dict[str, pd.DataFrame], hw: dict, by_name: dict,
         inst_tab: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    per = tables["per_instance"]
    runner = HW.IBMRunner(hw["ibm"]["max_qpu_seconds_per_run"], hw["ibm"]["max_qpu_seconds_total"])
    for ir in instances:
        if ir.problem != "P1":
            continue
        g = per[(per["instance"] == ir.name)]
        if "xy_qaoa" not in set(g["solver"]):
            continue
        p_q = float(g.loc[g["solver"] == "xy_qaoa", "p_hit"].iloc[0])
        p_r = float(g.loc[g["solver"] == "random", "p_hit"].iloc[0])
        seeds = int(g.loc[g["solver"] == "xy_qaoa", "seeds"].iloc[0])
        gate_p = st.binomtest(int(round(p_q * seeds)), seeds, max(p_r, 1e-6), alternative="greater").pvalue
        if gate_p >= 0.05:
            rows.append({"provider": "ibm", "instance": ir.name, "status": f"gated out: simulator p_hit {p_q:.2f} "
                         f"not above random {p_r:.2f} (p={gate_p:.2f})"})
            continue
        c = compile_ir(ir, penalty=by_name[ir.name]["penalty"]["penalty"])
        sim = Q.qaoa(c, 2, "xy", seed=0)
        qc = Q.qaoa_circuit(c.objective, sim.info["angles"], 2, "xy", ir.k)
        try:
            x, info = runner.run(qc, hw["ibm"]["shots"], ir.name)
        except HW.BudgetExceeded as e:
            rows.append({"provider": "ibm", "instance": ir.name, "status": f"stopped: {e}"})
            break
        sc = score_samples(c, x)
        bk = float(inst_tab.loc[ir.name, "best_known"])
        rows.append({"provider": "ibm", "instance": ir.name, "status": "run", "feasible_rate": sc["feasible_rate"],
                     "raw_gap": _gap(sc["best"], bk), **info})
    return rows


def _dwave(HW: Any, instances: list[PortfolioIR], hw: dict, by_name: dict,
           inst_tab: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    runner = HW.DWaveRunner(hw["dwave"]["max_runs"])
    for ir in sorted(instances, key=lambda i: i.n_vars):
        c = compile_ir(ir, penalty=by_name[ir.name]["penalty"]["penalty"])
        bk = float(inst_tab.loc[ir.name, "best_known"])
        for mode in ("qpu", "hybrid_cqm"):
            try:
                ss = runner.qpu(c, hw["dwave"]["qpu_reads"]) if mode == "qpu" else runner.hybrid_cqm(
                    c, hw["dwave"]["hybrid_cqm_time_limit_s"])
            except HW.BudgetExceeded as e:
                rows.append({"provider": "dwave", "status": f"stopped: {e}"})
                return rows
            except Exception as e:  # embedding failures are results too
                rows.append({"provider": "dwave", "instance": ir.name, "mode": mode, "status": f"failed: {e}"})
                continue
            sc = score_samples(c, ss.x)
            rows.append({"provider": "dwave", "instance": ir.name, "mode": mode, "status": "run",
                         "feasible_rate": sc["feasible_rate"], "raw_gap": _gap(sc["best"], bk),
                         "wall_s": ss.seconds, **ss.info})
    return rows


def default_jobs() -> int:
    return max(1, min(os.cpu_count() or 1, 8))


def scip_memory_per_job(jobs: int) -> float:
    """Half of the machine's RAM shared by the workers, capped at 4 GB per SCIP solve."""
    try:
        import psutil

        total = psutil.virtual_memory().total / 2**20
    except Exception:  # pragma: no cover
        total = 8000.0
    return float(max(500.0, min(4000.0, 0.5 * total / max(jobs, 1))))
