"""Router evaluation (RQ4): instance sampling, the solver x instance matrix, offline policy evaluation.

The matrix runs every capable candidate once per instance through the router's
own code path (adapter -> certificate -> polish), single-threaded so that times
are comparable. Policies are then evaluated offline on the held-out split: for
each instance the policy's chosen set plus the safety net gives the answer, its
CPU cost and latency. The learned selector is trained on the training split only.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as st

from pfo.quantum.instances import ReturnWindow, build_instance, synthetic_window, windows_from
from pfo.quantum.ir import PortfolioIR
from pfo.router.adapters import Context, can_solve, default_adapters
from pfo.router.features import FEATURES, instance_features
from pfo.router.problem import PortfolioProblem
from pfo.router.router import Router, seed_for
from pfo.router.selector import Selector

PREREG = Path(__file__).resolve().parents[3] / "config" / "router_prereg.json"
POLICIES = ("learned", "learned_top2", "race_all", "single_best", "cheapest", "safety_net_only", "oracle")


def load_prereg(path: Path = PREREG) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prereg_sha256(path: Path = PREREG) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---------------------------------------------------------------------- instances
def _month_ends(d: Any, lo: str, hi: str) -> list[str]:
    idx = pd.DatetimeIndex(d.dates)
    s = pd.Series(idx, index=idx)
    me = s.groupby([idx.year, idx.month]).max()
    me = me[(me >= pd.Timestamp(lo)) & (me <= pd.Timestamp(hi))]
    return [str(x.date()) for x in me]


def sample_instances(prereg: dict, split: str, curated: Any | None = None, per_class: int | None = None,
                     classes: tuple[str, ...] | None = None) -> list[PortfolioIR]:
    cfg = prereg["instances"]
    rng = np.random.default_rng(int(cfg["seed"]) + (0 if split == "train" else 1_000_003))
    lo, hi = cfg["split"][f"{split}_dates"]
    dates = _month_ends(curated, lo, hi) if curated is not None else []
    out: list[PortfolioIR] = []
    cache: dict[str, ReturnWindow] = {}
    for cls in classes or tuple(cfg["classes"]):
        r = cfg["ranges"][cls]
        for i in range(per_class or cfg["per_class"][split]):
            n = int(rng.integers(r["n_assets"][0], r["n_assets"][1] + 1))
            use_real = bool(dates) and rng.random() < 0.75
            date = dates[int(rng.integers(len(dates)))] if dates else ""
            syn_seed = int(rng.integers(0, 10**6)) + (0 if split == "train" else 10**7)
            pars: dict[str, Any] = {"theta": [1.0, 1.0], "gamma": 5.0, "lots_per_asset": r.get("lots_per_asset", 1)}
            if cls == "P1":
                pars["k_fraction"] = float(rng.uniform(*r["k_fraction"]))
            else:
                pars["bits"] = int(rng.integers(r["bits"][0], r["bits"][1] + 1))
            if cls == "P2":
                pars["kappa"] = float(rng.uniform(*r["kappa"]))
            if cls == "P3":
                pars["gamma"] = float(rng.uniform(*r["gamma"]))
            if cls == "P4":
                pars["eta"] = float(rng.uniform(*r["eta"]))
            win = None
            if use_real:
                if date not in cache:
                    w = windows_from(curated, [date])
                    if w:
                        cache[date] = w[0]
                win = cache.get(date)
                if win is not None and win.x.shape[1] < n:
                    win = None
            if win is None:
                win = synthetic_window(n, syn_seed)
            ir = build_instance(cls, n, win, i, {cls: pars})
            ir.name = f"{split}_{cls}_{i:03d}_N{n}_{win.source}"
            ir.meta.update({"split": split, "params": pars})
            out.append(ir)
    return out


# ---------------------------------------------------------------------- matrix
def run_matrix_instance(ir: PortfolioIR, scip_time_s: float, candidates: list[str]) -> dict[str, Any]:
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # pragma: no cover
        pass
    adapters = [a for a in default_adapters(scip_time_s, include_hardware=False) if a.name in candidates]
    router = Router(adapters, max_workers=1)
    problem = PortfolioProblem.from_ir(ir)
    ctx = Context.build(problem)
    assert ctx.compiled is not None
    feats = instance_features(ctx.compiled)
    seed = seed_for(ir.name)
    rows = []
    for a in adapters:
        if not can_solve(a, ctx):
            continue
        c = router.run_candidate(ctx, a.name, seed, 1e9, polish=True)
        rows.append({"solver": a.name, "status": c.status, "objective": c.objective, "raw_objective": c.raw_objective,
                     "feasible_rate": c.feasible_rate, "solve_s": c.solve_ms / 1e3, "polish_s": c.polish_ms / 1e3,
                     "certify_s": c.certify_ms / 1e3, "best_bound": c.best_bound, "reason": c.reason})
    net = router.safety_net(ctx)
    rows.append({"solver": "safety_net", "status": net.status, "objective": net.objective,
                 "raw_objective": net.objective, "feasible_rate": net.feasible_rate, "solve_s": net.solve_ms / 1e3,
                 "polish_s": 0.0, "certify_s": 0.0, "best_bound": None, "reason": ""})
    return {"instance": ir.name, "split": ir.meta["split"], "params": ir.meta.get("params", {}), "problem": ir.problem, "n_assets": ir.n_assets,
            "n_vars": ctx.compiled.objective.n, "source": ir.meta.get("source", ""), "compile_s": ctx.compile_ms / 1e3,
            "features": feats, "rows": rows}


def matrix_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Long table: one row per (instance, solver) with features, gaps (polished and raw) and seconds."""
    frames = []
    for r in results:
        df = pd.DataFrame(r["rows"])
        best = float(np.min(df["objective"].replace([np.inf], np.nan).dropna())) if df["objective"].lt(np.inf).any() \
            else math.inf
        df["best"] = best
        df["gap"] = [_gap(v, best) for v in df["objective"]]
        df["raw_gap"] = [_gap(v, best) for v in df["raw_objective"]]
        df["seconds"] = df["solve_s"] + df["polish_s"] + df["certify_s"]
        df["raw_seconds"] = df["solve_s"] + df["certify_s"]
        for k in ("instance", "split", "problem", "n_assets", "n_vars", "source"):
            df[k] = r[k]
        for k, v in r["features"].items():
            df[k] = v
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _gap(v: float, best: float) -> float:
    if not (math.isfinite(v) and math.isfinite(best)):
        return math.inf
    return max(v - best, 0.0) / max(abs(best), 1e-12)


# ---------------------------------------------------------------------- policies (offline)
def single_best_solver(train: pd.DataFrame, alpha: float, gap_col: str, time_col: str) -> str:
    cands = train[train["solver"] != "safety_net"]
    counts = cands.groupby("solver")["instance"].nunique()
    full = counts[counts == counts.max()].index  # only solvers that can solve every instance
    g = cands[cands["solver"].isin(full)].copy()
    g["u"] = -g[gap_col].clip(upper=1e3) - alpha * g[time_col]
    return str(g.groupby("solver")["u"].mean().idxmax())


def evaluate_policies(test: pd.DataFrame, selector: Selector, sbs: str, alpha: float, sla_s: float,
                      mode: str = "deployed", seed: int = 0, shadow_rate: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """Per (instance, policy): regret, feasibility, CPU cost and latency. ``mode``: deployed (polish + safety net)
    or raw (raw certified samples, no polish, no safety net)."""
    deployed = mode == "deployed"
    obj_col, time_col = ("objective", "seconds") if deployed else ("raw_objective", "raw_seconds")
    rng = np.random.default_rng(seed)
    rows, shadow = [], {"logged": 0, "agree": 0}
    for inst, g in test.groupby("instance", sort=False):
        g = g.set_index("solver")
        net = g.loc["safety_net"] if "safety_net" in g.index else None
        cands = [s for s in g.index if s != "safety_net"]
        best = float(g["best"].iloc[0])
        feats = {k: float(g[k].iloc[0]) for k in FEATURES}
        ranked = selector.rank(feats, cands, sla_s)
        order = list(ranked["solver"]) if len(ranked) else cands
        if rng.random() < shadow_rate:
            pick = selector.thompson(feats, cands, rng)
            shadow["logged"] += 1
            shadow["agree"] += int(pick == order[0])
        best_oracle = g.loc[cands, obj_col].astype(float).idxmin() if cands else None
        choice = {
            "learned": order[:1], "learned_top2": order[:2], "race_all": cands,
            "single_best": [sbs] if sbs in cands else order[:1], "cheapest": ["sa"] if "sa" in cands else order[:1],
            "safety_net_only": [], "oracle": [best_oracle] if best_oracle else [],
        }
        for pol, chosen in choice.items():
            if not deployed and pol == "safety_net_only":
                continue
            objs = [float(g.loc[s, obj_col]) for s in chosen]
            secs = [float(g.loc[s, time_col]) for s in chosen]
            if deployed and net is not None:
                objs.append(float(net["objective"]))
                secs.append(float(net["seconds"]))
            val = min(objs) if objs else math.inf
            rows.append({"instance": inst, "problem": g["problem"].iloc[0], "policy": pol,
                         "chosen": "+".join(chosen) or "safety_net",
                         "objective": val, "feasible": math.isfinite(val), "regret": _gap(val, best),
                         "cpu_s": float(sum(secs)), "latency_s": float(max(secs) if secs else 0.0)})
    return pd.DataFrame(rows), shadow


def summarise(ev: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for pol, g in ev.groupby("policy", sort=False):
        r = g["regret"].replace(np.inf, 10.0).to_numpy()
        within = (r <= 0.01).astype(float)
        bm = np.median(rng.choice(r, (n_boot, len(r))), axis=1)
        bw = rng.choice(within, (n_boot, len(r))).mean(axis=1)
        out.append({"policy": pol, "instances": len(g), "median_regret": float(np.median(r)),
                    "median_ci": (float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))),
                    "mean_regret": float(np.mean(r)), "p90_regret": float(np.quantile(r, 0.9)),
                    "within_1pct": float(within.mean()),
                    "within_ci": (float(np.quantile(bw, 0.025)), float(np.quantile(bw, 0.975))),
                    "infeasible": int((~g["feasible"]).sum()), "mean_cpu_s": float(g["cpu_s"].mean()),
                    "median_latency_s": float(g["latency_s"].median()), "p95_latency_s": float(g["latency_s"].quantile(0.95)),
                    "choices": g["chosen"].str.split("+").explode().value_counts().head(6).to_dict()})
    return pd.DataFrame(out)


def paired_test(ev: pd.DataFrame, a: str = "learned", b: str = "single_best") -> dict[str, Any]:
    w = ev.pivot(index="instance", columns="policy", values="regret").replace(np.inf, 10.0)
    if a not in w or b not in w:
        return {"p": math.nan}
    d = w[a] - w[b]
    if np.allclose(d, 0):
        return {"pairs": len(d), "median_diff": 0.0, "p": 1.0, "note": "identical regrets"}
    p = float(st.wilcoxon(w[a], w[b], alternative="less", zero_method="zsplit").pvalue)
    return {"pairs": len(d), "median_diff": float(d.median()), "p": p}


def online_check(irs: list[PortfolioIR], selector: Selector, sla_s: float, candidates: list[str],
                 scip_time_s: float) -> pd.DataFrame:
    """Run the real Router (learned policy, parallel threads, certificate, polish, safety net) end to end."""
    adapters = [a for a in default_adapters(scip_time_s, include_hardware=False) if a.name in candidates]
    router = Router(adapters, selector=selector, max_workers=2, shadow_rate=0.0)
    rows = []
    for ir in irs:
        p = PortfolioProblem.from_ir(ir)
        p.sla.time_budget_ms = int(sla_s * 1e3)
        t0 = time.perf_counter()
        res = router.solve(p, policy="learned")
        rows.append({"instance": ir.name, "chosen": res.chosen_solver, "decision": res.decision[0]["solver"]
                     if res.decision else None, "feasible": res.feasible, "objective": res.objective,
                     "fallback": res.fallback_used, "latency_s": time.perf_counter() - t0,
                     "compile_ms": res.timings_ms["compile"]})
    return pd.DataFrame(rows)
