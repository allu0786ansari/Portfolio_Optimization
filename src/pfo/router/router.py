"""The Solver Router (proposal section 10): select, run, certify, polish, fall back.

Policies: ``race`` (every capable adapter), ``learned`` (top-1 by predicted
utility; 5 % Thompson shadow logged), ``pinned`` (the caller's solver),
``single_best`` (fixed solver chosen on training data), ``cheapest`` (SA), ``fast``
(safety net only). Continuous problems use one convex backend unless racing.
Every request also runs a classical safety net; the answer is the best
*certified* candidate. Circuit breakers stop calling adapters that keep failing;
budget guards reject paid jobs that would exceed the allowance.
"""

from __future__ import annotations

import time
import zlib
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from pfo.quantum import heuristics as H
from pfo.router.adapters import Context, RawSolve, SolverAdapter, can_solve, default_adapters
from pfo.router.certificate import certify_bits, certify_weights
from pfo.router.features import instance_features
from pfo.router.problem import PortfolioProblem
from pfo.router.selector import Selector

TOP_POLISH = 10


def seed_for(name: str) -> int:
    return zlib.crc32(name.encode()) % 2**31


@dataclass
class Candidate:
    solver: str
    status: str  # ok | infeasible | failed | timeout | skipped
    feasible: bool = False
    objective: float = float("inf")  # certified, after polish when enabled
    raw_objective: float = float("inf")  # certified, best raw sample
    feasible_rate: float = 0.0
    best_bound: float | None = None
    solve_ms: float = 0.0
    polish_ms: float = 0.0
    certify_ms: float = 0.0
    cost_usd: float = 0.0
    backend: str = ""
    seed: int = 0
    n_samples: int = 0
    reason: str = ""
    weights: list[float] | None = None


@dataclass
class RouterResult:
    problem: str
    policy: str
    chosen_solver: str | None
    feasible: bool
    objective: float
    weights: list[float]
    gap_to_bound: float | None
    fallback_used: bool
    candidates: list[Candidate]
    decision: list[dict[str, Any]] = field(default_factory=list)
    shadow: dict[str, Any] | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for c in d["candidates"]:
            c.pop("weights", None)
        return d


class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown_s: float = 300.0) -> None:
        self.threshold, self.cooldown = threshold, cooldown_s
        self.fails: dict[str, int] = {}
        self.opened: dict[str, float] = {}

    def allow(self, name: str) -> bool:
        t = self.opened.get(name)
        if t is None:
            return True
        if time.monotonic() - t > self.cooldown:  # half-open: one trial
            self.opened.pop(name)
            self.fails[name] = self.threshold - 1
            return True
        return False

    def record(self, name: str, ok: bool) -> None:
        if ok:
            self.fails[name] = 0
            return
        self.fails[name] = self.fails.get(name, 0) + 1
        if self.fails[name] >= self.threshold:
            self.opened[name] = time.monotonic()


class BudgetGuard:
    """Monthly allowance per paid provider (USD); local solvers cost nothing."""

    def __init__(self, monthly_usd: dict[str, float] | None = None) -> None:
        self.limit = dict(monthly_usd or {})
        self.spent: dict[str, float] = {}

    def allow(self, provider: str, est_usd: float) -> bool:
        if est_usd <= 0:
            return True
        return self.spent.get(provider, 0.0) + est_usd <= self.limit.get(provider, 0.0)

    def charge(self, provider: str, usd: float) -> None:
        self.spent[provider] = self.spent.get(provider, 0.0) + usd


class Router:
    def __init__(self, adapters: list[Any] | None = None, selector: Selector | None = None,
                 single_best: str = "sa", max_workers: int = 4, shadow_rate: float = 0.05,
                 budget: BudgetGuard | None = None, seed: int = 0) -> None:
        self.adapters: dict[str, SolverAdapter] = {a.name: a for a in (adapters or default_adapters())}
        self.selector = selector
        self.single_best = single_best
        self.max_workers = max_workers
        self.shadow_rate = shadow_rate
        self.breaker = CircuitBreaker()
        self.budget = budget or BudgetGuard()
        self.rng = np.random.default_rng(seed)
        self.shadow_log: list[dict[str, Any]] = []
        self.injected_failures: set[str] = set()  # alert drills only (pfo.monitoring.drills)

    # ------------------------------------------------------------------ selection
    def capable(self, ctx: Context) -> list[str]:
        return [n for n, a in self.adapters.items() if can_solve(a, ctx) and self.breaker.allow(n)
                and self.budget.allow(n, a.estimate(ctx).cost_usd)]

    def choose(self, ctx: Context, policy: str, solver: str | None = None,
               feats: dict[str, float] | None = None) -> tuple[list[str], list[dict[str, Any]], dict | None]:
        cap = self.capable(ctx)
        budget_s = ctx.problem.sla.time_budget_ms / 1e3
        if policy == "pinned":
            if solver not in cap:
                raise ValueError(f"solver {solver!r} cannot solve this problem (capable: {cap})")
            return [solver], [], None
        if policy == "fast":  # the safety net alone (Phase 5: as good as any solver at these sizes)
            return [], [], None
        if not ctx.problem.discrete:  # continuous: one convex backend, or all of them when racing
            if policy == "race":
                return cap, [], None
            pref: list[str] = [n for n in ("clarabel_qp", "cvx_clarabel", "cvx_osqp", "cvx_scs") if n in cap]
            return (pref or cap)[:1], [], None
        if policy == "race":
            fit = [n for n in cap if self.adapters[n].estimate(ctx).seconds <= budget_s]
            return fit or cap[:1], [], None
        if policy == "cheapest":
            return ([n for n in ("sa",) if n in cap] or cap[:1]), [], None
        if policy == "single_best":
            return ([self.single_best] if self.single_best in cap else cap[:1]), [], None
        if policy in ("learned", "learned_top2"):
            if self.selector is None:
                raise ValueError("learned policy needs a trained selector")
            feats = feats or instance_features(ctx.compiled)  # type: ignore[arg-type]
            cost = {n: self.adapters[n].estimate(ctx).cost_usd for n in cap}
            ranked = self.selector.rank(feats, cap, budget_s, cost)
            k = 2 if policy == "learned_top2" else 1
            chosen = list(ranked["solver"].head(k)) if len(ranked) else cap[:1]
            shadow = None
            if self.rng.random() < self.shadow_rate:
                pick = self.selector.thompson(feats, cap, self.rng)
                shadow = {"thompson_choice": pick, "agrees": pick in chosen}
            return chosen, ranked.to_dict("records"), shadow
        raise ValueError(f"unknown policy {policy!r}")

    # ------------------------------------------------------------------ execution
    def run_candidate(self, ctx: Context, name: str, seed: int, time_limit_s: float, polish: bool) -> Candidate:
        a = self.adapters[name]
        cand = Candidate(name, "failed", seed=seed)
        try:
            if name in self.injected_failures:
                raise RuntimeError("injected failure (alert drill)")
            raw: RawSolve = a.solve(ctx, seed, time_limit_s)
        except Exception as e:  # a failing adapter is an outcome, never a crash
            self.breaker.record(name, False)
            cand.reason = f"{type(e).__name__}: {e}"[:300]
            return cand
        self.breaker.record(name, True)
        if raw.cost_usd:
            self.budget.charge(name, raw.cost_usd)
        cand.solve_ms, cand.cost_usd, cand.backend, cand.best_bound = (
            raw.seconds * 1e3, raw.cost_usd, raw.backend, raw.best_bound)
        cand.n_samples = int(len(raw.x))
        t0 = time.perf_counter()
        if not ctx.problem.discrete:
            if len(raw.x) == 0:
                cand.reason = str(raw.info.get("status", "no solution"))
                return cand
            cert = certify_weights(ctx.problem, raw.x[0])
            cand.certify_ms = (time.perf_counter() - t0) * 1e3
            cand.feasible, cand.objective, cand.raw_objective = cert.feasible, cert.objective, cert.objective
            cand.feasible_rate = float(cert.feasible)
            cand.weights = cert.weights.tolist()
            cand.status = "ok" if cert.feasible else "infeasible"
            cand.reason = cert.reason
            return cand
        c = ctx.compiled
        assert c is not None
        if len(raw.x) == 0:
            cand.reason = str(raw.info.get("status", "no samples"))
            return cand
        uniq, counts = np.unique(raw.x, axis=0, return_counts=True)
        certs = certify_bits(c.ir, uniq)
        feas = np.array([ct.feasible for ct in certs])
        cand.feasible_rate = float(counts[feas].sum() / counts.sum())
        best_i = int(np.argmin([ct.objective for ct in certs]))
        best = certs[best_i]
        cand.raw_objective = best.objective
        cand.certify_ms = (time.perf_counter() - t0) * 1e3
        if polish:
            t1 = time.perf_counter()
            top = uniq[np.argsort(c.penalised.energy(uniq), kind="stable")[:TOP_POLISH]]
            px, _ = H.postprocess(c, top)
            pcerts = certify_bits(c.ir, px)
            pb = min(pcerts, key=lambda ct: ct.objective)
            cand.polish_ms = (time.perf_counter() - t1) * 1e3
            if pb.objective < best.objective:
                best = pb
        cand.feasible, cand.objective = best.feasible, best.objective
        cand.weights = best.weights.tolist() if best.feasible else None
        cand.status = "ok" if best.feasible else "infeasible"
        return cand

    def safety_net(self, ctx: Context) -> Candidate:
        t0 = time.perf_counter()
        p = ctx.problem
        if not p.discrete:
            n = p.n_assets
            from pfo.router.adapters import _project

            cert = certify_weights(p, _project(np.full(n, 1.0 / n), p.lower, p.upper))
            cand = Candidate("safety_net", "ok" if cert.feasible else "infeasible", cert.feasible, cert.objective,
                             cert.objective, float(cert.feasible), backend="equal-weight projection",
                             weights=cert.weights.tolist())
        else:
            c = ctx.compiled
            assert c is not None
            x, _ = H.postprocess(c, np.zeros((1, c.objective.n), np.uint8))
            cert = certify_bits(c.ir, x)[0]
            cand = Candidate("safety_net", "ok" if cert.feasible else "infeasible", cert.feasible, cert.objective,
                             cert.objective, float(cert.feasible), backend="greedy repair + lot moves",
                             weights=cert.weights.tolist() if cert.feasible else None)
        cand.solve_ms = (time.perf_counter() - t0) * 1e3
        return cand

    def solve(self, problem: PortfolioProblem, policy: str | None = None, solver: str | None = None,
              seed: int | None = None) -> RouterResult:
        t0 = time.perf_counter()
        policy = policy or ("pinned" if solver else problem.sla.mode)
        ctx = Context.build(problem)
        feats = (instance_features(ctx.compiled) if ctx.compiled is not None and policy in ("learned", "learned_top2")
                 else None)
        chosen, decision, shadow = self.choose(ctx, policy, solver, feats)
        if shadow is not None:
            self.shadow_log.append({"problem": problem.name, "chosen": chosen, **shadow})
        t_choose = time.perf_counter()
        seed = seed_for(problem.name) if seed is None else seed
        budget_s = problem.sla.time_budget_ms / 1e3
        polish = problem.sla.polish
        cands: list[Candidate] = []
        pool = ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(chosen) + 1)))
        try:
            futs = {pool.submit(self.run_candidate, ctx, n, seed, budget_s, polish): n for n in chosen}
            net = pool.submit(self.safety_net, ctx)
            done, pending = wait(list(futs) + [net], timeout=budget_s)
            for f, n in futs.items():
                cands.append(f.result() if f in done else Candidate(n, "timeout", reason=f"> {budget_s:.1f} s"))
            cands.append(net.result())  # the safety net is fast and always awaited
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        ok = [c for c in cands if c.feasible]
        win = min(ok, key=lambda c: c.objective) if ok else None
        bounds = [c.best_bound for c in cands if c.best_bound is not None]
        gap_b = None
        if win is not None and bounds:
            gap_b = max(win.objective - max(bounds), 0.0) / max(abs(win.objective), 1e-12)
        return RouterResult(
            problem=problem.name, policy=policy, chosen_solver=win.solver if win else None,
            feasible=win is not None, objective=win.objective if win else float("inf"),
            weights=list(win.weights or []) if win else [], gap_to_bound=gap_b,
            # the safety net answering counts as a fallback unless it was asked for (mode "fast"); with every
            # adapter's breaker open the router has no candidate left, which is a fallback too
            fallback_used=bool(win is not None and win.solver == "safety_net" and policy != "fast"), candidates=cands,
            decision=decision, shadow=shadow,
            timings_ms={"compile": ctx.compile_ms, "select": (t_choose - t0) * 1e3 - ctx.compile_ms,
                        "total": (time.perf_counter() - t0) * 1e3},
            provenance={"seed": seed, "policy": policy, "selector": self.selector.version if self.selector else None,
                        "problem_schema": problem.schema_version, "source": problem.provenance.source})
