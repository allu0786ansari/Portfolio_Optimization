"""Solver adapters (proposal section 10.2).

Each adapter declares its capabilities, gives a cheap prior estimate and solves.
Discrete adapters return raw samples (bitstrings); the router certifies and
polishes them uniformly, so no adapter's own objective value is ever trusted.
Continuous adapters (class MV) return a weight vector.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from pfo.quantum import heuristics as H
from pfo.quantum import qsim as Q
from pfo.quantum.exact import scip_exact
from pfo.quantum.instances import load_prereg
from pfo.quantum.ir import Compiled
from pfo.router.problem import PortfolioProblem


@dataclass(frozen=True)
class Capabilities:
    kind: str  # exact | heuristic | quantum_inspired | gate_model_sim | hardware | convex
    classes: tuple[str, ...]
    max_vars: int | None = None
    max_degree: int = 4
    sync: bool = True
    credential_env: str | None = None
    deterministic: bool = False

    def available(self) -> bool:
        return self.credential_env is None or bool(os.environ.get(self.credential_env))


@dataclass(frozen=True)
class Estimate:
    seconds: float
    cost_usd: float = 0.0
    p_success: float = 1.0


@dataclass
class RawSolve:
    """What an adapter returns before certification."""

    x: np.ndarray  # (S, n_vars) bitstrings, or (1, N) weights for continuous problems
    seconds: float
    best_bound: float | None = None
    cost_usd: float = 0.0
    backend: str = "local"
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Context:
    """A problem with its compiled forms (built once per request)."""

    problem: PortfolioProblem
    compiled: Compiled | None
    compile_ms: float

    @classmethod
    def build(cls, problem: PortfolioProblem) -> Context:
        t0 = time.perf_counter()
        c = None
        if problem.discrete:
            from pfo.quantum.ir import compile_ir

            c = compile_ir(problem.to_ir())
        return cls(problem, c, (time.perf_counter() - t0) * 1e3)


class SolverAdapter(Protocol):
    name: str

    def capabilities(self) -> Capabilities: ...

    def estimate(self, ctx: Context) -> Estimate: ...

    def solve(self, ctx: Context, seed: int, time_limit_s: float) -> RawSolve: ...


def can_solve(a: SolverAdapter, ctx: Context) -> bool:
    cap = a.capabilities()
    if ctx.problem.problem_class not in cap.classes or not cap.available():
        return False
    if ctx.compiled is None:
        return True
    n = ctx.compiled.objective.n
    return (cap.max_vars is None or n <= cap.max_vars) and ctx.compiled.objective.degree <= cap.max_degree


# ---------------------------------------------------------------------- discrete adapters
_DISCRETE = ("P1", "P2", "P3", "P4")


class ScipAdapter:
    name = "scip"

    def __init__(self, time_limit_s: float = 10.0, memory_mb: float = 2000.0) -> None:
        self.time_limit_s, self.memory_mb = time_limit_s, memory_mb

    def capabilities(self) -> Capabilities:
        return Capabilities("exact", _DISCRETE, deterministic=True)

    def estimate(self, ctx: Context) -> Estimate:
        assert ctx.compiled is not None
        n = ctx.compiled.objective.n
        return Estimate(min(self.time_limit_s, 0.01 * n ** (1.5 if ctx.compiled.objective.degree == 2 else 2.5)))

    def solve(self, ctx: Context, seed: int, time_limit_s: float) -> RawSolve:
        assert ctx.compiled is not None
        r = scip_exact(ctx.compiled, time_limit=min(self.time_limit_s, time_limit_s), memory_mb=self.memory_mb)
        x = r.x[None] if r.x is not None else np.zeros((0, ctx.compiled.objective.n), np.uint8)
        return RawSolve(x.astype(np.uint8), r.seconds, best_bound=r.bound if np.isfinite(r.bound) else None,
                        backend="scip", info={"status": r.status, "proven": r.proven})


class SamplerAdapter:
    """Wraps the Phase 4 samplers with the pre-registered parameters."""

    def __init__(self, name: str, kind: str, run: Any, classes: tuple[str, ...] = _DISCRETE,
                 max_vars: int | None = None, prior_s: float = 1.0) -> None:
        self.name, self._kind, self._run, self._classes, self._max, self._prior = (
            name, kind, run, classes, max_vars, prior_s)

    def capabilities(self) -> Capabilities:
        return Capabilities(self._kind, self._classes, self._max)

    def estimate(self, ctx: Context) -> Estimate:
        assert ctx.compiled is not None
        return Estimate(self._prior * max(ctx.compiled.objective.n / 50, 0.2))

    def solve(self, ctx: Context, seed: int, time_limit_s: float) -> RawSolve:
        assert ctx.compiled is not None
        ss = self._run(ctx.compiled, seed)
        return RawSolve(np.asarray(ss.x, np.uint8), ss.seconds, backend=f"local:{ss.solver}",
                        info={k: v for k, v in ss.info.items() if k != "angles"})


class DWaveAdapter:
    """D-Wave QPU (minor-embedded) or hybrid CQM; only with DWAVE_API_TOKEN."""

    def __init__(self, mode: str = "hybrid_cqm", usd_per_second: float = 0.0) -> None:
        self.mode = mode
        self.name = f"dwave_{mode}"
        self.usd_per_second = usd_per_second

    def capabilities(self) -> Capabilities:
        return Capabilities("hardware", ("P1", "P2") if self.mode == "hybrid_cqm" else _DISCRETE, max_degree=2
                            if self.mode == "hybrid_cqm" else 4, sync=False, credential_env="DWAVE_API_TOKEN")

    def estimate(self, ctx: Context) -> Estimate:
        return Estimate(8.0 if self.mode == "hybrid_cqm" else 3.0, cost_usd=0.0)

    def solve(self, ctx: Context, seed: int, time_limit_s: float) -> RawSolve:  # pragma: no cover - needs a token
        from pfo.quantum.hardware import DWaveRunner

        assert ctx.compiled is not None
        r = DWaveRunner(max_runs=1)
        ss = r.hybrid_cqm(ctx.compiled, min(5.0, time_limit_s)) if self.mode == "hybrid_cqm" else r.qpu(ctx.compiled)
        return RawSolve(ss.x, ss.seconds, backend=self.name, info=ss.info)


# ---------------------------------------------------------------------- continuous adapters
class ClarabelQPAdapter:
    """Class MV as a QP handed straight to Clarabel (no modelling layer: ~1 ms for N = 100).

    min 1/2 w'(gamma Sigma)w - mu'w + kappa 1't   s.t.  1'w = 1,  lo <= w <= hi,  -t <= w - w0 <= t.
    """

    name = "clarabel_qp"

    def __init__(self) -> None:
        try:
            import clarabel  # noqa: F401

            self._ok = True
        except ImportError:  # pragma: no cover
            self._ok = False

    def capabilities(self) -> Capabilities:
        return Capabilities("convex", ("MV",) if self._ok else (), deterministic=True)

    def estimate(self, ctx: Context) -> Estimate:
        return Estimate(0.002 + 2e-7 * ctx.problem.n_assets**2)

    def solve(self, ctx: Context, seed: int, time_limit_s: float) -> RawSolve:
        import clarabel
        from scipy import sparse as sp

        p = ctx.problem
        a = p.arrays()
        n = p.n_assets
        sig = 0.5 * (a["sigma"] + a["sigma"].T)
        tv = p.turnover_kappa > 0
        m = 2 * n if tv else n
        P = sp.lil_matrix((m, m))
        P[:n, :n] = p.risk_aversion * sig
        P = sp.triu(sp.csc_matrix(P), format="csc")
        q = np.concatenate([-a["mu"], np.full(n, p.turnover_kappa)]) if tv else -a["mu"]
        eye = sp.identity(n, format="csc")
        rows = [sp.hstack([sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, m - n))]) if tv else
                sp.csc_matrix(np.ones((1, n)))]
        b = [np.ones(1)]
        z = sp.csc_matrix((n, n))
        if tv:
            rows += [sp.hstack([eye, z]), sp.hstack([-eye, z]), sp.hstack([eye, -eye]), sp.hstack([-eye, -eye])]
            b += [np.full(n, p.upper), np.full(n, -p.lower), a["w0"], -a["w0"]]
        else:
            rows += [eye, -eye]
            b += [np.full(n, p.upper), np.full(n, -p.lower)]
        A = sp.vstack(rows, format="csc")
        bb = np.concatenate(b)
        st = clarabel.DefaultSettings()
        st.verbose = False
        st.time_limit = float(min(time_limit_s, 60.0))
        t0 = time.perf_counter()
        sol = clarabel.DefaultSolver(P, q, A, bb, [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(bb) - 1)], st
                                     ).solve()
        sec = time.perf_counter() - t0
        status = str(sol.status)
        if "Solved" not in status:
            return RawSolve(np.zeros((0, n)), sec, backend=self.name, info={"status": status})
        x = _project(np.asarray(sol.x[:n], float), p.lower, p.upper)[None]
        return RawSolve(x, sec, backend=self.name, info={"status": status, "iterations": int(sol.iterations)})


class ConvexAdapter:
    """Class MV through cvxpy with one named conic / QP backend."""

    def __init__(self, backend: str) -> None:
        import cvxpy as cp

        self.backend = backend
        self.name = f"cvx_{backend.lower()}"
        self._ok = backend in cp.installed_solvers()  # cached: the lookup costs ~10 ms per call

    def capabilities(self) -> Capabilities:
        return Capabilities("convex", ("MV",) if self._ok else (), deterministic=True)

    def estimate(self, ctx: Context) -> Estimate:
        return Estimate(0.02 + 1e-5 * ctx.problem.n_assets**2)

    def solve(self, ctx: Context, seed: int, time_limit_s: float) -> RawSolve:
        import cvxpy as cp

        p = ctx.problem
        a = p.arrays()
        n = p.n_assets
        sig = 0.5 * (a["sigma"] + a["sigma"].T)
        w = cp.Variable(n)
        obj = -a["mu"] @ w + 0.5 * p.risk_aversion * cp.quad_form(w, cp.psd_wrap(sig))
        if p.turnover_kappa:
            obj = obj + p.turnover_kappa * cp.norm1(w - a["w0"])
        prob = cp.Problem(cp.Minimize(obj), [cp.sum(w) == 1, w >= p.lower, w <= p.upper])
        t0 = time.perf_counter()
        limit = float(min(time_limit_s, 60.0))
        opts = {"CLARABEL": {"time_limit": limit}, "OSQP": {"time_limit": limit}, "SCS": {"time_limit_secs": limit},
                "HIGHS": {"time_limit": limit}}.get(self.backend, {})
        try:
            prob.solve(solver=self.backend, **opts)
            x = np.asarray(w.value, float)[None] if w.value is not None else np.zeros((0, n))
            status = prob.status
        except Exception as e:  # solver failure is a result, the router falls back
            x, status = np.zeros((0, n)), f"error: {e}"
        sec = time.perf_counter() - t0
        if len(x):  # project tiny budget / bound violations of first-order solvers onto the box-simplex
            x = _project(x[0], p.lower, p.upper)[None]
        return RawSolve(x, sec, backend=self.name, info={"status": status})


def _project(w: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Euclidean projection onto {sum w = 1, lo <= w <= hi} by bisection on the shift."""
    a, b = float(np.min(w - hi)) - 1.0, float(np.max(w - lo)) + 1.0
    for _ in range(100):
        m = 0.5 * (a + b)
        s = np.clip(w - m, lo, hi).sum()
        a, b = (m, b) if s > 1 else (a, m)
    return np.clip(w - 0.5 * (a + b), lo, hi)


# ---------------------------------------------------------------------- registry
def default_adapters(scip_time_s: float = 10.0, include_hardware: bool = True) -> list[Any]:
    s = load_prereg()["solvers"]
    out: list[Any] = [
        ScipAdapter(scip_time_s),
        SamplerAdapter("sa", "heuristic", lambda c, seed: H.simulated_annealing(c, s["sa"]["reads"], s["sa"]["sweeps"],
                                                                               seed), prior_s=0.3),
        SamplerAdapter("tabu", "heuristic", lambda c, seed: H.tabu(c, s["tabu"]["reads"], s["tabu"]["timeout_ms"],
                                                                  seed), prior_s=0.6),
        SamplerAdapter("sb", "quantum_inspired", lambda c, seed: H.simulated_bifurcation(c, s["sb"]["agents"],
                                                                                        s["sb"]["max_steps"], seed),
                       prior_s=0.5),
        SamplerAdapter("poly_sa_native", "heuristic", lambda c, seed: H.polynomial_annealing(
            c, s["poly_sa_native"]["reads"], s["poly_sa_native"]["sweeps"], seed), ("P3", "P4"),
            s["poly_sa_native"]["max_vars"], prior_s=2.0),
        SamplerAdapter("qaoa", "gate_model_sim", lambda c, seed: Q.qaoa(
            c, s["qaoa"]["p"], "x", s["qaoa"]["alpha_cvar"], s["qaoa"]["maxiter"], s["qaoa"]["shots"], seed),
            max_vars=s["qaoa"]["max_qubits"], prior_s=3.0),
        SamplerAdapter("xy_qaoa", "gate_model_sim", lambda c, seed: Q.qaoa(
            c, s["xy_qaoa"]["p"], "xy", s["xy_qaoa"]["alpha_cvar"], s["xy_qaoa"]["maxiter"], s["xy_qaoa"]["shots"],
            seed), ("P1",), s["xy_qaoa"]["max_qubits"], prior_s=3.0),
        SamplerAdapter("cvar_vqa", "gate_model_sim", lambda c, seed: Q.cvar_vqa(
            c, s["cvar_vqa"]["reps"], s["cvar_vqa"]["alpha_cvar"], s["cvar_vqa"]["maxiter"], s["cvar_vqa"]["shots"],
            seed), max_vars=s["cvar_vqa"]["max_qubits"], prior_s=6.0),
        SamplerAdapter("bf_dcqo_open", "gate_model_sim", lambda c, seed: Q.bf_dcqo(
            c, s["bf_dcqo_open"]["iterations"], s["bf_dcqo_open"]["steps"], shots=s["bf_dcqo_open"]["shots"],
            seed=seed), max_vars=s["bf_dcqo_open"]["max_qubits"], prior_s=2.0),
        # HiGHS is not registered: its QP path looped without returning on MV problems with turnover (Phase 6 drills)
        ClarabelQPAdapter(), ConvexAdapter("CLARABEL"), ConvexAdapter("OSQP"), ConvexAdapter("SCS"),
    ]
    if include_hardware:
        out += [DWaveAdapter("hybrid_cqm"), DWaveAdapter("qpu")]
    return out
