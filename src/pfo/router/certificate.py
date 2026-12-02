"""Classical certificates (proposal section 10.4).

Every candidate answer is decoded, checked for feasibility exactly and re-scored
in float64 from the problem data; the reported objective is never the solver's
own number. Discrete answers are checked in lot space (budget, cardinality,
caps, binary values); continuous answers against the budget and box bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pfo.quantum.ir import PortfolioIR
from pfo.router.problem import PortfolioProblem

TOL_BUDGET = 1e-6
TOL_BOUND = 1e-7


@dataclass(frozen=True)
class Certificate:
    feasible: bool
    objective: float  # +inf when infeasible
    weights: np.ndarray
    reason: str = ""


def certify_bits(ir: PortfolioIR, x: np.ndarray) -> list[Certificate]:
    """Certify bitstring rows (S, n_vars) of a discrete problem."""
    x = np.atleast_2d(np.asarray(x))
    out: list[Certificate] = []
    if x.shape[1] != ir.n_vars:
        return [Certificate(False, np.inf, np.zeros(ir.n_assets), f"expected {ir.n_vars} variables, got {x.shape[1]}")
                for _ in range(len(x))]
    binary = np.isin(x, (0, 1)).all(axis=1)
    lots = ir.lots_of(np.where(binary[:, None], x, 0).astype(np.uint8))
    target = ir.k if ir.problem == "P1" else ir.lots
    cap = 1 if ir.problem == "P1" else 2**ir.bits - 1
    w = lots / target
    obj = ir.objective_w(w)
    for s in range(len(x)):
        if not binary[s]:
            out.append(Certificate(False, np.inf, w[s], "non-binary values"))
        elif int(round(lots[s].sum())) != target:
            out.append(Certificate(False, np.inf, w[s], f"budget {lots[s].sum():.0f} != {target}"))
        elif (lots[s] < 0).any() or (lots[s] > cap).any():
            out.append(Certificate(False, np.inf, w[s], "lot cap violated"))
        elif not np.isfinite(obj[s]):
            out.append(Certificate(False, np.inf, w[s], "non-finite objective"))
        else:
            out.append(Certificate(True, float(obj[s]), w[s]))
    return out


def certify_weights(problem: PortfolioProblem, w: np.ndarray) -> Certificate:
    """Certify a continuous (class MV) weight vector."""
    w = np.asarray(w, dtype=np.float64).ravel()
    if w.shape != (problem.n_assets,) or not np.isfinite(w).all():
        return Certificate(False, np.inf, w, "wrong shape or non-finite")
    if abs(w.sum() - 1.0) > TOL_BUDGET:
        return Certificate(False, np.inf, w, f"budget {w.sum():.8f} != 1")
    if (w < problem.lower - TOL_BOUND).any() or (w > problem.upper + TOL_BOUND).any():
        return Certificate(False, np.inf, w, "bounds violated")
    return Certificate(True, float(problem.objective_w(w[None])[0]), w)


def best(certs: list[Certificate]) -> Certificate | None:
    ok = [c for c in certs if c.feasible]
    return min(ok, key=lambda c: c.objective) if ok else None
