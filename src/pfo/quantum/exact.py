"""Exact classical baselines: proven optima (or best bounds) for every instance.

* ``scip_exact`` - SCIP on the *same* binary encoding: minimise the compiled
  objective polynomial (any degree) subject to the linear budget constraint.
  Products of binaries are handled exactly by SCIP (no penalty, no
  relaxation), so the result is a proven optimum or a best bound with a gap.
* ``brute_force`` - full enumeration for <= 22 variables, used to cross-check SCIP.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Any

import numpy as np

from pfo.quantum.ir import Compiled, impact_fit


@dataclass
class ExactResult:
    method: str
    value: float  # best objective found (penalty-free, feasible)
    bound: float  # proven lower bound
    status: str
    seconds: float
    x: np.ndarray | None

    @property
    def gap(self) -> float:
        return abs(self.value - self.bound) / max(abs(self.value), 1e-12)

    @property
    def proven(self) -> bool:
        return self.status == "optimal"


def _encode(ir: Any, lots: np.ndarray) -> np.ndarray:
    if ir.problem == "P1":
        return lots.astype(np.uint8)
    bits = ((lots.astype(int)[:, None] >> np.arange(ir.bits)) & 1).astype(np.uint8)
    return bits.reshape(-1)


def scip_exact(c: Compiled, time_limit: float = 120.0, threads: int = 1, memory_mb: float = 4000.0) -> ExactResult:
    """Exact solve in the *integer* lot space (equivalent to the binary encoding, far fewer variables):
    z in {0,1}^N (P1) or n in {0..2^B-1}^N with sum n = L (P2-P4); polynomial objective of the IR."""
    from math import factorial

    from pyscipopt import Model, quicksum

    t0 = time.perf_counter()
    ir = c.ir
    m = Model()
    m.hideOutput()
    m.setParam("limits/time", time_limit)
    m.setParam("limits/memory", memory_mb)
    m.setParam("parallel/maxnthreads", threads)
    m.setParam("separating/flower/freq", -1)  # its hypergraph exhausts memory on dense quartic models
    n_assets = ir.n_assets
    if ir.problem == "P1":
        v = [m.addVar(vtype="B", name=f"z{i}") for i in range(n_assets)]
        m.addCons(quicksum(v) == ir.k)
        scale = 1.0 / ir.k
    else:
        v = [m.addVar(vtype="I", lb=0, ub=2**ir.bits - 1, name=f"n{i}") for i in range(n_assets)]
        m.addCons(quicksum(v) == ir.lots)
        scale = 1.0 / ir.lots
    w = [scale * vi for vi in v]
    g = ir.gamma
    if ir.problem == "P1":
        risk_w, ret_w = ir.theta
    elif ir.problem == "P2":
        risk_w, ret_w = g, 1.0
    else:
        risk_w, ret_w = g / 2, 1.0
    expr = -ret_w * quicksum(float(ir.mu[i]) * w[i] for i in range(n_assets))
    expr += risk_w * quicksum(float(ir.sigma[i, i]) * w[i] * w[i] for i in range(n_assets))
    expr += risk_w * quicksum(2 * float(ir.sigma[i, j]) * w[i] * w[j]
                              for i in range(n_assets) for j in range(i + 1, n_assets))
    if ir.problem == "P2" and ir.kappa and ir.w0 is not None:
        expr += ir.kappa * quicksum((w[i] - float(ir.w0[i])) * (w[i] - float(ir.w0[i])) for i in range(n_assets))
    if ir.problem == "P3":
        for tensor, coef in ((ir.coskew, -g * (g + 1) / 6), (ir.cokurt, g * (g + 1) * (g + 2) / 24)):
            if tensor is None:
                continue
            terms = []
            for idx in combinations_with_replacement(range(n_assets), tensor.ndim):
                val = float(tensor[idx])
                if val == 0.0:
                    continue
                _, counts = np.unique(idx, return_counts=True)
                mult = factorial(tensor.ndim) / np.prod([factorial(k) for k in counts])
                prod: Any = v[idx[0]]
                for j in idx[1:]:
                    prod = prod * v[j]
                terms.append(coef * mult * val * scale ** tensor.ndim * prod)
            expr += quicksum(terms)
    if ir.problem == "P4":
        a, b = impact_fit()
        w0 = ir.w0 if ir.w0 is not None else np.zeros(n_assets)
        eta = ir.eta if ir.eta is not None else np.zeros(n_assets)
        for i in range(n_assets):
            if eta[i]:
                d = w[i] - float(w0[i])
                expr += float(eta[i]) * (a * d * d + b * d * d * d * d)
    z = m.addVar(lb=None, name="obj")
    m.addCons(z >= expr)
    m.setObjective(z, "minimize")
    m.optimize()
    status = str(m.getStatus())
    xv = None
    if m.getNSols():
        lots = np.array([round(m.getVal(vi)) for vi in v], dtype=float)
        xv = _encode(ir, lots)
    value = float(c.objective.energy(xv)) if xv is not None else float("inf")
    bound = float(m.getDualbound())
    if status == "optimal":
        bound = value  # same optimum; avoids 1e-12 differences between SCIP's and our evaluation
    return ExactResult("scip", value, min(bound, value), status, time.perf_counter() - t0, xv)


def brute_force(c: Compiled) -> ExactResult:
    t0 = time.perf_counter()
    e = c.objective.all_energies()
    feas = c.constraint.all_energies() == 0
    e = np.where(feas, e, np.inf)
    k = int(np.argmin(e))
    x = ((k >> np.arange(c.objective.n)) & 1).astype(np.uint8)
    return ExactResult("brute_force", float(e[k]), float(e[k]), "optimal", time.perf_counter() - t0, x)
