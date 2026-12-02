"""Portfolio IR (ADR-01) and its compiler to QUBO / HUBO / CQM / Ising.

One problem description (``PortfolioIR``) is compiled to every solver
format, so all solvers in the benchmark optimise *exactly the same*
function. Problem classes (proposal section 9.4):

* **P1 asset selection** - z in {0,1}^N, choose exactly K names, equal weights:
  ``min theta1/K^2 z'Sz - theta2/K mu'z`` s.t. ``1'z = K``          (QUBO, 1 bit/asset)
* **P2 discrete lots** - n_i = sum_b 2^b x_ib in [0, 2^B - 1], w = n / L, sum n = L:
  ``min gamma w'Sw - mu'w + kappa |w - w0|^2``                        (QUBO, B bits/asset)
* **P3 mean-variance-skewness-kurtosis** - as P2 with the 4th-order Taylor expansion of
  power utility (gamma = risk aversion):
  ``min -mu'w + g/2 w'Sw - g(g+1)/6 S3[w,w,w] + g(g+1)(g+2)/24 K4[w,w,w,w]``     (HUBO, degree 4)
* **P4 impact-aware rebalancing** - as P2 with market impact ``sum_i eta_i |w_i - w0_i|^1.5``
  approximated by ``a d^2 + b d^4`` (least squares on [-u, u]); per-asset terms of degree <= B.

Constraints are compiled two ways: as a quadratic penalty ``A (sum - target)^2`` (QUBO/HUBO
for unconstrained solvers) and natively (dimod CQM; XY-mixer QAOA for P1). ``A`` defaults to
an automatic bound: larger than the largest objective change of a single bit flip.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from itertools import combinations_with_replacement
from typing import Any

import numpy as np

from pfo.quantum.poly import BinaryPolynomial, Term

CLASSES = ("P1", "P2", "P3", "P4")


@dataclass
class PortfolioIR:
    name: str
    problem: str  # P1..P4
    tickers: list[str]
    mu: np.ndarray  # expected excess return over the holding period
    sigma: np.ndarray
    k: int = 0  # P1 cardinality
    bits: int = 1  # bits per asset (P2-P4)
    lots: int = 0  # total lots L (P2-P4): sum n = L
    gamma: float = 5.0
    theta: tuple[float, float] = (1.0, 1.0)  # P1 weights on risk and return
    kappa: float = 0.0  # P2 quadratic turnover weight
    w0: np.ndarray | None = None
    coskew: np.ndarray | None = None  # P3 (N,N,N)
    cokurt: np.ndarray | None = None  # P3 (N,N,N,N)
    eta: np.ndarray | None = None  # P4 impact coefficients
    meta: dict = field(default_factory=dict)

    @property
    def n_assets(self) -> int:
        return len(self.mu)

    @property
    def n_vars(self) -> int:
        return self.n_assets if self.problem == "P1" else self.n_assets * self.bits

    # ------------------------------------------------------------------ decoding
    def lots_of(self, x: np.ndarray) -> np.ndarray:
        """(S, N) integer lots from bitstrings (S, n_vars); P1: the selection vector."""
        x = np.atleast_2d(x)
        if self.problem == "P1":
            return x.astype(float)
        p = x.reshape(x.shape[0], self.n_assets, self.bits)
        return (p * (2 ** np.arange(self.bits))).sum(axis=2).astype(float)

    def weights(self, x: np.ndarray) -> np.ndarray:
        n = self.lots_of(x)
        return n / self.k if self.problem == "P1" else n / self.lots

    def feasible(self, x: np.ndarray) -> np.ndarray:
        n = self.lots_of(x)
        target = self.k if self.problem == "P1" else self.lots
        return np.isclose(n.sum(axis=1), target)

    # ------------------------------------------------------------------ true objective (continuous form)
    def objective_w(self, w: np.ndarray) -> np.ndarray:
        """Objective (to minimise) at weights w (S, N) - without any penalty."""
        w = np.atleast_2d(w)
        risk = np.einsum("si,ij,sj->s", w, self.sigma, w)
        ret = w @ self.mu
        if self.problem == "P1":
            t1, t2 = self.theta
            return t1 * risk - t2 * ret
        g = self.gamma
        if self.problem == "P2":
            out = g * risk - ret
            if self.kappa and self.w0 is not None:
                out = out + self.kappa * ((w - self.w0) ** 2).sum(axis=1)
            return out
        if self.problem == "P3":
            out = -ret + g / 2 * risk
            if self.coskew is not None:
                out = out - g * (g + 1) / 6 * np.einsum("ijk,si,sj,sk->s", self.coskew, w, w, w)
            if self.cokurt is not None:
                out = out + g * (g + 1) * (g + 2) / 24 * np.einsum("ijkl,si,sj,sk,sl->s", self.cokurt, w, w, w, w)
            return out
        if self.problem == "P4":
            a, b = impact_fit()
            d = w - (self.w0 if self.w0 is not None else 0.0)
            eta = self.eta if self.eta is not None else np.zeros(self.n_assets)
            return g / 2 * risk - ret + ((a * d**2 + b * d**4) * eta).sum(axis=1)
        raise ValueError(self.problem)

    def objective(self, x: np.ndarray) -> np.ndarray:
        return self.objective_w(self.weights(x))

    # ------------------------------------------------------------------ identity
    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({k: v for k, v in asdict(self).items() if not isinstance(v, np.ndarray)
                             and k != "meta"}, sort_keys=True, default=str).encode())
        for arr in (self.mu, self.sigma, self.w0, self.coskew, self.cokurt, self.eta):
            if arr is not None:
                h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        return h.hexdigest()[:16]

    def save(self, path: Any) -> None:
        arrays = {k: v for k, v in asdict(self).items() if isinstance(v, np.ndarray)}
        scalars = {k: v for k, v in asdict(self).items() if not isinstance(v, np.ndarray) and v is not None}
        np.savez_compressed(path, __meta__=np.asarray(json.dumps(scalars, default=list)), **arrays)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Any) -> PortfolioIR:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["__meta__"]))
            arrays = {k: z[k] for k in z.files if k != "__meta__"}
        meta["theta"] = tuple(meta.get("theta", (1.0, 1.0)))
        return cls(**meta, **arrays)


def impact_fit(u: float = 0.5) -> tuple[float, float]:
    """Least-squares a, b with |d|^1.5 ~ a d^2 + b d^4 on [-u, u]."""
    d = np.linspace(-u, u, 401)
    a_mat = np.column_stack([d**2, d**4])
    coef, *_ = np.linalg.lstsq(a_mat, np.abs(d) ** 1.5, rcond=None)
    return float(coef[0]), float(coef[1])


# ---------------------------------------------------------------------- compiler
def _linear_map(ir: PortfolioIR) -> tuple[np.ndarray, float]:
    """w = P x (P: N x n_vars) and the scale."""
    if ir.problem == "P1":
        return np.eye(ir.n_assets) / ir.k, 1.0 / ir.k
    p = np.zeros((ir.n_assets, ir.n_vars))
    for i in range(ir.n_assets):
        for b in range(ir.bits):
            p[i, i * ir.bits + b] = 2**b / ir.lots
    return p, 1.0 / ir.lots


def _poly_of_tensor(t: np.ndarray, p: np.ndarray, scale: float, tol: float) -> list[tuple[Term, float]]:
    """sum_{i1..id} T[i1..id] prod_k (P x)_{ik}, expanded over variables (symmetric tensor, unique index loops)."""
    order = t.ndim
    n_assets = t.shape[0]
    cols = [np.flatnonzero(p[i]) for i in range(n_assets)]
    items: list[tuple[Term, float]] = []
    from math import factorial

    from numpy import unique

    for idx in combinations_with_replacement(range(n_assets), order):
        v = t[idx]
        if abs(v) <= tol:
            continue
        _, counts = unique(idx, return_counts=True)
        mult = factorial(order) / np.prod([factorial(c) for c in counts])
        base = scale * mult * v

        def expand(k: int, acc_vars: tuple[int, ...], acc_c: float, _idx: tuple = idx) -> None:
            if k == order:
                items.append((acc_vars, acc_c))
                return
            for var in cols[_idx[k]]:
                expand(k + 1, (*acc_vars, var), acc_c * p[_idx[k], var], _idx)

        expand(0, (), base)
    return items


def compile_objective(ir: PortfolioIR, tol: float = 0.0) -> BinaryPolynomial:
    """The penalty-free objective as a binary polynomial in the encoding variables."""
    p, _ = _linear_map(ir)
    n = ir.n_vars
    items: list[tuple[Term, float]] = []
    sig = p.T @ ir.sigma @ p  # (n, n)
    lin = p.T @ ir.mu
    if ir.problem == "P1":
        t1, t2 = ir.theta
        risk_w, ret_w = t1, t2
    elif ir.problem == "P2":
        risk_w, ret_w = ir.gamma, 1.0
    else:
        risk_w, ret_w = ir.gamma / 2, 1.0
    for i in range(n):
        items.append(((i,), risk_w * sig[i, i] - ret_w * lin[i]))
        for j in range(i + 1, n):
            if sig[i, j] != 0:
                items.append(((i, j), 2 * risk_w * sig[i, j]))
    if ir.problem == "P2" and ir.kappa and ir.w0 is not None:
        # kappa * sum_i (w_i - w0_i)^2 = kappa (x'P'Px - 2 w0'Px + w0'w0)
        pp = p.T @ p
        l2 = p.T @ ir.w0
        for i in range(n):
            items.append(((i,), ir.kappa * (pp[i, i] - 2 * l2[i])))
            for j in range(i + 1, n):
                if pp[i, j] != 0:
                    items.append(((i, j), 2 * ir.kappa * pp[i, j]))
        items.append(((), ir.kappa * float(ir.w0 @ ir.w0)))
    if ir.problem == "P3":
        g = ir.gamma
        if ir.coskew is not None:
            items += _poly_of_tensor(ir.coskew, p, -g * (g + 1) / 6, tol)
        if ir.cokurt is not None:
            items += _poly_of_tensor(ir.cokurt, p, g * (g + 1) * (g + 2) / 24, tol)
    if ir.problem == "P4":
        a, b = impact_fit()
        w0 = ir.w0 if ir.w0 is not None else np.zeros(ir.n_assets)
        eta = ir.eta if ir.eta is not None else np.zeros(ir.n_assets)
        for i in range(ir.n_assets):
            if eta[i] == 0:
                continue
            # d = p_i'x - w0_i, a d^2 + b d^4 expanded with the multinomial theorem over the asset's bits
            coeffs = p[i]
            vars_i = np.flatnonzero(coeffs)
            # polynomial in d: represent d as sum c_v x_v + c0
            poly_d: dict[Term, float] = {(): -w0[i]}
            for v in vars_i:
                poly_d[(int(v),)] = float(coeffs[v])
            d2 = _mul(poly_d, poly_d)
            d4 = _mul(d2, d2)
            for t, c in d2.items():
                items.append((t, eta[i] * a * c))
            for t, c in d4.items():
                items.append((t, eta[i] * b * c))
    return BinaryPolynomial.from_terms(n, items)


def _mul(a: dict[Term, float], b: dict[Term, float]) -> dict[Term, float]:
    out: dict[Term, float] = {}
    for ta, ca in a.items():
        for tb, cb in b.items():
            t = tuple(sorted(set(ta) | set(tb)))  # x^2 = x
            out[t] = out.get(t, 0.0) + ca * cb
    return out


def constraint_poly(ir: PortfolioIR) -> BinaryPolynomial:
    """(sum of lots - target)^2 as a binary polynomial (0 exactly on feasible bitstrings)."""
    if ir.problem == "P1":
        c = np.ones(ir.n_vars)
        target = ir.k
    else:
        c = np.array([2**b for _ in range(ir.n_assets) for b in range(ir.bits)], dtype=float)
        target = ir.lots
    items: list[tuple[Term, float]] = [((), float(target**2))]
    for i in range(ir.n_vars):
        items.append(((i,), c[i] ** 2 - 2 * target * c[i]))
        for j in range(i + 1, ir.n_vars):
            items.append(((i, j), 2 * c[i] * c[j]))
    return BinaryPolynomial.from_terms(ir.n_vars, items)


def auto_penalty(obj: BinaryPolynomial, factor: float = 2.0) -> float:
    """A bound larger than the largest objective change of any single bit flip (proposal 8.7b)."""
    mass = np.zeros(obj.n)
    for t, v in obj.terms.items():
        for i in t:
            mass[i] += abs(v)
    top = float(np.max(mass)) if len(mass) else 0.0
    return float(factor * max(top, 1e-9))


@dataclass
class Compiled:
    ir: PortfolioIR
    objective: BinaryPolynomial
    constraint: BinaryPolynomial
    penalty: float

    @property
    def penalised(self) -> BinaryPolynomial:
        return self.objective.add(self.constraint, self.penalty)

    def to_cqm(self) -> Any:
        """dimod CQM: the objective (degree <= 2 only) with the sum constraint kept as a constraint."""
        import dimod

        if self.objective.degree > 2:
            raise ValueError("CQM needs a quadratic objective: quadratize or use a HUBO solver")
        cqm = dimod.ConstrainedQuadraticModel()
        cqm.set_objective(self.objective.to_bqm())
        if self.ir.problem == "P1":
            coef = {i: 1.0 for i in range(self.ir.n_vars)}
            rhs = self.ir.k
        else:
            coef = {i: float(2 ** (i % self.ir.bits)) for i in range(self.ir.n_vars)}
            rhs = self.ir.lots
        cqm.add_constraint_from_iterable(list(coef.items()), "==", rhs=rhs, label="budget")
        return cqm


def compile_ir(ir: PortfolioIR, penalty: float | None = None, tol: float = 0.0) -> Compiled:
    obj = compile_objective(ir, tol)
    return Compiled(ir, obj, constraint_poly(ir), penalty if penalty is not None else auto_penalty(obj))
