"""Portfolio optimisers (proposal section 8). All long-only, fully invested unless stated.

Units: ``mu`` is the expected excess return over the holding period (21
sessions), ``sigma`` the covariance of returns over the same period. Every
solver call has a deterministic fallback (equal weight within the universe)
so a failed solve can never stop a backtest; failures are counted.

* ``mean_variance``   max  mu'w - gamma/2 w'Sw - kappa |w - w0|_1                      (8.1)
* ``robust_mv``       ... - delta |Omega^1/2 w|_2, Omega = diag(conformal widths^2)    (8.3)
* ``cvar``            max  mu'w - lam CVaR_alpha(w) - kappa |w - w0|_1  (Rockafellar-Uryasev LP, 8.2)
* ``risk_parity``     equal risk contributions (log-barrier convex form, 8.4)
* ``black_litterman`` posterior mean from equilibrium + ML views with view variances (8.5)
* ``cardinality_mv``  MIQP: mean-variance with exactly K names (SCIP, 8.6)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
from loguru import logger

FAILURES: Counter[str] = Counter()


@dataclass(frozen=True)
class Bounds:
    upper: float = 0.15
    lower: float = 0.0

    def cap(self, n: int) -> float:
        return max(self.upper, 1.0 / n)  # always feasible


def _equal(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def _clean(w: np.ndarray | None, n: int, label: str) -> np.ndarray:
    if w is None or not np.isfinite(w).all():
        FAILURES[label] += 1
        return _equal(n)
    w = np.clip(np.asarray(w, dtype=float).ravel(), 0.0, None)
    s = w.sum()
    if s <= 0:
        FAILURES[label] += 1
        return _equal(n)
    return w / s


def _solve(prob: cp.Problem, w: cp.Variable, n: int, label: str, solver: str | None = None) -> np.ndarray:
    try:
        prob.solve(solver=solver) if solver else prob.solve()
    except (cp.error.SolverError, ValueError, ArithmeticError) as exc:
        logger.debug(f"{label}: {exc}")
        return _clean(None, n, label)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return _clean(None, n, label)
    return _clean(w.value, n, label)


def _psd(sigma: np.ndarray) -> np.ndarray:
    s = (sigma + sigma.T) / 2
    vals, vecs = np.linalg.eigh(s)
    return (vecs * np.clip(vals, 1e-12, None)) @ vecs.T


def mean_variance(mu: np.ndarray, sigma: np.ndarray, gamma: float = 5.0, w0: np.ndarray | None = None,
                  kappa: float = 0.0, bounds: Bounds = Bounds(), omega: np.ndarray | None = None,
                  delta: float = 0.0, label: str = "mean_variance") -> np.ndarray:
    n = len(mu)
    w = cp.Variable(n)
    obj = mu @ w - gamma / 2 * cp.quad_form(w, cp.psd_wrap(_psd(sigma)))
    if kappa > 0 and w0 is not None:
        obj -= kappa * cp.norm1(w - w0)
    if delta > 0 and omega is not None:
        obj -= delta * cp.norm2(cp.multiply(np.sqrt(np.clip(omega, 0, None)), w))
    cons = [cp.sum(w) == 1, w >= bounds.lower, w <= bounds.cap(n)]
    return _solve(cp.Problem(cp.Maximize(obj), cons), w, n, label)


def robust_mv(mu: np.ndarray, sigma: np.ndarray, width: np.ndarray, gamma: float = 5.0, delta: float = 1.0,
              w0: np.ndarray | None = None, kappa: float = 0.0, bounds: Bounds = Bounds()) -> np.ndarray:
    """Mean-variance with an ellipsoidal penalty on forecast uncertainty (widths from conformal intervals)."""
    return mean_variance(mu, sigma, gamma, w0, kappa, bounds, omega=np.square(width), delta=delta, label="robust_mv")


def cvar(mu: np.ndarray, scenarios: np.ndarray, lam: float = 2.0, alpha: float = 0.95, w0: np.ndarray | None = None,
         kappa: float = 0.0, bounds: Bounds = Bounds()) -> np.ndarray:
    """Max mu'w - lam * CVaR_alpha of scenario losses (linear program)."""
    s, n = scenarios.shape
    w = cp.Variable(n)
    zeta = cp.Variable()
    v = cp.Variable(s, nonneg=True)
    cvar_expr = zeta + cp.sum(v) / ((1 - alpha) * s)
    obj = mu @ w - lam * cvar_expr
    if kappa > 0 and w0 is not None:
        obj -= kappa * cp.norm1(w - w0)
    cons = [v >= -scenarios @ w - zeta, cp.sum(w) == 1, w >= bounds.lower, w <= bounds.cap(n)]
    return _solve(cp.Problem(cp.Maximize(obj), cons), w, n, "cvar", solver="HIGHS")


def risk_parity(sigma: np.ndarray, budget: np.ndarray | None = None) -> np.ndarray:
    """Equal (or budgeted) risk contributions: min 1/2 y'Sy - sum b_i log y_i, w = y / sum y."""
    n = len(sigma)
    b = _equal(n) if budget is None else budget / budget.sum()
    y = cp.Variable(n, pos=True)
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(_psd(sigma))) - b @ cp.log(y)))
    return _solve(prob, y, n, "risk_parity")


def black_litterman_mu(sigma: np.ndarray, w_eq: np.ndarray, views: np.ndarray, view_var: np.ndarray,
                       tau: float = 0.05, risk_aversion: float = 2.5) -> np.ndarray:
    """Posterior expected returns with absolute views on every name (P = I).

    pi = delta * Sigma * w_eq (equilibrium, here relative to the equal-weight universe);
    mu_BL = [(tau S)^-1 + Omega^-1]^-1 [(tau S)^-1 pi + Omega^-1 q]; names without a view keep pi.
    """
    n = len(w_eq)
    pi = risk_aversion * sigma @ w_eq
    pi = pi - pi.mean()  # views are excess returns over the universe average
    has = np.isfinite(views) & np.isfinite(view_var) & (view_var > 0)
    if not has.any():
        return pi
    ts_inv = np.linalg.inv(tau * _psd(sigma) + 1e-12 * np.eye(n))
    om_inv = np.zeros(n)
    om_inv[has] = 1.0 / view_var[has]
    q = np.where(has, views, 0.0)
    a = ts_inv + np.diag(om_inv)
    return np.linalg.solve(a, ts_inv @ pi + om_inv * q)


@dataclass
class CardinalityResult:
    weights: np.ndarray
    status: str
    gap: float | None = None
    extra: dict = field(default_factory=dict)


def cardinality_mv(mu: np.ndarray, sigma: np.ndarray, k: int, gamma: float = 5.0, w0: np.ndarray | None = None,
                   kappa: float = 0.0, lower: float = 0.02, upper: float = 0.25,
                   time_limit: float = 20.0) -> CardinalityResult:
    """MIQP: exactly ``k`` names, lower <= w_i <= upper when held (SCIP). Proven optimum or best bound + gap."""
    n = len(mu)
    k = min(k, n)
    upper = max(upper, 1.0 / k)
    w = cp.Variable(n)
    z = cp.Variable(n, boolean=True)
    obj = mu @ w - gamma / 2 * cp.quad_form(w, cp.psd_wrap(_psd(sigma)))
    if kappa > 0 and w0 is not None:
        obj -= kappa * cp.norm1(w - w0)
    cons = [cp.sum(w) == 1, w >= lower * z, w <= upper * z, cp.sum(z) == k]
    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver="SCIP", scip_params={"limits/time": time_limit})
    except (cp.error.SolverError, ValueError) as exc:
        logger.debug(f"cardinality_mv: {exc}")
        return CardinalityResult(_topk_fallback(mu, sigma, k, gamma), "fallback")
    if w.value is None:
        FAILURES["cardinality_mv"] += 1
        return CardinalityResult(_topk_fallback(mu, sigma, k, gamma), f"fallback:{prob.status}")
    stats = prob.solver_stats
    return CardinalityResult(_clean(w.value, n, "cardinality_mv"), str(prob.status),
                             extra={"solve_time": getattr(stats, "solve_time", None)})


def _topk_fallback(mu: np.ndarray, sigma: np.ndarray, k: int, gamma: float) -> np.ndarray:
    idx = np.argsort(-mu)[:k]
    out = np.zeros(len(mu))
    out[idx] = mean_variance(mu[idx], sigma[np.ix_(idx, idx)], gamma, bounds=Bounds(1.0))
    return out
