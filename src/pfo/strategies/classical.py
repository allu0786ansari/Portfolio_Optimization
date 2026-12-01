"""Classical baselines: equal weight, inverse volatility, min-variance, Markowitz (v1 rule).

All of them allocate only over ``History.eligible`` (the point-in-time
universe; every name when the mask is absent) and, inside it, only over names
with a complete return window. Everything else gets weight 0.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
from loguru import logger
from sklearn.covariance import LedoitWolf

from pfo.strategies.base import History, Strategy, embed, normalize_long_only


def _window(hist: History, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """(returns window restricted to usable names, their column indices)."""
    idx = hist.eligible_idx
    win = hist.returns[-lookback:][:, idx]
    complete = np.isfinite(win).all(axis=0)
    return win[:, complete], idx[complete]


class EqualWeight(Strategy):
    name = "equal_weight"

    def decide(self, hist: History) -> np.ndarray:
        n = hist.returns.shape[1]
        idx = hist.eligible_idx
        if len(idx) == 0:
            return np.zeros(n)
        return embed(np.full(len(idx), 1.0 / len(idx)), idx, n)


class InverseVol(Strategy):
    """Weights proportional to 1 / trailing volatility."""

    def __init__(self, lookback: int = 63) -> None:
        self.lookback = lookback
        self.name = f"inverse_vol_{lookback}"

    def decide(self, hist: History) -> np.ndarray:
        n = hist.returns.shape[1]
        win, idx = _window(hist, self.lookback)
        if len(idx) == 0:
            return EqualWeight().decide(hist)
        vol = win.std(axis=0)
        inv = np.where(vol > 0, 1.0 / np.where(vol > 0, vol, 1.0), 0.0)
        return embed(normalize_long_only(inv), idx, n)


def _lw_cov(window: np.ndarray) -> np.ndarray:
    window = window[np.isfinite(window).all(axis=1)]
    return LedoitWolf().fit(window).covariance_


def _solve(problem: cp.Problem, w: cp.Variable, n: int, label: str) -> np.ndarray:
    try:
        problem.solve()  # cvxpy picks an installed solver (Clarabel/OSQP); no hard-coded ECOS
    except cp.error.SolverError as exc:
        logger.warning(f"{label}: solver error {exc}; falling back to equal weight")
        return np.full(n, 1.0 / n)
    if w.value is None or problem.status not in ("optimal", "optimal_inaccurate"):
        logger.warning(f"{label}: status {problem.status}; falling back to equal weight")
        return np.full(n, 1.0 / n)
    return normalize_long_only(np.asarray(w.value).ravel())


class MinVariance(Strategy):
    """Long-only minimum variance with Ledoit-Wolf covariance."""

    name = "min_variance"

    def __init__(self, lookback: int = 252, max_weight: float = 0.4, name: str | None = None) -> None:
        self.lookback = lookback
        self.max_weight = max_weight
        if name:
            self.name = name

    def decide(self, hist: History) -> np.ndarray:
        n = hist.returns.shape[1]
        if hist.eligible is None:  # Phase 0 behaviour: drop incomplete rows, all names
            window = hist.returns[-self.lookback :]
            window = window[np.isfinite(window).all(axis=1)]
            idx = np.arange(n)
        else:
            window, idx = _window(hist, self.lookback)
        m = len(idx)
        if m == 0:
            return np.zeros(n)
        if len(window) < 60 or m < 2:
            return embed(np.full(m, 1.0 / m), idx, n)
        cap = max(self.max_weight, 1.0 / m)
        sigma = _lw_cov(window)
        w = cp.Variable(m)
        prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(sigma))),
                          [cp.sum(w) == 1, w >= 0, w <= cap])
        return embed(_solve(prob, w, m, self.name), idx, n)


class MarkowitzV1(Strategy):
    """The v1 Markowitz rule, unchanged except for the solver and timing.

    Minimise variance subject to expected return >= the cross-sectional mean
    of historical mean returns, long-only, 40% cap. (v1's docstring called this
    "max Sharpe"; it is not.)
    """

    name = "markowitz_v1"

    def __init__(self, lookback: int = 252, max_weight: float = 0.4) -> None:
        self.lookback = lookback
        self.max_weight = max_weight

    def decide(self, hist: History) -> np.ndarray:
        n = hist.returns.shape[1]
        if hist.eligible is None:
            window = hist.returns[-self.lookback :]
            window = window[np.isfinite(window).all(axis=1)]
            idx = np.arange(n)
        else:
            window, idx = _window(hist, self.lookback)
        m = len(idx)
        if m == 0:
            return np.zeros(n)
        if len(window) < 60 or m < 2:
            return embed(np.full(m, 1.0 / m), idx, n)
        cap = max(self.max_weight, 1.0 / m)
        mu = window.mean(axis=0)
        sigma = _lw_cov(window)
        w = cp.Variable(m)
        cons = [cp.sum(w) == 1, w >= 0, w <= cap, mu @ w >= float(mu.mean())]
        prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(sigma))), cons)
        return embed(_solve(prob, w, m, self.name), idx, n)
