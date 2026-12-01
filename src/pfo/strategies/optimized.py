"""Phase 3 strategies: optimisers fed with point-in-time signals and risk estimates.

Each strategy works on the names that are eligible at *t* and have a complete
``lookback`` window. Risk: Ledoit-Wolf covariance of daily returns scaled to
the 21-session holding period (Phase 2: shrinkage beats the sample matrix).
Expected returns and their uncertainty come from ``History.context`` (the
walk-forward ``SignalBook``: ``mu`` = expected 21-day excess return,
``width`` = half-width of its 80 % conformal interval); before signals exist
``mu`` is zero, i.e. the optimisers reduce to their risk-only form.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf

from pfo.optimizers import convex as C
from pfo.optimizers.hrp import hrp_weights
from pfo.strategies.base import History, Strategy, embed

HOLD = 21


def _universe(hist: History, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    idx = hist.eligible_idx
    win = hist.returns[-lookback:][:, idx]
    ok = np.isfinite(win).all(axis=0)
    return win[:, ok], idx[ok]


def _cov(win: np.ndarray) -> np.ndarray:
    return LedoitWolf().fit(win).covariance_ * HOLD


def _signals(hist: History, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ctx = hist.context or {}
    mu = ctx.get("mu")
    width = ctx.get("width")
    m = np.zeros(len(idx)) if mu is None else np.nan_to_num(np.asarray(mu)[idx], nan=0.0)
    w = np.full(len(idx), np.nan) if width is None else np.asarray(width)[idx]
    if not np.isfinite(w).any():
        w = np.full(len(idx), 0.1)
    w = np.where(np.isfinite(w), w, np.nanmedian(w))
    return m, w


class _Optimised(Strategy):
    lookback = 252
    bounds = C.Bounds(0.15)
    kappa = 0.001  # 10 bps per unit of one-way turnover, as a penalty against churning

    def decide(self, hist: History) -> np.ndarray:
        n = hist.returns.shape[1]
        win, idx = _universe(hist, self.lookback)
        if len(idx) < 2:
            return embed(np.full(len(idx), 1.0 / max(len(idx), 1)), idx, n) if len(idx) else np.zeros(n)
        w0 = hist.prev_weights[idx]
        if w0.sum() > 0:
            w0 = w0 / w0.sum()
        return embed(self.solve(win, idx, hist, w0), idx, n)

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RiskParity(_Optimised):
    name = "risk_parity"

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        return C.risk_parity(_cov(win))


class HRP(_Optimised):
    name = "hrp"

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        return hrp_weights(_cov(win))


class MeanVariance(_Optimised):
    def __init__(self, gamma: float = 5.0, name: str | None = None) -> None:
        self.gamma = gamma
        self.name = name or f"mvo_g{gamma:g}"

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        mu, _ = _signals(hist, idx)
        return C.mean_variance(mu, _cov(win), self.gamma, w0, self.kappa, self.bounds)


class RobustMV(_Optimised):
    def __init__(self, gamma: float = 5.0, delta: float = 1.0) -> None:
        self.gamma, self.delta = gamma, delta
        self.name = f"robust_mvo_g{gamma:g}_d{delta:g}"

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        mu, width = _signals(hist, idx)
        return C.robust_mv(mu, _cov(win), width, self.gamma, self.delta, w0, self.kappa, self.bounds)


class CVaR(_Optimised):
    lookback = 504

    def __init__(self, lam: float = 2.0, alpha: float = 0.95) -> None:
        self.lam, self.alpha = lam, alpha
        self.name = f"cvar_l{lam:g}"

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        mu, _ = _signals(hist, idx)
        logr = np.log1p(win)
        csum = np.vstack([np.zeros((1, win.shape[1])), np.cumsum(logr, axis=0)])
        scen = np.expm1(csum[HOLD:] - csum[:-HOLD])[::2]  # overlapping 21-day windows, every 2nd day
        scen = scen - scen.mean(axis=1, keepdims=True)  # excess over the universe, like mu
        return C.cvar(mu, scen, self.lam, self.alpha, w0, self.kappa, self.bounds)


class BlackLitterman(_Optimised):
    def __init__(self, gamma: float = 5.0, tau: float = 0.05) -> None:
        self.gamma, self.tau = gamma, tau
        self.name = f"black_litterman_g{gamma:g}"

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        mu, width = _signals(hist, idx)
        sigma = _cov(win)
        # view variance from the 80 % interval half-width: sd = width / 1.28
        has_views = (hist.context or {}).get("mu") is not None
        views = mu if has_views else np.full(len(idx), np.nan)
        mu_bl = C.black_litterman_mu(sigma, np.full(len(idx), 1.0 / len(idx)), views, (width / 1.2816) ** 2, self.tau)
        return C.mean_variance(mu_bl, sigma, self.gamma, w0, self.kappa, self.bounds, label="black_litterman")


class CardinalityMV(_Optimised):
    def __init__(self, k: int = 10, gamma: float = 5.0, time_limit: float = 20.0) -> None:
        self.k, self.gamma, self.time_limit = k, gamma, time_limit
        self.name = f"miqp_k{k}"
        self.statuses: list[str] = []

    def solve(self, win: np.ndarray, idx: np.ndarray, hist: History, w0: np.ndarray) -> np.ndarray:
        mu, _ = _signals(hist, idx)
        res = C.cardinality_mv(mu, _cov(win), self.k, self.gamma, w0, self.kappa, time_limit=self.time_limit)
        self.statuses.append(res.status)
        return res.weights
