"""Return scenarios for CVaR optimisation and stress tests (Phase 3 consumers).

* ``historical``       - the last ``n`` daily return vectors (rows <= t);
* ``block_bootstrap``  - stationary-bootstrap resamples of whole cross-sections
                         (keeps cross-asset dependence and volatility clustering),
                         aggregated to ``horizon``-day scenario returns;
* ``STRESS_WINDOWS``   - named historical episodes replayed on any portfolio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "taper_tantrum_2013": ("2013-05-22", "2013-08-28"),
    "china_deval_2015": ("2015-08-10", "2015-08-25"),
    "covid_crash_2020": ("2020-02-19", "2020-03-23"),
    "rate_shock_2022": ("2022-01-03", "2022-10-12"),
}


def historical(returns: np.ndarray, t: int, n: int = 500) -> np.ndarray:
    """Daily return vectors of rows ``t-n+1 .. t`` (complete rows only)."""
    w = returns[max(0, t - n + 1):t + 1]
    return w[np.isfinite(w).all(axis=1)]


def block_bootstrap(returns: np.ndarray, n_scenarios: int = 2000, horizon: int = 21, mean_block: float = 10.0,
                    seed: int = 0) -> np.ndarray:
    """(n_scenarios, N) compounded ``horizon``-day returns from a stationary bootstrap of daily rows."""
    x = returns[np.isfinite(returns).all(axis=1)]
    n = len(x)
    if n < 2 * horizon:
        raise ValueError("not enough complete rows for bootstrapping")
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    idx = np.empty((n_scenarios, horizon), dtype=int)
    idx[:, 0] = rng.integers(0, n, n_scenarios)
    jump = rng.random((n_scenarios, horizon)) < p
    fresh = rng.integers(0, n, (n_scenarios, horizon))
    for t in range(1, horizon):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return np.expm1(np.log1p(x[idx]).sum(axis=1))


def stress_test(weights: pd.Series, returns: pd.DataFrame, windows: dict[str, tuple[str, str]] | None = None
                ) -> dict[str, dict[str, float]]:
    """Buy-and-hold return and max drawdown of ``weights`` over each stress window (missing names -> cash)."""
    out = {}
    for name, (a, b) in (windows or STRESS_WINDOWS).items():
        r = returns.loc[a:b]
        if len(r) < 3:
            continue
        w = weights.reindex(r.columns).fillna(0.0)
        growth = (1 + r.fillna(0.0)).cumprod()
        value = growth.to_numpy() @ w.to_numpy() + (1 - w.sum())
        dd = value / np.maximum.accumulate(np.r_[1.0, value])[1:] - 1
        out[name] = {"return": float(value[-1] - 1), "max_drawdown": float(dd.min()), "days": len(r)}
    return out
