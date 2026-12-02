"""Drift monitors (proposal section 13.2).

* data drift: PSI and KS of key features (pooled over names, 63-session window) vs the training
  reference (3 years). Features are scale-free where raw levels trend (traded value relative to its own
  year); market-wide regime changes (a volatility spike) legitimately show up as drift - the alert is a
  ticket, not a page;
* prediction drift: rolling 21-day rank IC of the registered forecast vs realised returns;
* performance drift: rolling 63-day Sharpe of the paper portfolio vs the 5th percentile of
  the same statistic in the backtest of the deployed strategy.

All inputs are point-in-time: a feature on day t uses rows <= t, a realised 21-day
return is scored only once it has happened.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

CURRENT_WINDOW = 63
REFERENCE_YEARS = 3
KEY_FEATURES = ("ret_21", "vol_63", "mom_252_21", "rel_volume", "spread", "dispersion_21")


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index with reference deciles."""
    ref = np.asarray(reference, float)
    cur = np.asarray(current, float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < bins or len(cur) < bins:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + eps
    q = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def feature_panels(d: object) -> dict[str, pd.DataFrame]:
    """Daily (T, N) panels of the key features, each using rows <= t only."""
    close = d.close  # type: ignore[attr-defined]
    r = close.pct_change(fill_method=None)
    out = {
        "ret_21": close / close.shift(21) - 1,
        "vol_63": r.rolling(63, min_periods=40).std() * np.sqrt(252),
        "mom_252_21": close.shift(21) / close.shift(252) - 1,
        # traded value relative to its own trailing year (scale-free: raw ADV trends with prices and inflation)
        "rel_volume": np.log(d.adv.reindex_like(close).clip(lower=1.0)  # type: ignore[attr-defined]
                             / d.adv.reindex_like(close).clip(lower=1.0).rolling(252, min_periods=126).mean()),  # type: ignore[attr-defined]
        "spread": d.spread.reindex_like(close),  # type: ignore[attr-defined]
    }
    disp = r.rolling(21, min_periods=15).std()
    out["dispersion_21"] = disp
    return out


def data_drift(panels: dict[str, pd.DataFrame], ref_rows: slice, cur_rows: slice | np.ndarray,
               threshold: float = 0.25, current: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """PSI / KS per key feature; ``current`` (default: ``panels``) supplies the current window's values."""
    rows = []
    for k in KEY_FEATURES:
        p = panels[k]
        ref = p.iloc[ref_rows].to_numpy(float).ravel()
        cur = (current or panels)[k].iloc[cur_rows].to_numpy(float).ravel()
        ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
        ks = st.ks_2samp(ref, cur) if len(ref) > 10 and len(cur) > 10 else None
        v = psi(ref, cur)
        rows.append({"feature": k, "psi": v, "ks": float(ks.statistic) if ks else np.nan,
                     "ks_p": float(ks.pvalue) if ks else np.nan, "drift": bool(v > threshold)})
    return pd.DataFrame(rows)


def forecast_ic(close: pd.DataFrame, horizon: int = 21) -> pd.Series:
    """Daily rank IC of the registered forecast (12-1 momentum) vs the realised forward return.

    The value dated t is the IC of the forecast made at t - horizon, scored at t (known at t).
    """
    fc = close.shift(21) / close.shift(252) - 1
    fwd = close / close.shift(horizon) - 1  # realised over (t - h, t]
    f0 = fc.shift(horizon)
    ic = [st.spearmanr(a, b, nan_policy="omit").statistic if (np.isfinite(a) & np.isfinite(b)).sum() >= 5 else np.nan
          for a, b in zip(f0.to_numpy(float), fwd.to_numpy(float), strict=True)]
    return pd.Series(ic, index=close.index, dtype=float)


def ic_negative_weeks(ic: pd.Series, t: int, max_weeks: int = 12) -> int:
    """Consecutive weekly checks (every 5 sessions, ending at row t) with a negative 21-day mean IC."""
    n = 0
    for k in range(max_weeks):
        tt = t - 5 * k
        m = float(ic.iloc[max(0, tt - 20): tt + 1].mean()) if tt >= 0 else np.nan
        if not m < 0:
            break
        n += 1
    return n


def rolling_sharpe(r: pd.Series, window: int = 63) -> pd.Series:
    m = r.rolling(window, min_periods=window).mean()
    s = r.rolling(window, min_periods=window).std()
    return (m / s * np.sqrt(252)).replace([np.inf, -np.inf], np.nan)


def sharpe_floor(backtest_returns: pd.Series, window: int = 63, pct: float = 5.0) -> float:
    """The pct-th percentile of the rolling Sharpe of the deployed strategy in its backtest."""
    return float(np.nanpercentile(rolling_sharpe(backtest_returns.dropna(), window), pct))
