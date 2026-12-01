"""Forecasting panel: point-in-time features and forward targets on decision dates.

A panel samples the curated calendar every ``step`` rows (decision dates).
For decision row *t* and asset *i*:

* **features** come from the versioned registry (``price_basic@v1``,
  ``risk_liquidity@v1``; ``macro@v1`` as market-level columns). Asset
  features are transformed cross-sectionally on date *t* only (rank ->
  Gaussian score among the eligible names), so no statistic spans dates;
  macro features are z-scored with an **expanding** window (rows <= t).
* **targets** follow the timing contract: decide at the close of *t*, trade at
  *t+lag*, earn returns from *t+lag+1*. The *h*-day target is the compounded
  return over rows ``t+lag+1 .. t+lag+h`` minus its cross-sectional mean
  (excess over the equal-weight universe), plus a rank-Gauss version.
* only names **eligible** at *t* (point-in-time universe) enter.

Rows whose target window reaches beyond the data have NaN targets; they can
still be predicted (live use) but never trained or scored.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

from pfo.data.curate import CuratedData
from pfo.features import registry as R

ASSET_SETS = ("price_basic@v1", "risk_liquidity@v1")
MACRO_SET = "macro@v1"
DECAY_HORIZONS = (1, 5, 10, 21, 42, 63)


def rank_gauss(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Cross-sectional rank -> standard normal score, NaN-aware, along ``axis``."""
    x = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    ranks = rankdata(x, axis=-1, nan_policy="omit")
    n = np.isfinite(x).sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = ndtri((ranks - 0.5) / n)
    out = np.where(np.isfinite(x) & (n >= 2), out, np.nan)
    return np.moveaxis(out, -1, axis)


def forward_excess(returns: np.ndarray, rows: np.ndarray, h: int, lag: int,
                   eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(raw forward return, excess over the eligible cross-sectional mean), shape (D, N)."""
    log_r = np.log1p(np.where(np.isfinite(returns), returns, np.nan))
    csum = np.vstack([np.zeros((1, returns.shape[1])), np.nancumsum(np.nan_to_num(log_r, nan=0.0), axis=0)])
    valid = np.isfinite(log_r).astype(float)
    vsum = np.vstack([np.zeros((1, returns.shape[1])), np.cumsum(valid, axis=0)])
    t0 = rows + lag + 1
    t1 = rows + lag + h  # inclusive
    n_rows = returns.shape[0]
    raw = np.full((len(rows), returns.shape[1]), np.nan)
    ok = t1 < n_rows
    a, b = t0[ok], t1[ok] + 1
    seg = csum[b] - csum[a]
    count = vsum[b] - vsum[a]
    seg = np.where(count >= max(1, int(0.8 * h)), seg, np.nan)  # need most of the window priced
    raw[ok] = np.expm1(seg)
    raw = np.where(eligible, raw, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # dates whose window is beyond the data: all NaN
        mean = np.nanmean(raw, axis=1, keepdims=True)
    excess = raw - mean
    return raw, excess


@dataclass
class SignalPanel:
    universe: str
    dates: pd.DatetimeIndex  # decision dates
    rows: np.ndarray  # calendar row of each decision date
    tickers: list[str]
    feature_names: list[str]
    X: np.ndarray  # (D, N, F); NaN where not eligible
    eligible: np.ndarray  # (D, N) bool
    horizons: tuple[int, ...]
    lag: int
    step: int
    y: dict[int, np.ndarray] = field(default_factory=dict)  # excess returns (D, N)
    y_rank: dict[int, np.ndarray] = field(default_factory=dict)  # rank-Gauss of excess
    y_raw: dict[int, np.ndarray] = field(default_factory=dict)
    decay: dict[int, np.ndarray] = field(default_factory=dict)  # excess returns for IC decay
    vol: np.ndarray | None = None  # (D, N) trailing daily volatility (for conformal scaling)
    close: pd.DataFrame | None = None  # base-currency closes on the full calendar (sequence models)

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    def purge(self, h: int) -> int:
        """Decision dates whose label windows overlap the next date's (purge = embargo)."""
        return int(np.ceil((h + self.lag) / self.step))

    def samples(self, date_idx: np.ndarray, h: int, target: str = "rank") -> tuple[np.ndarray, np.ndarray]:
        """Flattened (X, y) of eligible names with a finite target on ``date_idx``."""
        yy = (self.y_rank if target == "rank" else self.y)[h][date_idx]
        xx = self.X[date_idx]
        ok = self.eligible[date_idx] & np.isfinite(yy)
        return xx[ok], yy[ok]


def build_panel(
    data: CuratedData,
    raw_dir: Path = Path("data/raw"),
    *,
    horizons: tuple[int, ...] = (5, 21),
    step: int = 5,
    lag: int = 1,
    start_row: int | None = None,
    features_root: Path | None = None,
    with_macro: bool = True,
) -> SignalPanel:
    ctx = R.FeatureContext(data, raw_dir)

    def load(key: str) -> pd.DataFrame:
        return R.materialize(key, ctx, features_root) if features_root else R.compute(key, ctx)

    tickers = data.tickers
    asset_frames = [load(k) for k in ASSET_SETS]
    names: list[str] = []
    blocks: list[np.ndarray] = []
    for df in asset_frames:
        feats = list(dict.fromkeys(df.columns.get_level_values(0)))
        names += feats
        blocks.append(R.asset_tensor(df, tickers, feats))
    Xa = np.concatenate(blocks, axis=-1)  # (T, N, Fa)

    start = data.first_investable() if start_row is None else start_row
    rows = np.arange(start, len(data.dates), step)
    elig = data.eligible.to_numpy(bool)[rows]
    Xa = Xa[rows]
    Xa = np.where(elig[:, :, None], Xa, np.nan)
    Xa = rank_gauss(Xa, axis=1)  # cross-section of each date, per feature
    Xa = np.where(np.isfinite(Xa), Xa, 0.0)  # missing feature for an eligible name -> neutral score
    Xa = np.where(elig[:, :, None], Xa, np.nan)
    X = Xa

    if with_macro:
        try:
            macro = load(MACRO_SET)
        except FileNotFoundError:
            macro = None
        if macro is not None and macro.shape[1]:
            m = macro.ffill()
            mu = m.expanding(min_periods=63).mean()
            sd = m.expanding(min_periods=63).std()
            z = ((m - mu) / sd).clip(-5, 5).fillna(0.0).to_numpy(float)[rows]  # (D, Fm), rows <= t only
            Xm = np.repeat(z[:, None, :], len(tickers), axis=1)
            Xm = np.where(elig[:, :, None], Xm, np.nan)
            X = np.concatenate([X, Xm], axis=-1)
            names += [f"macro_{c}" for c in macro.columns]

    rets = data.returns.to_numpy(float)
    panel = SignalPanel(universe=data.name, dates=data.dates[rows], rows=rows, tickers=tickers,
                        feature_names=names, X=X, eligible=elig, horizons=tuple(horizons), lag=lag, step=step,
                        close=data.close)
    for h in sorted(set(horizons) | set(DECAY_HORIZONS)):
        raw, ex = forward_excess(rets, rows, h, lag, elig)
        panel.decay[h] = ex
        if h in horizons:
            panel.y[h], panel.y_raw[h] = ex, raw
            panel.y_rank[h] = rank_gauss(ex, axis=1)
    panel.vol = data.vol.reindex(columns=tickers).to_numpy(float)[rows]
    return panel
