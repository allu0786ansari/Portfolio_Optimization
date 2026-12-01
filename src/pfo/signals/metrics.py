"""Forecast-quality metrics: IC, rank IC, hit rate, IC decay, quantile spreads, admission rule.

All metrics are computed **per decision date across assets** (cross-sectional),
then aggregated over dates. Overlapping targets (h > step) make the date
series autocorrelated, so confidence intervals use a stationary bootstrap
with mean block length ``ceil((h + lag) / step) + 1`` dates, and t-statistics
use Newey-West with the same number of lags.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from pfo.backtest.metrics import newey_west_tstat

MIN_NAMES = 5


def _pearson_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(axis=1)
    a0 = np.where(ok, a, 0.0)
    b0 = np.where(ok, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = a0.sum(1) / n
        mb = b0.sum(1) / n
        da = np.where(ok, a0 - ma[:, None], 0.0)
        db = np.where(ok, b0 - mb[:, None], 0.0)
        cov = (da * db).sum(1)
        out = cov / np.sqrt((da**2).sum(1) * (db**2).sum(1))
    return np.where(n >= MIN_NAMES, out, np.nan)


def _rank_rows(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    r = rankdata(np.where(ok, x, np.nan), axis=1, nan_policy="omit")
    return np.where(ok, r, np.nan)


def ic_series(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pearson IC per date (D,)."""
    return _pearson_rows(pred, target)


def rank_ic_series(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Spearman rank IC per date (D,)."""
    ok = np.isfinite(pred) & np.isfinite(target)
    return _pearson_rows(_rank_rows(pred, ok), _rank_rows(target, ok))


def hit_rate_series(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Share of names whose predicted and realised excess return have the same sign, per date."""
    ok = np.isfinite(pred) & np.isfinite(target)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pc = pred - np.nanmean(np.where(ok, pred, np.nan), axis=1, keepdims=True)
    same = (np.sign(pc) == np.sign(target)) & ok
    n = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= MIN_NAMES, same.sum(1) / n, np.nan)


def quantile_spread_series(pred: np.ndarray, target: np.ndarray, q: int = 5) -> np.ndarray:
    """Mean target of the top-quantile minus the bottom-quantile names, per date."""
    out = np.full(pred.shape[0], np.nan)
    for d in range(pred.shape[0]):
        ok = np.isfinite(pred[d]) & np.isfinite(target[d])
        if ok.sum() < 2 * q:
            continue
        p, t = pred[d, ok], target[d, ok]
        order = np.argsort(p, kind="stable")
        k = max(1, len(p) // q)
        out[d] = t[order[-k:]].mean() - t[order[:k]].mean()
    return out


def stationary_bootstrap_mean_ci(x: np.ndarray, mean_block: float, n_boot: int = 2000, level: float = 0.95,
                                 seed: int = 0) -> tuple[float, float, float]:
    """(lower, upper, one-sided p of mean <= 0) by the Politis-Romano stationary bootstrap."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty((n_boot, n), dtype=int)
    idx[:, 0] = rng.integers(0, n, n_boot)
    jump = rng.random((n_boot, n)) < p
    fresh = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    centred = means - means.mean()
    p_val = float((centred >= x.mean()).mean())  # H0: mean <= 0
    return float(lo), float(hi), p_val


@dataclass
class SignalScore:
    name: str
    horizon: int
    n_dates: int
    ic: float
    rank_ic: float
    rank_ic_ci: tuple[float, float]
    rank_ic_p: float
    rank_icir: float  # annualised
    rank_ic_nw_t: float
    hit_rate: float
    spread_q5: float  # mean top-minus-bottom quintile excess return per period
    path_rank_ic: list[float]
    decay: dict[int, float]
    admitted: bool = False

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["rank_ic_ci"] = list(self.rank_ic_ci)
        return d


def score_signal(name: str, pred: np.ndarray, panel_y: np.ndarray, horizon: int, step: int, lag: int,
                 decay_targets: dict[int, np.ndarray] | None = None, path_preds: list[np.ndarray] | None = None,
                 n_boot: int = 2000, seed: int = 0) -> SignalScore:
    ric = rank_ic_series(pred, panel_y)
    ic = ic_series(pred, panel_y)
    block = float(np.ceil((horizon + lag) / step) + 1)
    lo, hi, p = stationary_bootstrap_mean_ci(ric, block, n_boot=n_boot, seed=seed)
    valid = ric[np.isfinite(ric)]
    per_year = 252.0 / step
    icir = float(valid.mean() / valid.std(ddof=1) * np.sqrt(per_year / block)) if len(valid) > 2 and valid.std() > 0 \
        else float("nan")
    nw_t = newey_west_tstat(valid, lags=int(block))[0] if len(valid) > 10 else float("nan")
    decay = {}
    for k, tgt in (decay_targets or {}).items():
        s = rank_ic_series(pred, tgt)
        decay[int(k)] = float(np.nanmean(s)) if np.isfinite(s).any() else float("nan")
    paths = [float(np.nanmean(rank_ic_series(pp, panel_y))) for pp in (path_preds or [])]
    score = SignalScore(
        name=name, horizon=horizon, n_dates=int(np.isfinite(ric).sum()),
        ic=float(np.nanmean(ic)), rank_ic=float(np.nanmean(ric)), rank_ic_ci=(lo, hi), rank_ic_p=p,
        rank_icir=icir, rank_ic_nw_t=float(nw_t), hit_rate=float(np.nanmean(hit_rate_series(pred, panel_y))),
        spread_q5=float(np.nanmean(quantile_spread_series(pred, panel_y))), path_rank_ic=paths, decay=decay,
    )
    score.admitted = admission_rule(score)
    return score


def admission_rule(s: SignalScore) -> bool:
    """Proposal section 7.1: CPCV mean rank IC > 0 with a bootstrap CI excluding zero."""
    point = float(np.mean(s.path_rank_ic)) if s.path_rank_ic else s.rank_ic
    return bool(np.isfinite(point) and point > 0 and np.isfinite(s.rank_ic_ci[0]) and s.rank_ic_ci[0] > 0)


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error across all signals tested)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()
