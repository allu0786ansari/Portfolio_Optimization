"""Conformal prediction intervals for forecast excess returns (time-ordered, point-in-time).

A cross-sectional score is not a return, so each date first maps scores to
return units: ``y_hat = beta_d * z`` with ``z`` the rank-Gauss score and
``beta_d`` the through-origin regression slope of realised excess returns on
``z`` over the calibration window. Residuals are scaled by each name's
volatility, ``sigma_i ** kappa_d * sqrt(h)``, so interval widths differ across
names:

    interval_i = y_hat_i +- q_d * sigma_i ** kappa_d * sqrt(h)

``kappa_d`` (0..1) is the slope of log|residual| on log(sigma) in the
calibration window: 1 = residuals proportional to volatility, 0 = the same
width for every name. Estimating it keeps coverage similar across low- and
high-volatility names (plain vol-scaling over-covers volatile names).

``q_d`` is the finite-sample ``(1 - alpha)`` quantile of the scaled absolute
residuals of the calibration window - only dates whose targets were realised
by date *d* (``d - purge`` and earlier). **Adaptive conformal inference**
(Gibbs & Candes, 2021) additionally moves the working miscoverage level
``alpha_d`` after each realised date to keep long-run coverage at target
under distribution shift.

Widths are the input to robust optimisation (proposal section 8.3) and to
Black-Litterman view confidence in Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pfo.signals.panel import rank_gauss


@dataclass
class ConformalResult:
    alpha: float
    adaptive: bool
    lower: np.ndarray  # (D, N)
    upper: np.ndarray
    point: np.ndarray
    coverage: float
    mean_width: float
    coverage_by_vol_tercile: list[float]
    n_scored: int

    def summary(self) -> dict:
        return {"target_coverage": 1 - self.alpha, "adaptive": self.adaptive, "coverage": self.coverage,
                "mean_width": self.mean_width, "coverage_by_vol_tercile": self.coverage_by_vol_tercile,
                "n_scored": self.n_scored}


def conformal_intervals(score: np.ndarray, y: np.ndarray, vol: np.ndarray, h: int, purge: int,
                        alpha: float = 0.1, window: int = 104, min_cal: int = 26, adaptive: bool = False,
                        gamma: float = 0.01) -> ConformalResult:
    z = rank_gauss(score, axis=1)
    sig = np.where(np.isfinite(vol) & (vol > 0), vol, np.nan)
    root_h = np.sqrt(h)
    n_d, n = z.shape
    lower = np.full((n_d, n), np.nan)
    upper = np.full((n_d, n), np.nan)
    point = np.full((n_d, n), np.nan)
    alpha_t = alpha
    miss_by_date = np.full(n_d, np.nan)
    for d in range(n_d):
        known = d - purge  # last date whose target is realised at d
        if adaptive and known >= 0 and np.isfinite(miss_by_date[known]):
            alpha_t = float(np.clip(alpha_t + gamma * (alpha - miss_by_date[known]), 0.001, 0.5))
        lo = max(0, known - window + 1)
        if known - lo + 1 < min_cal:
            continue
        zc, yc, vc = z[lo:known + 1], y[lo:known + 1], sig[lo:known + 1]
        ok = np.isfinite(zc) & np.isfinite(yc) & np.isfinite(vc)
        if ok.sum() < 50:
            continue
        beta = float((zc[ok] * yc[ok]).sum() / max((zc[ok] ** 2).sum(), 1e-12))
        raw = np.abs(yc[ok] - beta * zc[ok])
        lv = np.log(vc[ok])
        kappa = float(np.clip(np.polyfit(lv, np.log(raw + 1e-8), 1)[0], 0.0, 1.0)) if lv.std() > 1e-6 else 1.0
        resid = raw / (vc[ok] ** kappa * root_h)
        m = len(resid)
        level = min(1.0, np.ceil((m + 1) * (1 - alpha_t)) / m)
        q = float(np.quantile(resid, level, method="higher"))
        scale_d = sig[d] ** kappa * root_h
        point[d] = beta * z[d]
        lower[d] = point[d] - q * scale_d
        upper[d] = point[d] + q * scale_d
        if np.isfinite(y[d]).any():
            okd = np.isfinite(y[d]) & np.isfinite(lower[d])
            if okd.any():
                miss_by_date[d] = float(((y[d] < lower[d]) | (y[d] > upper[d]))[okd].mean())
    scored = np.isfinite(y) & np.isfinite(lower)
    inside = (y >= lower) & (y <= upper) & scored
    cov = float(inside.sum() / max(int(scored.sum()), 1))
    width = float(np.nanmean(np.where(scored, upper - lower, np.nan))) if scored.any() else float("nan")
    terc = []
    v = np.where(scored, vol, np.nan)
    if scored.any():
        cuts = np.nanquantile(v, [1 / 3, 2 / 3])
        bins = [v <= cuts[0], (v > cuts[0]) & (v <= cuts[1]), v > cuts[1]]
        for b in bins:
            sel = scored & b
            terc.append(float(inside[sel].sum() / max(int(sel.sum()), 1)))
    return ConformalResult(alpha, adaptive, lower, upper, point, cov, width, terc, int(scored.sum()))
