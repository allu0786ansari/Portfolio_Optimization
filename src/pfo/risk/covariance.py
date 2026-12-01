"""Covariance estimators and their out-of-sample selection.

Estimators (each maps a (T, N) window of daily returns to an N x N matrix):

* ``sample``      - unbiased sample covariance (reference; ill-conditioned when N ~ T);
* ``ledoit_wolf`` - linear shrinkage to a scaled identity (Ledoit & Wolf 2004);
* ``nonlinear``   - analytical non-linear shrinkage of the eigenvalues
                    (Ledoit & Wolf 2020, "Analytical nonlinear shrinkage of
                    large-dimensional covariance matrices", Ann. Statist.);
* ``pca_factor``  - statistical factor model: top-k principal components plus a
                    diagonal specific risk;
* ``ewma``        - exponentially weighted (RiskMetrics-style, half-life in days).

Selection (proposal section 7.2): on each rebalance date every estimator
builds the **global minimum-variance** portfolio of the eligible names; its
realised variance over the next ``horizon`` days is the estimator's
out-of-sample loss. ``select`` picks, at each date, the estimator with the
lowest mean loss over the previous ``memory`` *realised* dates - a
point-in-time choice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

Estimator = Callable[[np.ndarray], np.ndarray]


def sample_cov(x: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.cov(x, rowvar=False))


def ledoit_wolf_cov(x: np.ndarray) -> np.ndarray:
    return LedoitWolf().fit(x).covariance_


def nonlinear_shrinkage_cov(x: np.ndarray) -> np.ndarray:
    """Analytical non-linear shrinkage (Ledoit & Wolf 2020), demeaned data, n > p and n <= p cases."""
    x = x - x.mean(axis=0)
    n, p = x.shape
    n = n - 1  # one degree of freedom used by demeaning
    s = x.T @ x / n
    lam, u = np.linalg.eigh(s)
    lam = np.clip(lam, 0.0, None)
    lam_pos = lam[max(0, p - n):]
    m = len(lam_pos)
    h = n ** (-1.0 / 3.0)
    big_l = np.tile(lam_pos[:, None], (1, m))
    big_h = h * big_l.T
    xx = (big_l - big_l.T) / big_h
    ftilde = (3 / 4 / np.sqrt(5)) * np.mean(np.maximum(1 - xx**2 / 5, 0) / big_h, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hf = (-3 / 10 / np.pi) * xx + (3 / 4 / np.sqrt(5) / np.pi) * (1 - xx**2 / 5) * np.log(
            np.abs((np.sqrt(5) - xx) / (np.sqrt(5) + xx)))
    edge = np.abs(xx) == np.sqrt(5)
    hf[edge] = ((-3 / 10 / np.pi) * xx)[edge]
    hftilde = np.mean(hf / big_h, axis=1)
    c = p / n
    if p <= n:
        dtilde = lam_pos / ((np.pi * c * lam_pos * ftilde) ** 2 + (1 - c - np.pi * c * lam_pos * hftilde) ** 2)
    else:
        hftilde0 = (1 / np.pi) * (3 / 10 / h**2 + 3 / 4 / np.sqrt(5) / h * (1 - 1 / 5 / h**2)
                                  * np.log((1 + np.sqrt(5) * h) / (1 - np.sqrt(5) * h))) * np.mean(1 / lam_pos)
        dtilde0 = 1 / (np.pi * (p - n) / n * hftilde0)
        dtilde1 = lam_pos / (np.pi**2 * lam_pos**2 * (ftilde**2 + hftilde**2))
        dtilde = np.concatenate([np.full(p - n, dtilde0), dtilde1])
    return (u * dtilde) @ u.T


def pca_factor_cov(x: np.ndarray, k: int = 3) -> np.ndarray:
    xc = x - x.mean(axis=0)
    s = np.cov(xc, rowvar=False)
    vals, vecs = np.linalg.eigh(s)
    k = min(k, len(vals) - 1)
    top = vecs[:, -k:] * np.sqrt(np.clip(vals[-k:], 0, None))
    common = top @ top.T
    spec = np.clip(np.diag(s) - np.diag(common), 1e-10, None)
    return common + np.diag(spec)


def ewma_cov(x: np.ndarray, halflife: float = 63.0) -> np.ndarray:
    t = len(x)
    w = 0.5 ** (np.arange(t)[::-1] / halflife)
    w /= w.sum()
    mu = w @ x
    xc = x - mu
    return (xc * w[:, None]).T @ xc / (1 - (w**2).sum())


ESTIMATORS: dict[str, Estimator] = {
    "sample": sample_cov,
    "ledoit_wolf": ledoit_wolf_cov,
    "nonlinear": nonlinear_shrinkage_cov,
    "pca_factor_3": pca_factor_cov,
    "ewma_63": ewma_cov,
}


def gmv_weights(sigma: np.ndarray) -> np.ndarray:
    """Global minimum-variance weights (fully invested, shorts allowed)."""
    ones = np.ones(len(sigma))
    try:
        x = np.linalg.solve(sigma + 1e-10 * np.eye(len(sigma)), ones)
    except np.linalg.LinAlgError:
        x = np.linalg.lstsq(sigma, ones, rcond=None)[0]
    return x / x.sum()


@dataclass
class CovarianceEvaluation:
    losses: pd.DataFrame  # dates x estimators: realised annualised GMV volatility
    selected: pd.Series  # PIT-selected estimator per date
    selected_loss: pd.Series

    def summary(self) -> dict:
        out = {name: float(self.losses[name].mean()) for name in self.losses.columns}
        out["selected"] = float(self.selected_loss.mean())
        out["selection_counts"] = self.selected.value_counts().to_dict()
        return out


def evaluate_estimators(returns: pd.DataFrame, eligible: pd.DataFrame, rows: list[int], lookback: int = 252,
                        horizon: int = 21, estimators: dict[str, Estimator] | None = None,
                        memory: int = 12) -> CovarianceEvaluation:
    est = estimators or ESTIMATORS
    r = returns.to_numpy(float)
    el = eligible.reindex_like(returns).fillna(False).to_numpy(bool)
    records = []
    for t in rows:
        if t - lookback + 1 < 0 or t + horizon >= len(r):
            continue
        win = r[t - lookback + 1:t + 1]
        names = np.flatnonzero(el[t] & np.isfinite(win).all(axis=0) & np.isfinite(r[t + 1:t + 1 + horizon]).all(axis=0))
        if len(names) < 5:
            continue
        w_in, fut = win[:, names], r[t + 1:t + 1 + horizon][:, names]
        row = {"date": returns.index[t]}
        for name, f in est.items():
            w = gmv_weights(f(w_in))
            row[name] = float(np.std(fut @ w, ddof=1) * np.sqrt(252))
        records.append(row)
    losses = pd.DataFrame(records).set_index("date")
    chosen, chosen_loss = [], []
    default = "ledoit_wolf" if "ledoit_wolf" in losses else losses.columns[0]
    for k in range(len(losses)):
        # losses of date j are realised horizon days later: at date k only dates <= k - 1 - ceil(h/step) count,
        # with monthly rebalancing (step ~ horizon) that is the previous date and earlier
        past = losses.iloc[max(0, k - 1 - memory):max(0, k - 1)]
        pick = past.mean().idxmin() if len(past) >= 3 else default
        chosen.append(pick)
        chosen_loss.append(losses.iloc[k][pick])
    return CovarianceEvaluation(losses, pd.Series(chosen, index=losses.index, name="selected"),
                                pd.Series(chosen_loss, index=losses.index, name="selected_loss"))
