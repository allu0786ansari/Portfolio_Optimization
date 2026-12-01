"""Backtest-overfitting statistics: PSR, DSR, PBO (CSCV) and Hansen's SPA.

References
----------
* Bailey & Lopez de Prado (2012) "The Sharpe ratio efficient frontier" (PSR).
* Bailey & Lopez de Prado (2014) "The deflated Sharpe ratio" (DSR).
* Bailey, Borwein, Lopez de Prado & Zhu (2017) "The probability of backtest
  overfitting" (PBO via combinatorially symmetric cross-validation).
* Hansen (2005) "A test for superior predictive ability" (SPA), with the
  stationary bootstrap of Politis & Romano (1994).

Sharpe ratios inside these formulas are **per period** (daily), not annualised.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from scipy import stats as st

EULER_GAMMA = 0.5772156649015329


def _arr(r: object) -> np.ndarray:
    x = np.asarray(r, dtype=float)
    return x[np.isfinite(x)]


def sharpe_per_period(r: object) -> float:
    x = _arr(r)
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


def probabilistic_sharpe_ratio(r: object, sr_benchmark: float = 0.0) -> float:
    """P(true SR > sr_benchmark) given the observed SR, skewness and kurtosis (per-period SRs)."""
    x = _arr(r)
    n = len(x)
    if n < 3:
        return float("nan")
    sr = sharpe_per_period(x)
    g3 = float(st.skew(x))
    g4 = float(st.kurtosis(x, fisher=False))
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    if denom <= 0:
        return float("nan")
    return float(st.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / np.sqrt(denom)))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """E[max SR] of ``n_trials`` independent zero-skill strategies with SR variance ``var_sr``."""
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    z1 = st.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = st.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(r: object, trial_sharpes: object, n_trials: int | None = None) -> dict:
    """PSR against the SR expected from the best of ``n_trials`` unskilled trials.

    ``trial_sharpes``: per-period Sharpe ratios of all configurations tried
    (their variance estimates the dispersion of SRs under no skill).
    """
    trials = _arr(trial_sharpes)
    n = n_trials or len(trials)
    sr0 = expected_max_sharpe(n, float(trials.var(ddof=1)) if len(trials) > 1 else 0.0)
    return {"dsr": probabilistic_sharpe_ratio(r, sr0), "sr0_per_period": sr0, "n_trials": n,
            "sr_per_period": sharpe_per_period(r)}


def pbo_cscv(returns: np.ndarray, n_splits: int = 16, max_combinations: int | None = None,
             seed: int = 0) -> dict:
    """Probability of backtest overfitting via CSCV.

    ``returns``: (T, S) matrix of S strategy configurations. The rows are cut
    into ``n_splits`` (even) blocks; for each half/half combination the best
    in-sample configuration's out-of-sample relative rank ``w`` gives a logit
    ``log(w / (1 - w))``. PBO = share of logits <= 0 (the IS winner is below
    the OOS median).
    """
    m = np.asarray(returns, dtype=float)
    t, s = m.shape
    if n_splits % 2 or n_splits < 2:
        raise ValueError("n_splits must be even")
    if s < 2:
        raise ValueError("need at least two configurations")
    blocks = np.array_split(np.arange(t), n_splits)
    combos = list(combinations(range(n_splits), n_splits // 2))
    if max_combinations and len(combos) > max_combinations:
        rng = np.random.default_rng(seed)
        combos = [combos[i] for i in rng.choice(len(combos), max_combinations, replace=False)]

    def sr(rows: np.ndarray) -> np.ndarray:
        x = m[rows]
        sd = x.std(axis=0, ddof=1)
        return np.where(sd > 0, x.mean(axis=0) / np.where(sd > 0, sd, 1.0), 0.0)

    logits, is_best, oos_of_best = [], [], []
    for c in combos:
        is_rows = np.concatenate([blocks[i] for i in c])
        oos_rows = np.concatenate([blocks[i] for i in range(n_splits) if i not in c])
        is_sr, oos_sr = sr(is_rows), sr(oos_rows)
        best = int(np.argmax(is_sr))
        rank = st.rankdata(oos_sr)[best]  # 1..S
        w = rank / (s + 1.0)
        logits.append(np.log(w / (1.0 - w)))
        is_best.append(is_sr[best])
        oos_of_best.append(oos_sr[best])
    lg = np.array(logits)
    slope = float(np.polyfit(is_best, oos_of_best, 1)[0]) if len(set(is_best)) > 1 else float("nan")
    return {
        "pbo": float((lg <= 0).mean()), "n_combinations": len(combos),
        "n_possible": comb(n_splits, n_splits // 2), "logit_median": float(np.median(lg)),
        "degradation_slope": slope,
        "prob_oos_loss": float((np.array(oos_of_best) < 0).mean()),
    }


def _stationary_bootstrap(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / mean_block
    idx = np.empty((n_boot, n), dtype=int)
    idx[:, 0] = rng.integers(0, n, n_boot)
    starts = rng.random((n_boot, n)) < p
    fresh = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(starts[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def hansen_spa(diffs: np.ndarray, n_boot: int = 1000, mean_block: float = 10.0, seed: int = 0) -> dict:
    """Hansen's SPA test of H0: no strategy beats the benchmark.

    ``diffs``: (T, K) performance differentials ``r_k - r_benchmark`` (higher
    is better). Returns the lower / consistent / upper p-values; reject H0
    (some strategy is genuinely better) when ``p_consistent`` is small.
    """
    d = np.asarray(diffs, dtype=float)
    if d.ndim == 1:
        d = d[:, None]
    n, _ = d.shape
    rng = np.random.default_rng(seed)
    idx = _stationary_bootstrap(n, n_boot, mean_block, rng)
    dbar = d.mean(axis=0)
    boot_means = d[idx].mean(axis=1)  # (B, K)
    omega = np.sqrt(n) * boot_means.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, np.inf)
    t_obs = max(float(np.max(np.sqrt(n) * dbar / omega)), 0.0)
    thresh = -np.sqrt(2.0 * np.log(np.log(n))) if n > 15 else -np.inf
    mu_c = np.where(np.sqrt(n) * dbar / omega >= thresh, dbar, 0.0)
    mu_l = np.maximum(dbar, 0.0)
    mu_u = dbar
    out = {"stat": t_obs, "n": n, "k": int(d.shape[1]), "best": int(np.argmax(dbar))}
    for name, mu in (("p_lower", mu_l), ("p_consistent", mu_c), ("p_upper", mu_u)):
        z = np.sqrt(n) * (boot_means - mu) / omega
        t_star = np.maximum(z.max(axis=1), 0.0)
        out[name] = float((t_star > t_obs).mean())
    return out
