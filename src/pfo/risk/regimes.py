"""Market regimes with a Gaussian hidden Markov model - point-in-time.

Two pitfalls make most published regime "signals" look better than they are:

1. **Smoothed** state probabilities (forward-backward) use future
   observations. Only **filtered** probabilities P(s_t | x_1..x_t) are
   available at time t; this module only ever returns filtered ones.
2. Parameters fitted on the whole sample leak the future. Here they are
   re-estimated every ``refit_every`` rows on data up to that row only
   (expanding window), and used unchanged until the next refit.

States are ordered by the variance of the first feature (the market return):
state 0 = calm ("risk-on"), last state = turbulent ("risk-off").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class HMMParams:
    pi: np.ndarray  # (K,)
    A: np.ndarray  # (K, K)
    mu: np.ndarray  # (K, F)
    var: np.ndarray  # (K, F) diagonal covariances


def _log_emission(x: np.ndarray, p: HMMParams) -> np.ndarray:
    diff = x[:, None, :] - p.mu[None]
    return -0.5 * (np.log(2 * np.pi * p.var)[None] + diff**2 / p.var[None]).sum(-1)  # (T, K)


def _forward(logb: np.ndarray, p: HMMParams) -> tuple[np.ndarray, np.ndarray]:
    t_len, k = logb.shape
    alpha = np.zeros((t_len, k))
    scale = np.zeros(t_len)
    m = logb.max(axis=1, keepdims=True)
    b = np.exp(logb - m)
    a = p.pi * b[0]
    scale[0] = a.sum()
    alpha[0] = a / scale[0]
    for t in range(1, t_len):
        a = (alpha[t - 1] @ p.A) * b[t]
        scale[t] = a.sum()
        alpha[t] = a / scale[t] if scale[t] > 0 else np.full(k, 1.0 / k)
    return alpha, np.log(np.maximum(scale, 1e-300)) + m[:, 0]


def fit_hmm(x: np.ndarray, k: int = 2, n_iter: int = 100, tol: float = 1e-6, seed: int = 0) -> HMMParams:
    """Baum-Welch for a diagonal Gaussian HMM; initialised by quantiles of |first feature|."""
    t_len, f = x.shape
    rng = np.random.default_rng(seed)
    order = np.argsort(np.abs(x[:, 0] - np.median(x[:, 0])))
    chunks = np.array_split(order, k)
    mu = np.stack([x[c].mean(0) for c in chunks])
    var = np.stack([x[c].var(0) + 1e-8 for c in chunks])
    p = HMMParams(np.full(k, 1.0 / k), np.full((k, k), 0.05 / max(k - 1, 1)) + np.eye(k) * (0.95 - 0.05 / max(k - 1, 1)),
                  mu + 1e-6 * rng.standard_normal(mu.shape), var)
    prev = -np.inf
    for _ in range(n_iter):
        logb = _log_emission(x, p)
        alpha, logc = _forward(logb, p)
        m = logb.max(axis=1, keepdims=True)
        b = np.exp(logb - m)
        c = np.exp(logc - m[:, 0])
        beta = np.ones((t_len, k))
        for t in range(t_len - 2, -1, -1):
            beta[t] = (p.A @ (b[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)
        xi = (alpha[:-1, :, None] * p.A[None] * (b[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
        p.pi = gamma[0] / gamma[0].sum()
        p.A = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
        w = gamma.sum(0)
        p.mu = (gamma.T @ x) / w[:, None]
        p.var = np.maximum((gamma.T @ x**2) / w[:, None] - p.mu**2, 1e-8)
        ll = float(logc.sum())
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    srt = np.argsort(p.var[:, 0])  # calm first
    return HMMParams(p.pi[srt], p.A[np.ix_(srt, srt)], p.mu[srt], p.var[srt])


def filtered_probs(x: np.ndarray, p: HMMParams) -> np.ndarray:
    return _forward(_log_emission(x, p), p)[0]


def walk_forward_regimes(features: pd.DataFrame, k: int = 2, min_train: int = 504,
                         refit_every: int = 252) -> pd.DataFrame:
    """Filtered state probabilities with parameters refitted on expanding windows (rows <= refit row)."""
    x = features.to_numpy(float)
    ok = np.isfinite(x).all(axis=1)
    first = int(np.argmax(ok))
    out = np.full((len(x), k), np.nan)
    params_log = []
    for start in range(first + min_train, len(x), refit_every):
        train = x[first:start][ok[first:start]]
        p = fit_hmm(train, k)
        params_log.append(p)
        stop = min(len(x), start + refit_every)
        seg = x[first:stop]
        seg = np.where(np.isfinite(seg), seg, np.nanmean(train, axis=0))
        probs = filtered_probs(seg, p)  # filtering over rows <= t only
        out[start:stop] = probs[start - first:stop - first]
    cols = [f"p_state{i}" for i in range(k)]
    df = pd.DataFrame(out, index=features.index, columns=cols)
    df["risk_off"] = df[cols[-1]]
    return df


def market_features(benchmark: pd.Series, window: int = 21) -> pd.DataFrame:
    """Daily log return and log realised volatility of the benchmark (both known at the close)."""
    lr = np.log(benchmark).diff()
    rv = lr.rolling(window, min_periods=window // 2).std() * np.sqrt(252)
    return pd.DataFrame({"ret": lr * 100, "log_rv": np.log(rv)}, index=benchmark.index)


def regime_summary(probs: pd.DataFrame, returns: pd.Series, threshold: float = 0.5) -> dict:
    """Share of time in risk-off and the NEXT-day market return/volatility by filtered state."""
    p = probs["risk_off"]
    nxt = returns.shift(-1)  # the regime known at t, the return of t+1
    on = p < threshold
    off = p >= threshold
    valid = p.notna() & nxt.notna()
    out: dict[str, Any] = {"share_risk_off": float(off[valid].mean()) if valid.any() else float("nan")}
    for name, m in (("risk_on", on & valid), ("risk_off", off & valid)):
        r = nxt[m]
        out[name] = {"days": int(m.sum()), "ann_return": float(r.mean() * 252) if len(r) else float("nan"),
                     "ann_vol": float(r.std() * np.sqrt(252)) if len(r) > 1 else float("nan")}
    return out
