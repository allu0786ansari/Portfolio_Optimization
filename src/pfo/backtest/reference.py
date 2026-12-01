"""Independent vectorised reference backtester (validation only).

Written separately from both ``engine.simulate`` (Phase 0, day loop over
weights) and ``events.run_events`` (Phase 1, shares and cash) so that the
three can be checked against each other. Between two rebalances a portfolio
is buy-and-hold, so its value has a closed form::

    V_s = sum_i w_i * prod_{u=e+1..s} (1 + r_{u,i}) + (1 - sum_i w_i)

computed with one ``cumprod`` per holding period - no per-day weight updates.
Execution: at the close of the execution row, linear costs on one-way turnover
against the drifted weights (the Phase 0 contract).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def reference_backtest(exec_weights: pd.DataFrame, returns: pd.DataFrame, bps: float = 0.0) -> pd.DataFrame:
    """``exec_weights``: target weights indexed by EXECUTION date. Returns a frame with net/gross/turnover/cost."""
    r = np.nan_to_num(returns.to_numpy(float), nan=0.0)
    cols = list(returns.columns)
    w_sched = exec_weights.reindex(columns=cols).fillna(0.0).sort_index()
    rows = returns.index.get_indexer(w_sched.index)
    if (rows < 0).any():
        raise KeyError("execution dates not in returns index")
    n_rows = len(returns)
    first = int(rows[0])
    net = np.zeros(n_rows)
    gross = np.zeros(n_rows)
    turnover = np.zeros(n_rows)
    cost = np.zeros(n_rows)
    turnover[first] = np.abs(w_sched.iloc[0].to_numpy()).sum()
    cost[first] = turnover[first] * bps / 1e4
    net[first] = -cost[first]
    bounds = [*rows.tolist(), n_rows - 1]
    for k in range(len(rows)):
        e, nxt = bounds[k], bounds[k + 1]
        if nxt <= e:
            continue
        w = w_sched.iloc[k].to_numpy()
        growth = np.cumprod(1.0 + r[e + 1:nxt + 1], axis=0)  # (L, N)
        value = growth @ w + (1.0 - w.sum())
        prev = np.r_[1.0, value[:-1]]
        g = value / prev - 1.0
        gross[e + 1:nxt + 1] = g
        net[e + 1:nxt + 1] = g
        if k + 1 < len(rows):
            drifted = w * growth[-1] / value[-1]
            w_next = w_sched.iloc[k + 1].to_numpy()
            turnover[nxt] = np.abs(w_next - drifted).sum()
            cost[nxt] = turnover[nxt] * bps / 1e4
            net[nxt] = (1.0 + g[-1]) * (1.0 - cost[nxt]) - 1.0
    idx = returns.index[first:]
    return pd.DataFrame({"net": net[first:], "gross": gross[first:], "turnover": turnover[first:],
                         "cost": cost[first:]}, index=idx)
