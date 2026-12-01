"""Turn strategies into decision schedules on a curated universe (Phase 1).

Rule-based strategies need no training window, so there is no walk-forward
here: on every ``rebalance_every``-th calendar row from ``start_row`` the
strategy receives a ``History`` with returns of rows <= t and the
point-in-time eligibility mask of row t. Its weights are forced to zero
outside the mask (an implementation bug in a strategy cannot buy an
ineligible name) and must be long-only with sum <= 1.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from pfo.strategies.base import History, Strategy
from pfo.strategies.classical import EqualWeight, InverseVol, MarkowitzV1, MinVariance

StrategyFactory = Callable[[], Strategy]


def strategy_family(quick: bool = False) -> dict[str, StrategyFactory]:
    """The Phase 1 classical family (10 configurations; 4 with ``quick``).

    Every configuration counts as a trial for the deflated Sharpe ratio and PBO.
    """
    fam: dict[str, StrategyFactory] = {
        "equal_weight": EqualWeight,
        "inverse_vol_63": lambda: InverseVol(63),
        "min_var_252_cap20": lambda: MinVariance(252, 0.2, name="min_var_252_cap20"),
        "markowitz_v1": lambda: MarkowitzV1(252, 0.4),
    }
    if quick:
        return fam
    fam.update({
        "inverse_vol_252": lambda: InverseVol(252),
        "min_var_63_cap10": lambda: MinVariance(63, 0.1, name="min_var_63_cap10"),
        "min_var_63_cap20": lambda: MinVariance(63, 0.2, name="min_var_63_cap20"),
        "min_var_126_cap10": lambda: MinVariance(126, 0.1, name="min_var_126_cap10"),
        "min_var_126_cap20": lambda: MinVariance(126, 0.2, name="min_var_126_cap20"),
        "min_var_252_cap10": lambda: MinVariance(252, 0.1, name="min_var_252_cap10"),
    })
    return fam


def decision_rows(n_rows: int, start_row: int, rebalance_every: int, stop_before: int = 2) -> list[int]:
    """Decision rows; the last ``stop_before`` rows are skipped (no session left to execute in)."""
    return list(range(start_row, n_rows - stop_before, rebalance_every))


def target_schedule(
    returns: pd.DataFrame,
    strategy: Strategy,
    rows: list[int],
    eligible: pd.DataFrame | None = None,
    context: Callable[[int], dict | None] | None = None,
) -> pd.DataFrame:
    """Target weights (index = decision dates) produced by ``strategy`` on ``rows``."""
    r = returns.to_numpy(float)
    elig = None if eligible is None else eligible.reindex_like(returns).fillna(False).to_numpy(bool)
    n = r.shape[1]
    prev = np.zeros(n)
    out = np.zeros((len(rows), n))
    for k, t in enumerate(rows):
        mask = None if elig is None else elig[t]
        hist = History(t=t, returns=r[: t + 1], features_now=None, prev_weights=prev,
                       date=returns.index[t], eligible=mask, context=None if context is None else context(t))
        w = np.nan_to_num(np.asarray(strategy.decide(hist), dtype=float), nan=0.0)
        w = np.clip(w, 0.0, None)
        if mask is not None:
            w[~mask] = 0.0
        s = w.sum()
        if s > 1.0:
            w = w / s
        out[k] = w
        prev = w
    return pd.DataFrame(out, index=returns.index[rows], columns=returns.columns)
