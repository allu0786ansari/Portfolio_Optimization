"""Combinatorial purged cross-validation (Lopez de Prado, 2018, ch. 12).

The sample of ``T`` rows is cut into ``N`` contiguous groups; every choice of
``k`` test groups is one split (``C(N, k)`` splits). Training rows are
**purged** (rows whose label window would overlap a test group, ``purge``
rows before it) and **embargoed** (``embargo`` rows after a test group, to
cut serial-correlation leakage). Each group is a test group in
``C(N-1, k-1)`` splits; chaining them gives ``phi = C(N-1, k-1)`` complete
out-of-sample **paths**, i.e. a *distribution* of backtest outcomes instead
of the single path of a walk-forward.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CPCVSplit:
    split_id: int
    test_groups: tuple[int, ...]
    train_idx: np.ndarray
    test_idx: np.ndarray


def group_bounds(n_obs: int, n_groups: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n_obs, n_groups + 1).astype(int)
    return [(int(edges[g]), int(edges[g + 1])) for g in range(n_groups)]


def cpcv_splits(n_obs: int, n_groups: int = 10, k_test: int = 2, purge: int = 0,
                embargo: int = 0) -> list[CPCVSplit]:
    if not 1 <= k_test < n_groups:
        raise ValueError("need 1 <= k_test < n_groups")
    if n_obs < 2 * n_groups:
        raise ValueError("too few observations for the number of groups")
    bounds = group_bounds(n_obs, n_groups)
    out = []
    for sid, test_groups in enumerate(combinations(range(n_groups), k_test)):
        test_mask = np.zeros(n_obs, dtype=bool)
        drop = np.zeros(n_obs, dtype=bool)
        for g in test_groups:
            lo, hi = bounds[g]
            test_mask[lo:hi] = True
            drop[max(0, lo - purge):lo] = True
            drop[hi:min(n_obs, hi + embargo)] = True
        train = ~test_mask & ~drop
        out.append(CPCVSplit(sid, tuple(test_groups), np.flatnonzero(train), np.flatnonzero(test_mask)))
    return out


def n_paths(n_groups: int, k_test: int) -> int:
    return comb(n_groups - 1, k_test - 1)


def path_assignment(n_groups: int, k_test: int) -> np.ndarray:
    """(n_paths, n_groups) array: which split provides group g in path p."""
    splits = list(combinations(range(n_groups), k_test))
    phi = n_paths(n_groups, k_test)
    table = np.full((phi, n_groups), -1, dtype=int)
    counters = np.zeros(n_groups, dtype=int)
    for sid, groups in enumerate(splits):
        for g in groups:
            table[counters[g], g] = sid
            counters[g] += 1
    assert (table >= 0).all()
    return table


Metric = Callable[[np.ndarray], float]


def _sharpe(x: np.ndarray) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0


@dataclass
class CPCVResult:
    path_returns: pd.DataFrame  # (T, n_paths) OOS returns of the selection procedure
    path_sharpe: np.ndarray
    chosen: pd.DataFrame  # split_id -> chosen strategy, train metric
    split_sharpe: pd.DataFrame  # (n_splits, S) test-set Sharpe of every strategy per split

    def summary(self) -> dict:
        ps = self.path_sharpe
        return {
            "n_paths": int(len(ps)), "path_sharpe_mean": float(ps.mean()), "path_sharpe_std": float(ps.std()),
            "path_sharpe_min": float(ps.min()), "path_sharpe_max": float(ps.max()),
            "chosen_counts": self.chosen["strategy"].value_counts().to_dict(),
        }


def cpcv_select_best(
    strategy_returns: pd.DataFrame,
    n_groups: int = 10,
    k_test: int = 2,
    purge: int = 5,
    embargo: int = 21,
    metric: Metric = _sharpe,
) -> CPCVResult:
    """Evaluate the procedure "pick the strategy with the best in-sample metric" out of sample.

    ``strategy_returns``: (T, S) daily returns of S candidate strategies on
    common dates. For each split the best strategy on the (purged, embargoed)
    training rows is chosen and its returns on the test groups are recorded;
    paths are assembled from the test groups.
    """
    r = strategy_returns.to_numpy(float)
    n_obs, n_strat = r.shape
    names = list(strategy_returns.columns)
    splits = cpcv_splits(n_obs, n_groups, k_test, purge, embargo)
    bounds = group_bounds(n_obs, n_groups)
    chosen_rows = []
    split_sharpe = np.zeros((len(splits), n_strat))
    choice = np.zeros(len(splits), dtype=int)
    for sp in splits:
        train_scores = np.array([metric(r[sp.train_idx, j]) for j in range(n_strat)])
        j = int(np.argmax(train_scores))
        choice[sp.split_id] = j
        split_sharpe[sp.split_id] = [metric(r[sp.test_idx, s]) for s in range(n_strat)]
        chosen_rows.append({"split_id": sp.split_id, "test_groups": sp.test_groups,
                            "strategy": names[j], "train_metric": float(train_scores[j])})
    table = path_assignment(n_groups, k_test)
    paths = np.zeros((n_obs, table.shape[0]))
    for p in range(table.shape[0]):
        for g, (lo, hi) in enumerate(bounds):
            paths[lo:hi, p] = r[lo:hi, choice[table[p, g]]]
    path_df = pd.DataFrame(paths, index=strategy_returns.index,
                           columns=[f"path_{p}" for p in range(table.shape[0])])
    return CPCVResult(
        path_returns=path_df,
        path_sharpe=np.array([metric(paths[:, p]) for p in range(paths.shape[1])]),
        chosen=pd.DataFrame(chosen_rows),
        split_sharpe=pd.DataFrame(split_sharpe, columns=names),
    )
