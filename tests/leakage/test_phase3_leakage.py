"""Phase 3 leakage suite: optimiser inputs are point-in-time and the holdout stays locked."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from pfo import holdout
from pfo.backtest.runner import decision_rows, target_schedule
from pfo.signals.panel import build_panel
from pfo.signals.walkforward import build_signal_book
from pfo.strategies.optimized import BlackLitterman, MeanVariance, RobustMV

pytestmark = pytest.mark.leakage


@pytest.fixture(scope="module")
def book(synth_curated, synth_raw):
    panel = build_panel(synth_curated["A"], synth_raw, horizons=(21,), step=5)
    return build_signal_book(panel, 21, first_year=2016)


@pytest.mark.parametrize("strategy", [MeanVariance(5), RobustMV(5, 1), BlackLitterman(5)])
def test_signal_fed_decisions_ignore_future_signals(synth_curated, book, strategy):
    d = synth_curated["A"]
    rows = decision_rows(len(d.dates), d.first_investable(), 21)

    def ctx_of(b):
        def ctx(row):
            got = b.at_row(row)
            return None if got is None else {"mu": got[0], "width": got[1]}
        return ctx

    full = target_schedule(d.returns, strategy, rows, d.eligible, ctx_of(book))
    cut_row = rows[len(rows) // 2]
    k = int(np.searchsorted(book.rows, cut_row, side="right"))
    altered = dataclasses.replace(book, mu=book.mu.copy(), width=book.width.copy())
    altered.mu[k:] = np.random.default_rng(0).normal(0, 0.05, altered.mu[k:].shape)
    altered.width[k:] = 0.5
    part = target_schedule(d.returns, strategy, rows, d.eligible, ctx_of(altered))
    upto = d.dates[cut_row]
    pd.testing.assert_frame_equal(full.loc[:upto], part.loc[:upto])


def test_research_view_ends_before_the_holdout(synth_curated):
    d = synth_curated["B"]
    shift = pd.DateOffset(years=7)  # move the synthetic sample to 2021-2026 so it crosses the holdout start
    moved = dataclasses.replace(d)
    for name in ("close", "open", "high", "low", "volume", "adv", "vol", "spread", "session", "eligible",
                 "static_eligible", "calendar"):
        f = getattr(d, name).copy()
        f.index = f.index + shift
        setattr(moved, name, f)
    moved.benchmark = d.benchmark.copy()
    moved.benchmark.index = moved.benchmark.index + shift
    assert moved.dates.max() >= holdout.holdout_start()
    research = moved.until(holdout.research_end(moved.dates))
    assert research.dates.max() < holdout.holdout_start()
    holdout.assert_outside_holdout(research.dates)
    with pytest.raises(holdout.HoldoutViolation):
        holdout.assert_outside_holdout(moved.dates)
