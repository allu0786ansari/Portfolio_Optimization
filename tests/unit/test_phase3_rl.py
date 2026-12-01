"""Phase 3 RL environments and protocol, and walk-forward signals."""

import numpy as np
import pandas as pd
import pytest

from pfo.rl.allocator import (
    _DSR,
    AllocatorEnv,
    MarketTape,
    MetaAllocatorEnv,
    RLConfig,
    allocator_slots,
    capped_simplex,
    run_walk_forward,
)
from pfo.signals.panel import build_panel
from pfo.signals.walkforward import build_signal_book


def _tape(t=900, n=6, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.01, (t, n))
    rows = np.arange(100, t - 10, 5)
    return MarketTape(r, rows, rng.normal(size=(len(rows), 3)))


def test_capped_simplex():
    w = capped_simplex(np.array([0.7, 0.2, 0.1, 0.0]), 0.4)
    assert w.max() <= 0.4 + 1e-9 and w.sum() == pytest.approx(1) and w[3] == 0
    assert np.allclose(capped_simplex(np.full(4, 0.25), 0.4), 0.25)


def test_differential_sharpe_rewards_good_returns_more():
    a, b = _DSR(), _DSR()
    for _ in range(20):
        a(0.001)
        b(0.001)
    assert a(0.02) > b(-0.02)


def test_env_timing_and_costs():
    tape = _tape()
    feats = [np.ones((len(tape.decision_rows), 6))]
    f, ids = allocator_slots(np.ones((len(tape.decision_rows), 6), bool), np.arange(len(tape.decision_rows)), feats, 6)
    env = AllocatorEnv(tape, f, ids, start=0, end=10, cap=1.0)
    env.reset(options={"full": True})
    _, _, _, _, info = env.step(np.zeros(7))
    t = tape.decision_rows[0]
    expected = np.mean(np.prod(1 + tape.returns[t + 2:t + 7], axis=0)) - 1  # buy-and-hold equal weight, rows t+2..t+6
    assert info["turnover"] == pytest.approx(1.0)
    assert info["period_return"] == pytest.approx((1 + expected) * (1 - 15e-4) - 1, rel=1e-3)


def test_env_does_not_see_returns_after_the_step():
    tape = _tape()
    f, ids = allocator_slots(np.ones((len(tape.decision_rows), 6), bool), np.arange(len(tape.decision_rows)),
                             [np.ones((len(tape.decision_rows), 6))], 6)
    env = AllocatorEnv(tape, f, ids, start=0, end=5)
    env.reset(options={"full": True})
    r1 = env.step(np.zeros(7))[4]["period_return"]
    tape2 = MarketTape(tape.returns.copy(), tape.decision_rows, tape.state)
    tape2.returns[tape.decision_rows[0] + 7:] *= -5  # rows after the first holding period
    env2 = AllocatorEnv(tape2, f, ids, start=0, end=5)
    env2.reset(options={"full": True})
    assert env2.step(np.zeros(7))[4]["period_return"] == pytest.approx(r1)


def test_meta_allocator_blends_base_portfolios():
    tape = _tape()
    d = len(tape.decision_rows)
    base = np.zeros((d, 2, 6))
    base[:, 0, 0] = 1.0
    base[:, 1, 1] = 1.0
    env = MetaAllocatorEnv(tape, base, np.zeros((d, 2, 2)), start=0, end=5)
    env.reset(options={"full": True})
    _, _, _, _, info = env.step(np.array([1.0, -1.0]))
    assert info["weights"][0] > 0.99 and info["weights"][1] < 0.01


def test_walk_forward_rl_trains_only_on_the_past():
    tape = _tape(1200)
    d = len(tape.decision_rows)
    f, ids = allocator_slots(np.ones((d, 6), bool), np.arange(d), [np.random.default_rng(1).normal(size=(d, 6))], 6)
    cfg = RLConfig(timesteps=512, seeds=1, chunks=1, ppo_kwargs={"n_steps": 128, "batch_size": 64,
                                                                 "learning_rate": 3e-4, "gamma": 0.9,
                                                                 "policy_kwargs": {"net_arch": [16]}})
    folds = [(150, 180)]

    def make(**kw):
        return AllocatorEnv(tape, f, ids, **kw)

    w1 = run_walk_forward(make, folds, 0, cfg, "t")
    tape.returns[tape.decision_rows[160] + 2:] = 0.05  # change the future of the test fold
    w2 = run_walk_forward(make, folds, 0, cfg, "t")
    assert set(w1) == set(range(150, 180))
    for k in range(150, 160):  # decisions before the change are identical
        assert np.allclose(w1[k], w2[k])


def test_walk_forward_signal_book_is_point_in_time(synth_curated, synth_raw):
    d = synth_curated["B"]
    panel = build_panel(d, synth_raw, horizons=(21,), step=5)
    book = build_signal_book(panel, 21, first_year=2016)
    assert np.isnan(book.score[book.dates < pd.Timestamp("2016-01-01")]).all()
    cut = int(np.searchsorted(panel.dates, pd.Timestamp("2017-06-01")))
    future = panel.__class__(**{**panel.__dict__})
    lo = cut - panel.purge(21) + 1
    y, yr = panel.y[21].copy(), panel.y_rank[21].copy()
    noise = np.random.default_rng(0).normal(size=y[lo:].shape) * 0.05
    y[lo:] = np.where(np.isfinite(y[lo:]), noise, np.nan)
    yr[lo:] = np.where(np.isfinite(yr[lo:]), noise * 20, np.nan)
    future.y = {21: y}
    future.y_rank = {21: yr}
    book2 = build_signal_book(future, 21, first_year=2016)
    # 2016 models were trained before 2016; scores up to the cut use only realised targets
    assert np.allclose(book.score[:cut + 1], book2.score[:cut + 1], equal_nan=True)
    assert np.allclose(book.mu[:cut + 1], book2.mu[:cut + 1], equal_nan=True)
    got = book.at_row(int(panel.rows[cut]) + 2)
    assert got is not None and np.allclose(got[0], book.mu[cut], equal_nan=True)
