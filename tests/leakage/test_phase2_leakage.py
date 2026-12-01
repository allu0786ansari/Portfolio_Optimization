"""Phase 2 leakage suite: features, targets, ensemble and conformal intervals are point-in-time,
and the evaluation separates noise from signal (negative and positive canaries)."""

import numpy as np
import pytest

from pfo.backtest.cpcv import cpcv_splits
from pfo.data.curate import curate
from pfo.signals.conformal import conformal_intervals
from pfo.signals.evaluate import EvalConfig, ForecastResult, evaluate_panel, ic_weighted_ensemble
from pfo.signals.models import LGBMForecaster, RidgeForecaster
from pfo.signals.panel import build_panel

pytestmark = pytest.mark.leakage

CUT = "2017-06-15"


@pytest.fixture(scope="module")
def panels(synth_curated, synth_raw):
    full = build_panel(synth_curated["A"], synth_raw)
    part = build_panel(curate("A", synth_raw, k_per_region=10, end=CUT), synth_raw)
    return full, part


def test_panel_features_ignore_the_future(panels):
    full, part = panels
    n = part.n_dates - 1  # one-session spike-confirmation delay of the curated data
    assert np.array_equal(full.dates[:n], part.dates[:n])
    cols = [full.tickers.index(t) for t in part.tickers]  # names listed later do not exist in the past
    assert np.allclose(full.X[:n][:, cols], part.X[:n], equal_nan=True)
    others = np.setdiff1d(np.arange(len(full.tickers)), cols)
    assert not full.eligible[:n][:, others].any()


def test_targets_only_exist_when_fully_realised(panels):
    full, part = panels
    for h in (5, 21):
        last_ok = np.flatnonzero(np.isfinite(part.y[h]).any(axis=1)).max()
        assert part.rows[last_ok] + part.lag + h <= len(part.close) - 1
        cols = [full.tickers.index(t) for t in part.tickers]
        assert np.allclose(full.y[h][:last_ok + 1][:, cols], part.y[h][:last_ok + 1], equal_nan=True)


def test_cpcv_training_dates_never_touch_purged_neighbourhoods(panels):
    full, _ = panels
    purge = full.purge(21)
    for sp in cpcv_splits(full.n_dates, 6, 2, purge=purge, embargo=purge):
        gaps = np.abs(sp.train_idx[:, None] - sp.test_idx[None, :]).min()
        assert gaps > purge


def test_noise_targets_are_not_admitted(panels):
    """Negative canary: with targets that are pure noise, no learned model may pass the admission rule."""
    full, _ = panels
    rng = np.random.default_rng(0)
    noisy = full.__class__(**{**full.__dict__})
    for h in full.horizons:
        y = np.where(np.isfinite(full.y[h]), rng.normal(size=full.y[h].shape), np.nan)
        noisy.y = {**noisy.y, h: y}
        noisy.y_rank = {**noisy.y_rank, h: y}
    _, scores = evaluate_panel(noisy, [RidgeForecaster(), LGBMForecaster(n_estimators=60)],
                               EvalConfig(n_groups=4, k_test=2, n_boot=300))
    assert not any(s.admitted for ss in scores.values() for s in ss)


def test_oracle_feature_is_found(panels):
    """Positive canary: a feature equal to the future target must give a near-perfect rank IC."""
    full, _ = panels
    oracle = full.__class__(**{**full.__dict__})
    oracle.X = np.concatenate([full.X, np.nan_to_num(full.y_rank[21])[:, :, None]], axis=-1)
    oracle.feature_names = [*full.feature_names, "ORACLE"]
    _, scores = evaluate_panel(oracle, [RidgeForecaster()], EvalConfig(n_groups=4, k_test=2, n_boot=200))
    assert next(s for s in scores[21] if s.name == "ridge").rank_ic > 0.5


def test_ensemble_weights_use_only_realised_ics(panels):
    full, _ = panels
    rng = np.random.default_rng(1)
    a, b = ForecastResult("a"), ForecastResult("b")
    for h in full.horizons:
        a.oos[h] = rng.normal(size=full.y[h].shape)
        b.oos[h] = np.where(np.isfinite(full.y[h]), full.y[h], 0.0)  # "perfect" model
    ens = ic_weighted_ensemble(full, [a, b], 21, shrink=0.5)
    cut = full.n_dates // 2
    future = full.__class__(**{**full.__dict__})
    y2 = full.y_rank[21].copy()
    y2[cut - full.purge(21) + 1:] = rng.normal(size=y2[cut - full.purge(21) + 1:].shape)
    future.y_rank = {**full.y_rank, 21: y2}
    ens2 = ic_weighted_ensemble(future, [a, b], 21, shrink=0.5)
    assert np.allclose(ens[:cut + 1], ens2[:cut + 1], equal_nan=True)


def test_conformal_intervals_use_only_realised_targets():
    rng = np.random.default_rng(2)
    d, n = 200, 20
    vol = np.full((d, n), 0.02)
    score = rng.normal(size=(d, n))
    y = rng.normal(size=(d, n)) * 0.03
    a = conformal_intervals(score, y, vol, 21, purge=5)
    y2 = y.copy()
    y2[121:] = 10.0  # change outcomes after date 120
    b = conformal_intervals(score, y2, vol, 21, purge=5)
    assert np.allclose(a.lower[:126], b.lower[:126], equal_nan=True)  # date 125 only knows targets <= 120
