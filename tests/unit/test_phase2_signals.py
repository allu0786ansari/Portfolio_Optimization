"""Phase 2 signals: panel/targets, metrics, forecasters, CPCV evaluation, ensemble, conformal."""

import numpy as np
import pytest

from pfo.signals import metrics as M
from pfo.signals.conformal import conformal_intervals
from pfo.signals.evaluate import EvalConfig, evaluate_panel, run_forecaster
from pfo.signals.models import (
    FactorRule,
    LGBMForecaster,
    RidgeForecaster,
    baseline_rules,
    inner_split,
)
from pfo.signals.panel import build_panel, forward_excess, rank_gauss
from pfo.signals.sequence import ChronosForecaster, PatchTSTForecaster, return_sequences


@pytest.fixture(scope="module")
def panel(synth_curated, synth_raw):
    return build_panel(synth_curated["B"], synth_raw, horizons=(5, 21), step=5)


def test_rank_gauss_is_symmetric_and_nan_aware():
    z = rank_gauss(np.array([[3.0, 1.0, np.nan, 2.0, 5.0]]), axis=1)
    assert np.isnan(z[0, 2]) and z[0, 3] == pytest.approx(-z[0, 0])
    assert np.nansum(z) == pytest.approx(0.0)


def test_forward_targets_follow_the_timing_contract():
    r = np.zeros((30, 3))
    r[12, 0] = 0.10  # earned on row 12
    rows = np.array([10])
    elig = np.ones((1, 3), dtype=bool)
    raw, ex = forward_excess(r, rows, h=2, lag=1, eligible=elig)
    # decision row 10, trade at 11, returns of rows 12..13 belong to the target
    assert raw[0, 0] == pytest.approx(0.10) and ex[0, 0] == pytest.approx(0.10 - 0.10 / 3)
    raw0, _ = forward_excess(r, np.array([11]), h=2, lag=1, eligible=elig)
    assert raw0[0, 0] == 0.0  # row 12 is the execution row of a decision at 11: not earned
    assert np.isnan(forward_excess(r, np.array([28]), 5, 1, elig)[0]).all()  # beyond the data


def test_panel_shapes_masks_and_purge(panel, synth_curated):
    assert panel.X.shape[:2] == panel.eligible.shape
    assert np.isfinite(panel.X[panel.eligible]).all() and np.isnan(panel.X[~panel.eligible]).all()
    assert panel.purge(21) == 5 and panel.purge(5) == 2
    assert any(n.startswith("macro_") for n in panel.feature_names)
    ex = panel.y[21]
    assert np.nanmax(np.abs(np.nansum(ex, axis=1))) < 1e-9  # excess returns sum to zero per date


def test_metrics_on_perfect_and_noise_predictions():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(300, 20))
    assert np.nanmean(M.rank_ic_series(y, y)) == pytest.approx(1.0)
    noise = M.score_signal("noise", rng.normal(size=y.shape), y, 5, 5, 1, n_boot=300)
    assert not noise.admitted and noise.rank_ic_ci[0] < 0 < noise.rank_ic_ci[1]
    good = M.score_signal("good", y + rng.normal(scale=3.0, size=y.shape), y, 5, 5, 1, n_boot=300)
    assert good.admitted and good.rank_ic > 0.2
    assert M.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_inner_split_leaves_a_purge_gap():
    fit, val = inner_split(np.arange(100), purge=5, frac=0.2)
    assert val.min() == 80 and fit.max() == 74


@pytest.mark.parametrize("model", [RidgeForecaster(), LGBMForecaster(n_estimators=50)])
def test_learned_forecasters_fit_and_predict(panel, model):
    idx = np.arange(panel.n_dates)
    model.fit(panel, idx[: panel.n_dates // 2], 21)
    pred = model.predict(panel, idx[panel.n_dates // 2:], 21)
    assert pred.shape == (len(idx) - panel.n_dates // 2, len(panel.tickers))
    assert np.isfinite(pred[panel.eligible[panel.n_dates // 2:]]).all()


def test_patchtst_fits_once_per_split_for_all_horizons(panel):
    m = PatchTSTForecaster(epochs=1, max_samples=3000)
    idx = np.arange(panel.n_dates // 2)
    m.fit(panel, idx, 5)
    net = m.net
    m.fit(panel, idx, 21)
    assert m.net is net  # same split -> no second training
    assert m.predict(panel, idx[:5], 21).shape == (5, len(panel.tickers))
    seq = return_sequences(panel, 63)
    assert seq.shape == (panel.n_dates, len(panel.tickers), 63)


class FakeChronos:
    """Mimics Chronos-Bolt (tensor) or Chronos-2 (list) outputs: median path = +1 % per step."""

    def __init__(self, as_list: bool) -> None:
        self.as_list = as_list

    def predict_quantiles(self, ctx, prediction_length, quantile_levels):
        import torch

        path = torch.log1p(torch.full((prediction_length,), 0.01)).cumsum(0)
        if self.as_list:
            return [path.reshape(1, -1, 1) for _ in ctx], None
        return path.repeat(len(ctx), 1).unsqueeze(-1), None


@pytest.mark.parametrize("as_list", [False, True])
def test_chronos_adapter_scores_from_the_median_path(panel, as_list):
    f = ChronosForecaster(pipeline=FakeChronos(as_list))
    pred = f.predict(panel, np.arange(3), 5)
    expected = 1.01**6 / 1.01 - 1  # from t+lag to t+lag+h
    vals = pred[np.isfinite(pred)]
    assert len(vals) and np.allclose(vals, expected)


def test_cpcv_evaluation_and_ensemble(panel):
    cfg = EvalConfig(n_groups=4, k_test=2, n_boot=200)
    fs = [*baseline_rules(), RidgeForecaster(), LGBMForecaster(n_estimators=50)]
    results, scores = evaluate_panel(panel, fs, cfg, ensemble_members=["ridge", "lightgbm"])
    assert "ensemble_ic_weighted" in results
    for h in (5, 21):
        names = {s.name for s in scores[h]}
        assert {"ridge", "lightgbm", "ensemble_ic_weighted", "rule_momentum_12_1"} <= names
        ridge = next(s for s in scores[h] if s.name == "ridge")
        assert len(ridge.path_rank_ic) == 3  # C(3, 1) paths for 4 groups / 2 test
    oos = results["ridge"].oos[21]
    assert np.isfinite(oos[panel.eligible]).mean() > 0.95  # every eligible date-name gets an OOS score


def test_factor_rule_needs_no_training(panel):
    res = run_forecaster(panel, FactorRule("mom_12_1"), EvalConfig(n_groups=4, k_test=2))
    assert all(np.array_equal(p, res.oos[5], equal_nan=True) for p in res.paths[5])


def test_conformal_coverage_and_scaling():
    rng = np.random.default_rng(1)
    d, n = 400, 30
    vol = np.tile(rng.uniform(0.01, 0.04, n), (d, 1))
    score = rng.normal(size=(d, n))
    y = 0.002 * score + rng.normal(size=(d, n)) * vol * np.sqrt(5)
    for alpha in (0.1, 0.2):
        c = conformal_intervals(score, y, vol, h=5, purge=2, alpha=alpha)
        assert abs(c.coverage - (1 - alpha)) < 0.02
        assert max(c.coverage_by_vol_tercile) - min(c.coverage_by_vol_tercile) < 0.05
    a = conformal_intervals(score, y, vol, 5, 2, 0.1, adaptive=True)
    assert abs(a.coverage - 0.9) < 0.02
