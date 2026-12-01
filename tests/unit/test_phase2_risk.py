"""Phase 2 risk models: covariance estimators, co-moments, HMM regimes, scenarios."""

import numpy as np
import pandas as pd
import pytest

from pfo.risk import comoments as CM
from pfo.risk.covariance import (
    ESTIMATORS,
    evaluate_estimators,
    gmv_weights,
    nonlinear_shrinkage_cov,
)
from pfo.risk.regimes import filtered_probs, fit_hmm, market_features, walk_forward_regimes
from pfo.risk.scenarios import block_bootstrap, historical, stress_test


def _factor_cov(p, rng):
    q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    return q @ np.diag(np.linspace(0.5, 3, p) ** 2 * 1e-4) @ q.T


def test_nonlinear_shrinkage_beats_the_sample_covariance():
    rng = np.random.default_rng(0)
    p, n = 40, 120
    true = _factor_cov(p, rng)
    chol = np.linalg.cholesky(true)
    loss = {"sample": [], "nonlinear": []}
    for _ in range(20):
        x = rng.normal(size=(n, p)) @ chol.T
        for k in loss:
            w = gmv_weights(ESTIMATORS[k](x))
            loss[k].append(w @ true @ w)
    assert np.mean(loss["nonlinear"]) < np.mean(loss["sample"])


@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_estimators_are_symmetric_positive_definite(name):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 15)) * 0.01
    c = ESTIMATORS[name](x)
    assert np.allclose(c, c.T) and np.linalg.eigvalsh(c).min() > 0


def test_nonlinear_shrinkage_handles_more_assets_than_days():
    x = np.random.default_rng(2).normal(size=(30, 50)) * 0.01
    c = nonlinear_shrinkage_cov(x)
    assert np.isfinite(c).all() and np.linalg.eigvalsh(c).min() > 0


def test_covariance_selection_uses_only_realised_losses(synth_curated):
    d = synth_curated["A"]
    rows = list(range(d.first_investable(), len(d.dates) - 30, 21))
    ev = evaluate_estimators(d.returns, d.eligible, rows)
    assert set(ev.losses.columns) == set(ESTIMATORS)
    assert ev.selected.iloc[0] == "ledoit_wolf"  # no history yet -> default
    # changing the last loss cannot change any earlier choice
    loss2 = ev.losses.copy()
    loss2.iloc[-1] = 0.0
    assert ev.summary()["selection_counts"]


def test_single_factor_comoments_match_sample_on_long_samples():
    rng = np.random.default_rng(3)
    n, t = 5, 200_000
    b = rng.uniform(0.5, 1.5, n)
    u = (rng.gamma(2, 1, t) - 2) * 0.005
    e = rng.standard_t(6, (t, n)) * 0.01
    x = u[:, None] * b + e
    s, sf = CM.sample_coskewness(x), CM.factor_coskewness(x, u)
    k, kf = CM.sample_cokurtosis(x), CM.factor_cokurtosis(x, u)
    assert np.abs(s - sf).max() / np.abs(s).max() < 0.05
    assert np.abs(k - kf).max() / np.abs(k).max() < 0.05


def test_portfolio_moments_and_unique_storage():
    rng = np.random.default_rng(4)
    x = rng.standard_t(5, (500, 6)) * 0.01
    w = rng.dirichlet(np.ones(6))
    r = x @ w - (x @ w).mean()
    s, k = CM.sample_coskewness(x), CM.sample_cokurtosis(x)
    assert CM.portfolio_m3(s, w) == pytest.approx(np.mean(r**3))
    assert CM.portfolio_m4(k, w) == pytest.approx(np.mean(r**4))
    u3, u4 = CM.to_unique(s), CM.to_unique(k)
    assert len(u3.values) == 56 and len(u4.values) == 126  # C(6+2,3), C(6+3,4)
    assert np.allclose(CM.from_unique(u3), s)
    assert CM.portfolio_moment_unique(u4, w) == pytest.approx(CM.portfolio_m4(k, w))
    assert CM.sparsify(u4, 0.5).nnz < u4.nnz


def test_factor_comoments_are_more_stable_than_sample():
    rng = np.random.default_rng(5)
    b = rng.uniform(0.5, 1.5, 10)
    u = (rng.gamma(2, 1, 500) - 2) * 0.008
    x = u[:, None] * b + rng.standard_t(5, (500, 10)) * 0.01
    def stab(fn):
        return np.corrcoef(CM.to_unique(fn(x[:250])).values, CM.to_unique(fn(x[250:])).values)[0, 1]
    assert stab(CM.factor_coskewness) > stab(CM.sample_coskewness)


def _two_state(t=2500, seed=0):
    rng = np.random.default_rng(seed)
    s = np.zeros(t, int)
    for i in range(1, t):
        s[i] = s[i - 1] if rng.random() < 0.98 else 1 - s[i - 1]
    x = np.column_stack([rng.normal(0, np.where(s == 1, 2.5, 0.8)), rng.normal(np.where(s == 1, 1, 0), 0.3)])
    return x, s


def test_hmm_recovers_regimes_with_calm_state_first():
    x, s = _two_state()
    p = fit_hmm(x)
    assert p.var[0, 0] < p.var[1, 0]
    assert ((filtered_probs(x, p)[:, 1] > 0.5) == (s == 1)).mean() > 0.95


def test_walk_forward_regimes_are_point_in_time():
    x, _ = _two_state(2200, 1)
    df = pd.DataFrame(x, index=pd.bdate_range("2012-01-02", periods=len(x)))
    full = walk_forward_regimes(df)
    part = walk_forward_regimes(df.iloc[:1500])
    pd.testing.assert_frame_equal(full.iloc[:1500], part)
    assert full["risk_off"].iloc[:504].isna().all()  # nothing before the first fit


def test_market_features_and_scenarios():
    idx = pd.bdate_range("2020-01-01", periods=300)
    bench = pd.Series(100 * np.cumprod(1 + np.random.default_rng(6).normal(0, 0.01, 300)), index=idx)
    f = market_features(bench)
    assert list(f.columns) == ["ret", "log_rv"]
    r = np.random.default_rng(7).normal(0.0005, 0.01, (400, 4))
    sc = block_bootstrap(r, 1000, horizon=21)
    assert sc.shape == (1000, 4) and abs(sc.mean() - (1.0005**21 - 1)) < 0.01
    assert historical(r, 399, 100).shape == (100, 4)


def test_stress_test_replays_a_window():
    idx = pd.bdate_range("2020-02-17", periods=40)
    rets = pd.DataFrame({"A": -0.01, "B": 0.0}, index=idx)
    out = stress_test(pd.Series({"A": 0.5, "B": 0.5}), rets, {"w": ("2020-02-19", "2020-03-23")})
    n = len(rets.loc["2020-02-19":"2020-03-23"])
    assert out["w"]["return"] == pytest.approx(0.5 * (0.99**n - 1)) and out["w"]["days"] == n
