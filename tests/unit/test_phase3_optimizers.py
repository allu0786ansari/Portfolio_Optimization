"""Phase 3 optimisers, strategies, holdout lock."""

import itertools

import numpy as np
import pandas as pd
import pytest

from pfo import holdout
from pfo.optimizers import convex as C
from pfo.optimizers.hrp import hrp_weights
from pfo.strategies.base import History
from pfo.strategies.optimized import (
    HRP,
    BlackLitterman,
    CardinalityMV,
    CVaR,
    MeanVariance,
    RiskParity,
    RobustMV,
)


def _cov(n=8, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(200, n)) @ rng.normal(size=(n, n)) * 0.01
    return np.cov(a, rowvar=False), rng


def test_mean_variance_constraints_and_limits():
    s, rng = _cov()
    mu = rng.normal(0, 0.01, 8)
    w = C.mean_variance(mu, s, gamma=5, bounds=C.Bounds(0.3))
    assert w.sum() == pytest.approx(1) and (w >= -1e-9).all() and (w <= 0.3 + 1e-6).all()
    w_minvar = C.mean_variance(np.zeros(8), s, gamma=1, bounds=C.Bounds(1.0))
    w_big_gamma = C.mean_variance(mu, s, gamma=1e6, bounds=C.Bounds(1.0))
    assert np.allclose(w_minvar, w_big_gamma, atol=1e-3)
    w0 = np.full(8, 1 / 8)
    assert np.allclose(C.mean_variance(mu, s, 5, w0, kappa=10.0, bounds=C.Bounds(1.0)), w0, atol=1e-4)


def test_robust_penalty_moves_weight_away_from_uncertain_names():
    s = np.eye(4) * 1e-3
    mu = np.array([0.02, 0.02, 0.0, 0.0])
    width = np.array([0.20, 0.001, 0.01, 0.01])
    w = C.robust_mv(mu, s, width, gamma=5, delta=2.0, bounds=C.Bounds(1.0))
    assert w[1] > w[0]


def test_cvar_reduces_tail_loss():
    rng = np.random.default_rng(1)
    scen = rng.standard_t(3, (500, 6)) * np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    w = C.cvar(np.zeros(6), scen, lam=1.0, bounds=C.Bounds(1.0))

    def cv(x):
        loss = -scen @ x
        q = np.quantile(loss, 0.95)
        return loss[loss >= q].mean()

    assert cv(w) <= cv(np.full(6, 1 / 6)) + 1e-9


def test_risk_parity_equalises_risk_contributions():
    s, _ = _cov(6, 2)
    w = C.risk_parity(s)
    rc = w * (s @ w)
    assert np.allclose(rc / rc.sum(), 1 / 6, atol=1e-3)


def test_hrp_weights_and_cluster_parity():
    block = np.array([[1.0, 0.9], [0.9, 1.0]]) * 1e-4
    s = np.zeros((4, 4))
    s[:2, :2] = block
    s[2:, 2:] = block
    w = hrp_weights(s)
    assert w.sum() == pytest.approx(1) and np.allclose(w, 0.25)


def test_black_litterman_reduces_to_prior_and_follows_confident_views():
    s, _ = _cov(5, 3)
    weq = np.full(5, 0.2)
    prior = C.black_litterman_mu(s, weq, np.full(5, np.nan), np.full(5, np.nan))
    assert np.allclose(prior, prior - prior.mean())  # equilibrium excess returns
    q = np.array([0.05, -0.02, 0.0, 0.01, 0.03])
    post = C.black_litterman_mu(s, weq, q, np.full(5, 1e-10))
    assert np.allclose(post, q, atol=1e-4)


def test_cardinality_mv_matches_brute_force():
    s, rng = _cov(6, 4)
    mu = rng.normal(0.01, 0.02, 6)
    res = C.cardinality_mv(mu, s, k=2, gamma=5, lower=0.0, upper=1.0)
    assert res.status == "optimal" and int((res.weights > 1e-6).sum()) <= 2

    def obj(w):
        return mu @ w - 2.5 * w @ s @ w

    best = max(obj(_embed(C.mean_variance(mu[list(p)], s[np.ix_(p, p)], 5, bounds=C.Bounds(1.0)), p))
               for p in itertools.combinations(range(6), 2))
    assert obj(res.weights) == pytest.approx(best, abs=1e-6)


def _embed(w, idx):
    out = np.zeros(6)
    out[list(idx)] = w
    return out


def _history(n=12, t=300, with_signals=True, seed=5):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.01, (t, n))
    elig = np.ones(n, dtype=bool)
    elig[[2, 7]] = False
    ctx = {"mu": rng.normal(0, 0.01, n), "width": rng.uniform(0.02, 0.1, n)} if with_signals else None
    return History(t=t - 1, returns=r, features_now=None, prev_weights=np.zeros(n), date=pd.Timestamp("2020-01-01"),
                   eligible=elig, context=ctx)


@pytest.mark.parametrize("strategy", [RiskParity(), HRP(), MeanVariance(5), RobustMV(), CVaR(), BlackLitterman(),
                                      CardinalityMV(5, time_limit=5)])
@pytest.mark.parametrize("with_signals", [True, False])
def test_phase3_strategies_respect_eligibility_and_budget(strategy, with_signals):
    h = _history(t=600 if isinstance(strategy, CVaR) else 300, with_signals=with_signals)
    w = strategy.decide(h)
    assert w.sum() == pytest.approx(1.0) and (w >= -1e-9).all()
    assert w[2] == 0 and w[7] == 0


def test_holdout_lock_is_enforced(tmp_path, monkeypatch):
    start = holdout.holdout_start()
    assert start == pd.Timestamp("2025-12-01")
    dates = pd.bdate_range("2025-11-20", "2025-12-10")
    assert dates[holdout.research_end(dates)] < start <= dates[holdout.research_end(dates) + 1]
    with pytest.raises(holdout.HoldoutViolation):
        holdout.assert_outside_holdout(dates)
    holdout.assert_outside_holdout(dates[dates < start])
    monkeypatch.setenv("PFO_UNLOCK_HOLDOUT", "phase7")
    holdout.assert_outside_holdout(dates)
    monkeypatch.delenv("PFO_UNLOCK_HOLDOUT")
    tampered = tmp_path / "holdout.json"
    tampered.write_text(holdout.CONFIG.read_text().replace("2025-12-01", "2026-06-01"))
    monkeypatch.setattr(holdout, "CONFIG", tampered)
    with pytest.raises(holdout.HoldoutViolation, match="locked"):
        holdout.holdout_start()
