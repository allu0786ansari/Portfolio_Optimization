"""Phase 1 backtester: costs, event engine, reference engine, runner, CPCV, overfitting statistics."""

import numpy as np
import pandas as pd
import pytest

from pfo.backtest import stats as S
from pfo.backtest.costs import LinearCostModel, MarketImpactCostModel, ProportionalCostModel
from pfo.backtest.cpcv import cpcv_select_best, cpcv_splits, group_bounds, n_paths, path_assignment
from pfo.backtest.engine import simulate
from pfo.backtest.events import EngineConfig, EngineInputs, run_events
from pfo.backtest.reference import reference_backtest
from pfo.backtest.runner import decision_rows, strategy_family, target_schedule
from pfo.strategies.base import History
from pfo.strategies.classical import EqualWeight, InverseVol, MinVariance


# --------------------------------------------------------------------------- costs
def test_impact_cost_model_components_and_scaling():
    m = MarketImpactCostModel()
    v = np.array([1e5, 1e5, 4e5])
    rate = m.rate(v, np.array(["NYSE", "NSE", "NYSE"]), np.array([0.001] * 3), np.array([0.02] * 3),
                  np.array([1e7] * 3))
    assert rate[1] > rate[0]  # NSE STT/stamp duty
    assert rate[2] - rate[0] == pytest.approx(0.02 * (np.sqrt(0.04) - np.sqrt(0.01)))  # square-root impact
    assert m.scaled(2.0).rate(v, np.array(["NYSE"] * 3), np.full(3, 0.001), np.full(3, 0.02),
                              np.full(3, 1e7))[0] == pytest.approx(2 * rate[0])
    assert np.all(m.scaled(0.0).rate(v, np.array(["NYSE"] * 3), np.full(3, 0.001), np.full(3, 0.02),
                                     np.full(3, 1e7)) == 0)


# --------------------------------------------------------------------------- engines
@pytest.fixture(scope="module")
def schedule(synth_market):
    dates = synth_market.dates[250::21]
    rng = np.random.default_rng(0)
    w = rng.dirichlet(np.ones(8), len(dates)) * 0.95
    return pd.DataFrame(w, index=dates, columns=synth_market.tickers)


@pytest.mark.parametrize("bps", [0.0, 10.0, 50.0])
def test_three_engines_agree_exactly(synth_market, schedule, bps):
    rets = synth_market.returns
    sim = simulate(schedule, rets, LinearCostModel(bps), 1).net_returns
    exec_w = schedule.copy()
    exec_w.index = synth_market.dates[synth_market.dates.get_indexer(schedule.index) + 1]
    ref = reference_backtest(exec_w, rets, bps)["net"]
    ev = run_events(schedule, EngineInputs.from_prices(synth_market.prices), ProportionalCostModel(bps),
                    EngineConfig(execution="close", sizing="execution")).net_returns
    assert np.abs(sim.reindex(ref.index).fillna(0.0) - ref).max() < 1e-12
    assert np.abs(ev.reindex(ref.index) - ref).max() < 1e-12


def test_open_execution_and_decision_sizing_differ_but_stay_close(synth_market, schedule):
    inp = EngineInputs.from_prices(synth_market.prices)
    a = run_events(schedule, inp, ProportionalCostModel(10), EngineConfig(execution="close", sizing="execution"))
    b = run_events(schedule, inp, ProportionalCostModel(10), EngineConfig(execution="close", sizing="decision"))
    assert not np.allclose(a.net_returns, b.net_returns)
    assert abs((1 + a.net_returns).prod() - (1 + b.net_returns).prod()) < 0.05
    assert b.min_cash_frac > -0.05  # sizing at decision can leave a small negative cash balance


def test_orders_wait_for_the_assets_own_session():
    dates = pd.bdate_range("2024-01-01", periods=6)
    close = np.array([[10.0, 20.0]] * 6)
    close[2:, 0] = 12.0  # asset 0 rises on day 2
    session = np.ones((6, 2), dtype=bool)
    session[1, 0] = False  # asset 0's exchange is closed on day 1 (holiday, price carried)
    inp = EngineInputs(dates, ["X", "Y"], close, close.copy(), session, np.array(["NSE", "NYSE"]),
                       np.full((6, 2), np.nan), np.full((6, 2), np.nan), np.full((6, 2), np.nan))
    w = pd.DataFrame([[0.5, 0.5]], index=dates[:1], columns=["X", "Y"])
    res = run_events(w, inp, ProportionalCostModel(0), EngineConfig(execution="close", sizing="decision",
                                                                     initial_nav=100.0))
    # X is bought on day 2 at 12 (not on the holiday at 10): 5 shares sized at decision cost 60
    assert res.weights.index[0] == dates[1] and res.weights.loc[dates[1], "X"] == 0
    assert res.weights.index[1] == dates[2]
    assert res.nav.iloc[-1] == pytest.approx(100.0 - 60.0 + 60.0 - 50.0 + 50.0)


def test_suspended_then_delisted_position_is_closed_at_its_last_price():
    dates = pd.bdate_range("2024-01-01", periods=30)
    close = np.full((30, 2), 10.0)
    close[5:, 1] = np.nan  # Y stops trading after day 4
    session = np.isfinite(close)
    inp = EngineInputs(dates, ["X", "Y"], close, close.copy(), session, np.array(["NYSE", "NYSE"]),
                       np.full((30, 2), np.nan), np.full((30, 2), np.nan), np.full((30, 2), np.nan))
    w = pd.DataFrame([[0.5, 0.5]], index=dates[:1], columns=["X", "Y"])
    res = run_events(w, inp, ProportionalCostModel(0), EngineConfig(execution="close", suspend_limit=10))
    assert res.forced_exits == [("Y", str(dates[14].date()))]
    assert res.nav.iloc[-1] == pytest.approx(1_000_000.0)


def test_engine_rejects_leverage_and_same_close_execution(synth_market, schedule):
    inp = EngineInputs.from_prices(synth_market.prices)
    with pytest.raises(ValueError):
        run_events(schedule * 2, inp, ProportionalCostModel(0))
    with pytest.raises(ValueError):
        EngineConfig(lag=0)


def test_higher_costs_lower_returns(synth_curated):
    d = synth_curated["B"]
    rows = decision_rows(len(d.dates), d.first_investable(), 21)
    w = target_schedule(d.returns, EqualWeight(), rows, d.eligible)
    inp = EngineInputs.from_curated(d)
    finals = [run_events(w, inp, MarketImpactCostModel().scaled(m)).nav.iloc[-1] for m in (0, 1, 2)]
    assert finals[0] > finals[1] > finals[2]


# --------------------------------------------------------------------------- strategies / runner
def test_strategies_only_buy_eligible_names():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, (300, 6))
    mask = np.array([True, False, True, True, False, True])
    hist = History(t=299, returns=r, features_now=None, prev_weights=np.zeros(6), date=pd.Timestamp("2024-01-01"),
                   eligible=mask)
    for s in (EqualWeight(), InverseVol(63), MinVariance(252, 0.4)):
        w = s.decide(hist)
        assert np.all(w[~mask] == 0) and w.sum() == pytest.approx(1.0), s.name
    none = History(t=299, returns=r, features_now=None, prev_weights=np.zeros(6), date=pd.Timestamp("2024-01-01"),
                   eligible=np.zeros(6, dtype=bool))
    assert EqualWeight().decide(none).sum() == 0


def test_runner_enforces_the_mask_even_for_a_buggy_strategy(synth_curated):
    class Greedy(EqualWeight):
        def decide(self, hist):
            return np.ones(hist.returns.shape[1])

    d = synth_curated["A"]
    rows = decision_rows(len(d.dates), d.first_investable(), 21)
    w = target_schedule(d.returns, Greedy(), rows, d.eligible)
    assert not (w.to_numpy() > 0)[~d.eligible.iloc[rows].to_numpy()].any()
    assert np.allclose(w.sum(axis=1), 1.0)


def test_strategy_family_sizes():
    assert len(strategy_family()) == 10 and len(strategy_family(quick=True)) == 4


# --------------------------------------------------------------------------- CPCV
def test_cpcv_split_and_path_combinatorics():
    splits = cpcv_splits(1000, 10, 2, purge=5, embargo=20)
    assert len(splits) == 45 and n_paths(10, 2) == 9
    table = path_assignment(10, 2)
    assert table.shape == (9, 10)
    for g in range(10):  # each split is used by exactly the paths of its two test groups
        assert len(set(table[:, g])) == 9
    sp = splits[0]  # test groups 0 and 1
    bounds = group_bounds(1000, 10)
    assert set(sp.test_idx) == set(range(bounds[0][0], bounds[1][1]))
    assert sp.train_idx.min() >= bounds[1][1] + 20  # embargo after the test block
    sp_mid = next(s for s in splits if s.test_groups == (4, 7))
    lo = bounds[4][0]
    assert not set(range(lo - 5, lo)) & set(sp_mid.train_idx)  # purged before the test block
    assert not set(sp_mid.test_idx) & set(sp_mid.train_idx)


def test_cpcv_selection_paths_cover_every_row():
    rng = np.random.default_rng(3)
    r = pd.DataFrame(rng.normal(0.0002, 0.01, (600, 4)), columns=list("abcd"))
    res = cpcv_select_best(r, 6, 2, purge=2, embargo=5)
    assert res.path_returns.shape == (600, n_paths(6, 2))
    for col in res.path_returns:
        row_src = [(res.path_returns[col].to_numpy() == r[c].to_numpy()) for c in r.columns]
        assert np.logical_or.reduce(row_src).all()


# --------------------------------------------------------------------------- statistics (calibration)
def test_psr_is_calibrated_under_the_null():
    rng = np.random.default_rng(0)
    ps = np.array([S.probabilistic_sharpe_ratio(rng.normal(0, 0.01, 750)) for _ in range(400)])
    assert 0.02 < (ps > 0.95).mean() < 0.09


def test_dsr_deflates_the_best_of_many_noise_strategies():
    rng = np.random.default_rng(1)
    hits_psr = hits_dsr = 0
    for _ in range(40):
        r = rng.normal(0, 0.01, (750, 50))
        srs = r.mean(0) / r.std(0, ddof=1)
        best = r[:, np.argmax(srs)]
        hits_psr += S.probabilistic_sharpe_ratio(best) > 0.95
        hits_dsr += S.deflated_sharpe_ratio(best, srs)["dsr"] > 0.95
    assert hits_psr >= 25 and hits_dsr <= 4


def test_pbo_separates_noise_from_skill():
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.01, (1000, 12))
    assert S.pbo_cscv(noise, 12, max_combinations=400)["pbo"] > 0.3
    skill = noise.copy()
    skill[:, 5] += 0.0015
    assert S.pbo_cscv(skill, 12, max_combinations=400)["pbo"] < 0.1


@pytest.mark.slow
def test_spa_size_and_power():
    rng = np.random.default_rng(3)
    p = [S.hansen_spa(rng.normal(0, 0.01, (2000, 8)), 300, seed=k)["p_consistent"] for k in range(100)]
    assert np.mean(np.array(p) < 0.05) <= 0.10
    d = rng.normal(0, 0.01, (2000, 8))
    d[:, 2] += 0.001
    assert S.hansen_spa(d, 500)["p_consistent"] < 0.05


def test_spa_detects_a_real_edge_quickly():
    rng = np.random.default_rng(4)
    d = rng.normal(0, 0.01, (1500, 5))
    d[:, 1] += 0.0015
    out = S.hansen_spa(d, 300)
    assert out["p_consistent"] < 0.05 and out["best"] == 1
    assert out["p_lower"] <= out["p_consistent"] <= out["p_upper"]
