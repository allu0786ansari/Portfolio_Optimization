"""Phase 1 leakage suite: the data platform and the event engine are point-in-time.

Truncation tests: everything known at date *t* (curated prices, eligibility,
FX conversion, macro features, engine NAV) must be identical whether or not
data after *t* exists. Spike repair needs the next session to confirm a bad
tick, so curated rows are compared up to one session before the cut.
"""

import numpy as np
import pandas as pd
import pytest

from pfo.backtest.costs import MarketImpactCostModel
from pfo.backtest.events import EngineConfig, EngineInputs, run_events
from pfo.backtest.runner import decision_rows, target_schedule
from pfo.data.curate import curate
from pfo.features import registry as R
from pfo.strategies.classical import EqualWeight, MinVariance

pytestmark = pytest.mark.leakage

CUT = "2017-06-15"  # mid-month, mid-sample


@pytest.fixture(scope="module")
def truncated(synth_raw):
    return {k: curate(k, synth_raw, k_per_region=10, end=CUT) for k in ("A", "C")}


@pytest.mark.parametrize("key", ["A", "C"])
def test_curated_data_ignores_the_future(synth_curated, truncated, key):
    full, part = synth_curated[key], truncated[key]
    upto = part.dates[-2]  # one-session spike-confirmation delay
    for name in ("close", "open", "adv", "vol", "spread", "eligible", "session"):
        a = getattr(full, name).loc[:upto, part.tickers]
        b = getattr(part, name).loc[:upto]
        pd.testing.assert_frame_equal(a, b, check_freq=False, obj=f"{key}.{name}")
    if full.fx is not None:
        pd.testing.assert_frame_equal(full.fx.loc[:upto], part.fx.loc[:upto], check_freq=False)
    pd.testing.assert_series_equal(full.benchmark.loc[:upto], part.benchmark.loc[:upto], check_freq=False)


def test_macro_features_ignore_the_future(synth_curated, truncated, synth_raw, tmp_path):
    cut = pd.Timestamp(CUT)
    raw_cut = tmp_path / "raw"
    for sub in ("fx", "macro"):
        (raw_cut / sub).mkdir(parents=True)
        for f in (synth_raw / sub).glob("*.parquet"):
            df = pd.read_parquet(f)
            df.loc[pd.to_datetime(df.index).tz_localize(None) <= cut].to_parquet(raw_cut / sub / f.name)
    full = R.compute("macro@v1", R.FeatureContext(synth_curated["A"], synth_raw))
    part = R.compute("macro@v1", R.FeatureContext(truncated["A"], raw_cut))
    pd.testing.assert_frame_equal(full.loc[:cut], part.loc[:cut], check_freq=False)


def test_price_features_ignore_the_future(synth_curated, truncated, synth_raw):
    full = R.compute("risk_liquidity@v1", R.FeatureContext(synth_curated["A"], synth_raw))
    part = R.compute("risk_liquidity@v1", R.FeatureContext(truncated["A"], synth_raw))
    upto = truncated["A"].dates[-2]
    a = full.loc[:upto].reindex(columns=part.columns)
    pd.testing.assert_frame_equal(a, part.loc[:upto], check_freq=False)


@pytest.mark.parametrize("execution", ["open", "close"])
def test_event_engine_nav_ignores_the_future(synth_curated, execution):
    d = synth_curated["C"]
    rows = decision_rows(len(d.dates), d.first_investable(), 21)
    w = target_schedule(d.returns, MinVariance(126, 0.2), rows, d.eligible)
    inp = EngineInputs.from_curated(d)
    cfg = EngineConfig(execution=execution)
    full = run_events(w, inp, MarketImpactCostModel(), cfg)
    cut = len(d.dates) // 2
    future_scrambled = EngineInputs.from_curated(d)
    rng = np.random.default_rng(0)
    for arr in (future_scrambled.close, future_scrambled.open):
        arr[cut + 1:] = arr[cut + 1:] * rng.uniform(0.5, 1.5, arr[cut + 1:].shape)
    part = run_events(w, future_scrambled, MarketImpactCostModel(), cfg)
    upto = d.dates[cut]
    pd.testing.assert_series_equal(full.nav.loc[:upto], part.nav.loc[:upto])


def test_decisions_ignore_the_future(synth_curated):
    d = synth_curated["B"]
    rows = decision_rows(len(d.dates), d.first_investable(), 21)
    full = target_schedule(d.returns, MinVariance(252, 0.2), rows, d.eligible)
    cut = rows[len(rows) // 2]
    scrambled = d.returns.copy()
    scrambled.iloc[cut + 1:] = scrambled.iloc[cut + 1:].sample(frac=1.0, random_state=0).to_numpy()
    part = target_schedule(scrambled, MinVariance(252, 0.2), [r for r in rows if r <= cut], d.eligible)
    pd.testing.assert_frame_equal(full.loc[: d.dates[cut]], part)


def test_static_universe_is_flagged_as_look_ahead(synth_curated):
    """The survivorship comparison's 'static' universe uses the LAST date's liquidity ranking."""
    d = synth_curated["A"]
    rows = decision_rows(len(d.dates), d.first_investable(), 21)
    dyn = target_schedule(d.returns, EqualWeight(), rows, d.eligible)
    static = target_schedule(d.returns, EqualWeight(), rows, d.static_eligible)
    assert not dyn.equals(static)
    assert set(d.card["static_names"]) == set(d.static_eligible.columns[d.static_eligible.any()])
