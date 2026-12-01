"""Phase 1 feature registry: versioning, caching, point-in-time macro joins."""

import json

import numpy as np
import pandas as pd
import pytest

from pfo.features import registry as R


def test_registry_lists_the_phase1_feature_sets():
    assert {"price_basic@v1", "risk_liquidity@v1", "macro@v1"} <= set(R.REGISTRY)


def test_changing_code_without_a_version_bump_is_rejected():
    def other(ctx, params):
        return pd.DataFrame()

    with pytest.raises(ValueError, match="bump the version"):
        R.register(R.FeatureSpec("macro", 1, "market", "changed", other))
    R.register(R.FeatureSpec("macro_test_tmp", 9, "market", "ok", other))  # new key is fine
    R.REGISTRY.pop("macro_test_tmp@v9")


def test_materialize_caches_and_records_hashes(synth_curated, synth_raw, tmp_path):
    ctx = R.FeatureContext(synth_curated["A"], synth_raw)
    df = R.materialize("risk_liquidity@v1", ctx, tmp_path)
    meta = json.loads((tmp_path / "nifty" / "risk_liquidity@v1.json").read_text(encoding="utf-8"))
    assert meta["code_sha"] == R.REGISTRY["risk_liquidity@v1"].code_sha and len(meta["data_sha"]) == 16
    again = R.materialize("risk_liquidity@v1", ctx, tmp_path)
    pd.testing.assert_frame_equal(df, again, check_freq=False)
    assert df.columns.nlevels == 2 and df.index.equals(synth_curated["A"].close.index)
    tensor = R.asset_tensor(df, synth_curated["A"].tickers)
    assert tensor.shape == (len(df), len(synth_curated["A"].tickers), 6)


def test_stale_cache_from_different_code_is_an_error(synth_curated, synth_raw, tmp_path):
    ctx = R.FeatureContext(synth_curated["B"], synth_raw)
    R.materialize("macro@v1", ctx, tmp_path)
    meta_path = tmp_path / "sp500" / "macro@v1.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["code_sha"] = "0" * 16
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different code"):
        R.materialize("macro@v1", ctx, tmp_path)


def test_macro_join_respects_publication_times(synth_curated, synth_raw):
    raw = R.load_macro_raw(synth_raw)
    vix, india = raw["VIX"][0], raw["INDIAVIX"][0]
    a = R.compute("macro@v1", R.FeatureContext(synth_curated["A"], synth_raw))  # decides 10:00 UTC
    b = R.compute("macro@v1", R.FeatureContext(synth_curated["B"], synth_raw))  # decides 20:00/21:00 UTC
    day = pd.Timestamp("2016-03-02")
    prev_us = vix.loc[: day - pd.Timedelta(days=1)].iloc[-1]
    assert a.loc[day, "vix"] == prev_us  # US close of the same day is 11 hours in the future
    assert b.loc[day, "vix"] == prev_us  # VIX settles 15 min after the NYSE close: not usable at it
    assert b.loc[day, "india_vix"] == india.loc[day]  # NSE closed 10:30 UTC: known by the US close
    assert a.loc[day, "india_vix"] == india.loc[: day - pd.Timedelta(days=1)].iloc[-1]


def test_asset_features_follow_the_curated_calendar(synth_curated, synth_raw):
    c = synth_curated["C"]
    df = R.compute("price_basic@v1", R.FeatureContext(c, synth_raw))
    assert df.index.equals(c.close.index)
    assert set(df.columns.get_level_values(1)) == set(c.tickers)
    assert np.isfinite(df["momentum_63d"].iloc[-1].dropna()).all()
