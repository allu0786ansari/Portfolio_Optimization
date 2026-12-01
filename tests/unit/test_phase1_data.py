"""Phase 1 data platform: calendars, quality repairs, contracts, download layout, curation."""

import json

import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest

from pfo import calendars
from pfo.data import contracts
from pfo.data import download as D
from pfo.data.curate import load_curated, month_end_sessions
from pfo.data.quality import abdi_ranaldo_spread, clean_ohlcv
from pfo.data.universes import CURATED, NIFTY_POOL, NIFTY_V1, SP500_POOL, SP500_V1, exchange_of


# --------------------------------------------------------------------------- calendars
def test_exchange_close_times_in_utc_including_dst():
    nse = calendars.sessions("NSE", "2024-01-01", "2024-01-31")
    assert len(nse) == 22 and pd.Timestamp("2024-01-26") not in nse  # Republic Day
    assert calendars.close_times_utc("NSE", nse[:1]).iloc[0] == pd.Timestamp("2024-01-01 10:00", tz="UTC")
    ny = pd.DatetimeIndex(["2024-03-01", "2024-03-15"])  # before / after US DST start (Mar 10)
    closes = calendars.close_times_utc("NYSE", ny)
    assert closes.iloc[0].hour == 21 and closes.iloc[1].hour == 20


def test_union_calendar_and_decision_time():
    u = calendars.union_sessions(["NSE", "NYSE"], "2024-01-01", "2024-01-31")
    assert pd.Timestamp("2024-01-01") in u  # NSE open, NYSE closed (New Year)
    assert pd.Timestamp("2024-01-26") in u  # NYSE open, NSE closed
    dec = calendars.decision_times_utc("NYSE", u, ["NSE", "NYSE"])
    assert dec[pd.Timestamp("2024-01-01")].hour == 10  # only NSE traded
    assert dec[pd.Timestamp("2024-01-02")].hour == 21


def test_asof_align_never_uses_values_published_after_the_decision():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    values = pd.Series([1.0, 2.0, 3.0], index=dates)
    asof = calendars.series_asof_utc("NYSE", dates, delay_min=30)  # 21:30 UTC
    nse_dec = calendars.close_times_utc("NSE", dates)  # 10:00 UTC
    nyse_dec = calendars.close_times_utc("NYSE", dates)  # 21:00 UTC
    a = calendars.asof_align(values, asof, nse_dec)
    b = calendars.asof_align(values, asof, nyse_dec)
    assert np.isnan(a.iloc[0]) and a.iloc[1] == 1.0 and a.iloc[2] == 2.0
    assert b.tolist()[1:] == [1.0, 2.0]  # 21:30 publication > 21:00 decision
    on_time = calendars.asof_align(values, calendars.series_asof_utc("NYSE", dates), nyse_dec)
    assert on_time.tolist() == [1.0, 2.0, 3.0]  # published exactly at the decision instant: usable


def test_month_ends_come_from_the_exchange_calendar_not_the_data():
    ends = month_end_sessions(["NYSE"], pd.Timestamp("2024-01-02"), pd.Timestamp("2024-03-14"))
    assert list(ends) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]  # Mar 14 is not a month-end


# --------------------------------------------------------------------------- quality
def _series(exchange="NYSE", start="2020-01-01", n=300, seed=0):
    sess = calendars.sessions(exchange, start, pd.Timestamp(start) + pd.Timedelta(days=int(n * 1.6)))[:n]
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(sess)))
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6}, index=sess)


def test_isolated_bad_tick_is_repaired_and_reported():
    df = _series()
    df.iloc[150, :4] *= 1.8
    out, rep = clean_ohlcv(df, "X", "NYSE")
    assert rep.spikes_repaired == [str(df.index[150].date())]
    assert abs(out["Close"].iloc[150] / df["Close"].iloc[149] - 1) < 0.1


def test_real_crash_is_kept_but_flagged():
    df = _series()
    df.iloc[200:, :4] *= 0.44  # -56% and no reversal (YESBANK 2020-03-05)
    out, rep = clean_ohlcv(df, "X", "NYSE")
    assert rep.jumps_flagged and not rep.spikes_repaired and not rep.jumps_neutralised
    assert out["Close"].iloc[200] == pytest.approx(df["Close"].iloc[200])
    assert out["quarantine"].iloc[200]


@pytest.mark.parametrize("factor", [1.65, 0.35, 0.5])  # reverse split / demerger (Vedanta 2026) / 2:1 split
def test_corporate_action_like_jump_is_neutralised_and_quarantined(factor):
    df = _series()
    df.iloc[200:, :4] *= factor
    out, rep = clean_ohlcv(df, "X", "NYSE")
    assert len(rep.jumps_neutralised) == 1 and not rep.jumps_flagged
    r = out["Close"].pct_change(fill_method=None)
    assert abs(r.iloc[200]) < 0.05
    orig = df["Close"].pct_change(fill_method=None)
    assert np.allclose(r.iloc[1:200], orig.iloc[1:200])  # returns before the break unchanged
    value = out["Close"] * out["Volume"]
    assert np.allclose(value, df["Close"] * df["Volume"])  # traded value (liquidity rank) unchanged
    assert out["quarantine"].sum() == 21 and out["quarantine"].iloc[200]


def test_unadjusted_jump_in_burn_in_truncates_the_start():
    df = _series()
    df.iloc[:5, :4] *= 0.2  # unadjusted early history
    out, rep = clean_ohlcv(df, "X", "NYSE")
    assert rep.start_truncated_at == str(df.index[5].date())
    assert out.index[0] == df.index[5]


def test_gaps_off_calendar_rows_and_stale_runs():
    df = _series()
    df = df.drop(df.index[50:53])  # 3-session gap -> filled
    df = df.drop(df.index[100:110])  # 10-session gap -> left missing
    weekend = df.iloc[[20]].copy()
    weekend.index = [pd.Timestamp("2020-02-01")]  # a Saturday
    df = pd.concat([df, weekend]).sort_index()
    df.iloc[200:208, :4] = df.iloc[200, 3]  # 8 identical closes
    out, rep = clean_ohlcv(df, "X", "NYSE")
    assert rep.off_calendar_dropped == 1
    assert rep.gap_sessions_filled == 3 and rep.gap_sessions_unfilled == 10
    assert out["filled"].sum() == 3
    stale_days = out.index[out["stale"]]
    assert len(stale_days) == 4  # flagged from the 5th identical close on (causal count)
    assert not out["stale"].iloc[:204].any()


def test_spread_estimator_is_finite_and_nonnegative():
    df = _series(n=400)
    s = abdi_ranaldo_spread(df["High"], df["Low"], df["Close"])
    assert (s.dropna() >= 0).all() and s.notna().sum() > 300


# --------------------------------------------------------------------------- contracts
def test_raw_contract_rejects_bad_data():
    df = _series()
    contracts.validate_raw(df)
    bad = df.copy()
    bad.iloc[3, bad.columns.get_loc("Close")] = -1.0
    with pytest.raises(pe.SchemaErrors):
        contracts.validate_raw(bad)
    dup = pd.concat([df, df.iloc[[5]]])
    with pytest.raises(pe.SchemaErrors):
        contracts.validate_raw(dup)


def test_eligibility_contract_caps_k_and_requires_prices():
    idx = pd.bdate_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"A": [1.0, np.nan, 1.0], "B": 1.0, "C": 1.0}, index=idx)
    ok = pd.DataFrame({"A": [True, False, True], "B": True, "C": False}, index=idx)
    contracts.eligibility_contract(2, prices).validate(ok)
    with pytest.raises(pe.SchemaErrors):
        contracts.eligibility_contract(1, prices).validate(ok, lazy=True)
    unpriced = ok.copy()
    unpriced.iloc[1, 0] = True
    with pytest.raises(pe.SchemaErrors):
        contracts.eligibility_contract(2, prices).validate(unpriced, lazy=True)


# --------------------------------------------------------------------------- universes / download
def test_pools_contain_v1_names_and_former_members():
    assert set(NIFTY_V1) <= set(NIFTY_POOL) and set(SP500_V1) <= set(SP500_POOL)
    assert {"YESBANK.NS", "ZEEL.NS", "IDEA.NS"} <= set(NIFTY_POOL)
    assert {"GE", "INTC", "C", "T"} <= set(SP500_POOL)
    assert exchange_of("M&M.NS") == "NSE" and exchange_of("BRK-B") == "NYSE"
    assert CURATED["C"].k == 60 and CURATED["C"].exchanges == ["NSE", "NYSE"]


def test_download_writes_fx_and_macro_with_relative_manifest_keys(synth_raw):
    manifest = json.loads((synth_raw / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["members"] == "pool" and manifest["extras"] is True
    assert "fx/USDINR.parquet" in manifest["files"] and "macro/VIX.parquet" in manifest["files"]
    assert (synth_raw / "fx" / "USDINR.parquet").exists()
    assert (synth_raw / "benchmark_nifty50.parquet").exists()


def test_fresh_download_also_clears_fx_and_macro(tmp_path, monkeypatch):
    from pfo.data.synthetic import synthetic_fetcher

    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    fetch, _ = synthetic_fetcher("2018-01-01", "2019-06-01", n_per_region=3)
    (tmp_path / "macro").mkdir()
    (tmp_path / "macro" / "OLD.parquet").write_bytes(b"stale")
    D.download(["sp500"], tmp_path, start="2018-01-01", end="2019-06-01", fetch=fetch, pause=0)
    assert not (tmp_path / "macro" / "OLD.parquet").exists()
    assert (tmp_path / "macro" / "VIX.parquet").exists()


# --------------------------------------------------------------------------- curation
def test_curated_universes_respect_k_history_and_prices(synth_curated):
    for key, d in synth_curated.items():
        k = d.card["k"]
        n_elig = d.eligible.sum(axis=1)
        assert n_elig.max() <= k and n_elig.median() == k, key
        assert not (d.eligible & d.close.isna()).any().any()
        assert d.close.index.equals(d.calendar.index) and d.close.index.is_unique


def test_eligibility_is_monthly_and_needs_a_year_of_history(synth_curated):
    d = synth_curated["B"]
    first_valid = d.close.apply(lambda s: s.first_valid_index())
    first_elig = d.eligible.apply(lambda s: s.idxmax() if s.any() else pd.NaT)
    for t in d.tickers:
        if pd.notna(first_elig[t]):
            sessions_before = d.session.loc[first_valid[t]:first_elig[t], t].sum()
            assert sessions_before >= 252, t
    changes = d.eligible.astype(int).diff().abs().sum(axis=1)
    change_days = d.dates[changes.to_numpy() > 0]
    month_ends = set(month_end_sessions(["NYSE"], d.dates[0], d.dates[-1]))
    # membership changes only at month-ends; other changes come from a missing price or a stale run
    c = d.close
    for day in change_days[1:]:
        if day in month_ends:
            continue
        i = d.dates.get_loc(day)
        changed = d.eligible.iloc[i] != d.eligible.iloc[i - 1]
        for t in changed[changed].index:
            window = c[t].iloc[i - 2:i + 1]
            assert window.isna().any() or window.diff().eq(0).any(), (t, day)


def test_static_universe_differs_from_point_in_time(synth_curated):
    d = synth_curated["A"]
    ever = set(d.eligible.columns[d.eligible.any()])
    static = set(d.static_eligible.columns[d.static_eligible.any()])
    assert static != ever and len(static) == d.card["k"]


def test_global_universe_union_calendar_fx_and_carried_holidays(synth_curated):
    c = synth_curated["C"]
    assert c.base_currency == "USD" and c.fx is not None
    assert c.calendar["open_NSE"].all() is not True and (~c.calendar["open_NYSE"]).any()
    nse_name = next(t for t in c.tickers if t.endswith(".NS") and c.close[t].notna().sum() > 500)
    holidays = c.dates[~c.calendar["open_NSE"].to_numpy()]
    day = next(h for h in holidays if pd.notna(c.close.loc[h, nse_name]))
    assert not c.session.loc[day, nse_name]  # cannot trade on its exchange holiday
    a = synth_curated["A"]
    inr = a.close[nse_name].dropna()
    common = inr.index.intersection(c.close[nse_name].dropna().index)[100:110]
    implied = inr.loc[common] / c.close.loc[common, nse_name]
    assert np.allclose(implied, c.fx.loc[common, "USDINR_asof"], rtol=1e-9)


def test_dataset_card_hashes_and_round_trip(synth_curated, synth_raw):
    root = synth_raw.parent / "curated"
    d = load_curated("C", root)
    card = json.loads((root / "global" / "card.json").read_text(encoding="utf-8"))
    import hashlib

    for fname, sha in card["outputs_sha256"].items():
        assert hashlib.sha256((root / "global" / fname).read_bytes()).hexdigest() == sha
    assert card["limitations"] and card["inputs_sha256"]
    pd.testing.assert_frame_equal(d.eligible, synth_curated["C"].eligible, check_freq=False)
    assert d.card["first_investable"] == synth_curated["C"].card["first_investable"]


def test_calendar_beyond_published_holidays_falls_back_to_weekdays():
    """exchange_calendars publishes NSE holidays year by year; the platform must not crash at year end."""
    cap = calendars.coverage_end("NSE")
    assert calendars.coverage_end("NYSE") is None  # rule-based calendar, open-ended
    if cap is None:
        pytest.skip("installed exchange_calendars has no NSE bound")
    s = calendars.sessions("NSE", cap - pd.Timedelta(days=20), cap + pd.Timedelta(days=20))
    after = s[s > cap]
    assert len(after) > 0 and (after.day_of_week < 5).all()
    closes = calendars.close_times_utc("NSE", after)
    assert (closes.dt.hour == 10).all()
    ends = month_end_sessions(["NSE", "NYSE"], cap - pd.Timedelta(days=60), cap - pd.Timedelta(days=1))
    assert len(ends) >= 1  # month-end extension past the bound does not raise


def test_global_calendar_ends_where_every_exchange_has_reported(synth_raw, tmp_path):
    """Ragged edge: today's NSE close exists, today's NYSE close does not yet."""
    import shutil

    from pfo.data.curate import curate
    from pfo.data.universes import UNIVERSES

    raw = tmp_path / "raw"
    shutil.copytree(synth_raw, raw)
    for t in [*UNIVERSES["sp500"]["pool"], "^GSPC"]:
        name = "benchmark_sp500" if t == "^GSPC" else t
        f = raw / f"{name}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            df.iloc[:-3].to_parquet(f)  # US data stops 3 sessions earlier
    c = curate("C", raw, k_per_region=10)
    us_last = max(pd.read_parquet(raw / f"{t}.parquet").index.max() for t in UNIVERSES["sp500"]["pool"][:20])
    assert c.dates[-1] == pd.Timestamp(us_last).tz_localize(None).normalize()
    regions = c.assets["region"]
    assert c.eligible.iloc[-1][regions == "sp500"].sum() == 10


def test_benchmark_is_total_return_with_price_index_kept(synth_curated):
    b = synth_curated["B"]
    assert b.benchmark_price is not None
    years = len(b.dates) / 252
    tr = (b.benchmark.iloc[-1] / b.benchmark.iloc[0]) ** (1 / years)
    px = (b.benchmark_price.iloc[-1] / b.benchmark_price.iloc[0]) ** (1 / years)
    assert tr > px  # dividends
    assert "SPY" in b.card["benchmark"]["sp500"]
    c = synth_curated["C"]
    assert set(c.card["benchmark"]) == {"nifty", "sp500"}


def test_known_corporate_action_is_neutralised_even_when_small():
    df = _series()
    df.iloc[200:, :4] *= 0.6  # -40%: below the automatic threshold (a demerger, e.g. Tata Motors 2025)
    day = str(df.index[200].date())
    out, rep = clean_ohlcv(df, "TMPV.NS", "NYSE", known_events=[(day, "demerger")])
    assert len(rep.corporate_actions) == 1 and not rep.jumps_flagged
    assert abs(out["Close"].pct_change(fill_method=None).iloc[200]) < 0.05
    assert out["quarantine"].iloc[200:221].all()


def test_dead_ticker_costs_one_retry_not_four(monkeypatch):
    waits = []
    monkeypatch.setattr(D.time, "sleep", lambda s: waits.append(s))
    with pytest.raises(RuntimeError, match="no data"):
        D.fetch_with_retries(lambda t, s, e: pd.DataFrame(), "GONE.NS", "2020-01-01", "2021-01-01")
    assert waits == [2.0]


def test_renamed_and_delisted_tickers_are_handled():
    from pfo.data.universes import KNOWN_CORPORATE_ACTIONS, UNAVAILABLE

    assert {"LTM.NS", "TMPV.NS", "TMCV.NS"} <= set(NIFTY_POOL)
    assert not set(UNAVAILABLE) & (set(NIFTY_POOL) | set(SP500_POOL))
    assert "TMPV.NS" in KNOWN_CORPORATE_ACTIONS
