"""Checks on the REAL curated data (skipped until `pfo-download` + `pfo-curate` have run)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pfo.data.curate import load_curated
from pfo.data.universes import CURATED

ROOT = Path("data/curated")
pytestmark = pytest.mark.needs_data


def _load(key):
    if not (ROOT / CURATED[key].name / "card.json").exists():
        pytest.skip("curated data missing - run `tasks.ps1 data` then `tasks.ps1 curate`")
    return load_curated(key, ROOT)


@pytest.mark.parametrize("key", ["A", "B", "C"])
def test_real_curated_universe_is_usable(key):
    d = _load(key)
    k = d.card["k"]
    assert d.card["loaded"] >= 0.8 * d.card["pool_size"], d.card["missing_or_empty"]
    assert d.eligible.sum(axis=1).median() == k
    assert pd.Timestamp(d.card["first_investable"]) <= pd.Timestamp("2012-01-31")
    assert pd.Timestamp(d.card["last"]) >= pd.Timestamp.today().normalize() - pd.Timedelta(days=10)
    rets = d.returns.where(d.eligible.shift(1, fill_value=False))
    assert np.nanmax(np.abs(rets.to_numpy())) < 0.6  # no bad ticks left among eligible names


def test_real_calendars_have_no_exchange_holidays():
    a, b = _load("A"), _load("B")
    assert pd.Timestamp("2024-01-26") not in a.dates  # Republic Day (NSE closed)
    assert pd.Timestamp("2024-07-04") not in b.dates  # Independence Day (NYSE closed)


def test_real_global_universe_holds_both_regions_in_usd():
    c = _load("C")
    regions = c.assets["region"]
    last = c.eligible.iloc[-1]
    assert last[regions == "nifty"].sum() == 30 and last[regions == "sp500"].sum() == 30
    assert c.fx is not None and 40 < c.fx["USDINR_asof"].dropna().median() < 100


def test_nestle_bad_tick_from_phase0_is_handled():
    a = _load("A")
    q = a.quality.get("NESTLEIND.NS")
    if q is None:
        pytest.skip("NESTLEIND.NS not downloaded")
    assert q["spikes_repaired"] or q["start_truncated_at"], q
    r = a.close["NESTLEIND.NS"].pct_change(fill_method=None).abs()
    assert r.max() < 0.6
