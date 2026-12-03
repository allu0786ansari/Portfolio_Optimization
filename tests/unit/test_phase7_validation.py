"""Phase 7: the one-time unlock guard, the unlock context and the validation statistics helpers."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from pfo import holdout
from pfo.reports import phase7 as P7


def test_prereg_is_committed_and_names_every_prediction():
    pre = json.loads(P7.PREREG.read_text(encoding="utf-8"))
    assert set(pre["predictions"]) == {"V1", "V2", "V3", "V4", "V5", "V6"}
    assert pre["holdout"]["start"] == str(holdout.holdout_start().date())
    assert len(P7.sha256(P7.PREREG)) == 64


def test_first_unlock_needs_explicit_confirmation(tmp_path):
    rec = tmp_path / "UNLOCK_RECORD.json"
    with pytest.raises(SystemExit, match="once"):
        P7.unlock_guard("a" * 64, rec, confirm=False)
    r = P7.unlock_guard("a" * 64, rec, confirm=True)
    assert r["reproduction"] is False and r["prereg_sha256"] == "a" * 64
    assert r["holdout_sha256"] == holdout.LOCK_SHA256


def test_second_unlock_is_a_reproduction_or_refused(tmp_path):
    rec = tmp_path / "UNLOCK_RECORD.json"
    rec.write_text(json.dumps(P7.unlock_guard("a" * 64, rec, confirm=True)), encoding="utf-8")
    again = P7.unlock_guard("a" * 64, rec)  # same pre-registration: allowed, labelled
    assert again["reproduction"] is True and "reproduced_utc" in again
    with pytest.raises(SystemExit, match="differs"):
        P7.unlock_guard("b" * 64, rec, confirm=True)  # a new analysis of the holdout is refused


def test_unlock_context_is_scoped_and_restores_the_lock(monkeypatch):
    monkeypatch.delenv("PFO_UNLOCK_HOLDOUT", raising=False)
    dates = pd.bdate_range("2025-10-01", "2026-01-30")
    assert dates[holdout.research_end(dates)] < holdout.holdout_start()
    with P7.unlocked():
        assert holdout.unlocked()
        assert holdout.research_end(dates) == len(dates) - 1
        holdout.assert_outside_holdout(dates)
        with P7.unlocked(False):  # nested re-lock (V6 truncated run)
            with pytest.raises(holdout.HoldoutViolation):
                holdout.assert_outside_holdout(dates)
        assert holdout.unlocked()
    assert "PFO_UNLOCK_HOLDOUT" not in os.environ
    with pytest.raises(holdout.HoldoutViolation):
        holdout.assert_outside_holdout(dates)


def test_rolling_sharpe_band_and_hold_rows():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2016-01-01", periods=1500)
    r = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    lo, hi, rs = P7.rolling_sharpe_band(r)
    assert lo < hi and len(rs) == len(r) - 251
    assert np.isnan(P7.rolling_sharpe_band(r.iloc[:100])[0])
    dates = pd.bdate_range("2025-11-20", "2026-12-04")
    a, b = P7._hold_rows(dates, "2025-12-01", "2026-11-30")
    assert dates[a] == pd.Timestamp("2025-12-01") and dates[b] == pd.Timestamp("2026-11-30")


def test_v6_max_separates_gated_and_reported():
    u = {"V6": {"strategies": {"min_var": {"max_abs_diff": 0.0, "gated": True},
                               "miqp_k10": {"max_abs_diff": 0.3, "gated": False}}}}
    assert P7.v6_max(u) == 0.0 and P7.v6_max(u, False) == 0.3

