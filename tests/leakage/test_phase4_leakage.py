"""Phase 4 leakage: benchmark instances never read data from the locked holdout."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dimod")

from pfo import holdout  # noqa: E402
from pfo.quantum import instances as I  # noqa: E402

pytestmark = pytest.mark.leakage


def test_prereg_dates_are_before_holdout():
    for ds in ("2019-06-28", "2023-06-30"):
        assert pd.Timestamp(ds) < holdout.holdout_start()


def test_real_windows_refuse_holdout_dates(monkeypatch, tmp_path):
    dates = pd.bdate_range("2023-01-02", holdout.holdout_start() + pd.Timedelta(days=60))
    rng = np.random.default_rng(0)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(dates), 4)), axis=0)), index=dates,
                         columns=list("ABCD"))

    class Fake:
        def __init__(self):
            self.close = close
            self.adv = close * 1e6

        @property
        def dates(self):
            return pd.DatetimeIndex(close.index)

        @property
        def returns(self):
            return close.pct_change(fill_method=None)

    import pfo.data.curate as cur

    monkeypatch.setattr(cur, "load_curated", lambda name, root: Fake())
    ok = I.real_windows(tmp_path, ["2024-06-28"])
    assert len(ok) == 1 and ok[0].x.shape == (252, 4) and np.isfinite(ok[0].x).all()
    with pytest.raises(Exception, match="(?i)holdout"):
        I.real_windows(tmp_path, [str((holdout.holdout_start() + pd.Timedelta(days=30)).date())])
