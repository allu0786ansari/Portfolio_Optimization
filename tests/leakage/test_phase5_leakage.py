"""Phase 5 leakage: router training instances precede held-out instances; nothing touches the holdout."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("dimod")

from pfo import holdout  # noqa: E402
from pfo.router import benchmark as RB  # noqa: E402

pytestmark = pytest.mark.leakage


class _Fake:
    def __init__(self, end):
        dates = pd.bdate_range("2010-01-04", end)
        rng = np.random.default_rng(0)
        self.close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(dates), 150)), axis=0)), index=dates,
                                  columns=[f"T{i}" for i in range(150)])
        self.adv = self.close * 1e6

    @property
    def dates(self):
        return pd.DatetimeIndex(self.close.index)

    @property
    def returns(self):
        return self.close.pct_change(fill_method=None)


def test_split_dates_are_ordered_and_before_holdout():
    pr = RB.load_prereg()
    s = pr["instances"]["split"]
    assert pd.Timestamp(s["train_dates"][1]) < pd.Timestamp(s["heldout_dates"][0])
    assert pd.Timestamp(s["heldout_dates"][1]) < holdout.holdout_start()


def test_sampled_real_instances_respect_the_split():
    pr = RB.load_prereg()
    fake = _Fake("2026-06-30")
    for split in ("train", "heldout"):
        lo, hi = (pd.Timestamp(d) for d in pr["instances"]["split"][f"{split}_dates"])
        irs = RB.sample_instances(pr, split, fake, per_class=4, classes=("P1", "P2"))
        real = [i for i in irs if i.meta["source"].startswith("global_")]
        assert real, "expected some real instances"
        for i in real:
            d = pd.Timestamp(i.meta["source"].split("_")[1])
            assert lo <= d <= hi < holdout.holdout_start()


def test_month_ends_never_reach_the_holdout():
    fake = _Fake("2026-06-30")
    with pytest.raises(Exception, match="(?i)holdout"):
        from pfo.quantum.instances import windows_from

        windows_from(fake, [str((holdout.holdout_start() + pd.Timedelta(days=40)).date())])
