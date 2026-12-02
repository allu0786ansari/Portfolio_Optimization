"""Phase 7 system-scale leakage test (V6 in miniature): the whole Phase 3 pipeline - panel, walk-forward
signal book, every convex strategy - takes identical decisions on every date before a cut whether or not
it sees the rows after the cut."""

import argparse

import numpy as np
import pytest

from pfo.reports.phase3 import simulate_universe

pytestmark = pytest.mark.leakage


def test_pipeline_decisions_do_not_depend_on_future_rows(synth_curated, synth_raw):
    d = synth_curated["A"]
    args = argparse.Namespace(features="", seed=0, n_boot=20, miqp_time=2.0, rl_timesteps=0)
    cut = len(d.dates) - 130  # about half a year of "future" rows
    full = simulate_universe(d, synth_raw, args, rl=False)
    part = simulate_universe(d.until(cut), synth_raw, args, rl=False)
    checked = 0
    for name, sched in part["schedules"].items():
        if name.startswith("miqp"):  # wall-clock time-limited MIQP: not deterministic by construction
            continue
        common = sched.index.intersection(full["schedules"][name].index)
        assert len(common) > 5
        diff = (sched.loc[common].fillna(0) - full["schedules"][name].loc[common, sched.columns].fillna(0)).abs()
        assert float(np.nanmax(diff.to_numpy())) < 1e-9, name
        checked += 1
    assert checked >= 9
