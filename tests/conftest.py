"""Shared fixtures. Synthetic data keeps every test runnable without downloads."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture(scope="session")
def synth_market():
    from pfo.data.market import make_synthetic_market

    return make_synthetic_market(n_assets=8, n_days=900, seed=7)


@pytest.fixture(scope="session")
def synth_raw(tmp_path_factory):
    """Phase 1 raw layout (pool equities on real NSE/NYSE calendars, benchmarks, FX, macro)."""
    from pfo.data.synthetic import write_synthetic_raw

    raw = tmp_path_factory.mktemp("p1") / "raw"
    write_synthetic_raw(raw, start="2014-01-01", end="2019-07-01", n_per_region=20, seed=11)
    return raw


@pytest.fixture(scope="session")
def synth_curated(synth_raw):
    """Curated universes A, B, C built from ``synth_raw`` (K = 10 per region to keep it small)."""
    from pfo.data.curate import curate, save_curated

    out = synth_raw.parent / "curated"
    data = {}
    for key in ("A", "B", "C"):
        data[key] = curate(key, synth_raw, k_per_region=10)
        save_curated(data[key], out)
    return data
