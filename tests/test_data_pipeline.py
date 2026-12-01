"""Data-pipeline checks: v1 ticker config and the downloaded data snapshot."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import pytest

from data.config import ALL_TICKERS, NIFTY50_TICKERS, SP500_TICKERS

# ── Fixtures ─────────────────────────────────────────────────────

# ── Config tests ──────────────────────────────────────────────────

def test_ticker_lists_non_empty():
    assert len(NIFTY50_TICKERS) == 20, "Expected 20 Nifty50 tickers"
    assert len(SP500_TICKERS) == 20, "Expected 20 S&P500 tickers"
    assert len(ALL_TICKERS) == 40


def test_no_duplicate_tickers():
    assert len(ALL_TICKERS) == len(set(ALL_TICKERS)), "Duplicate tickers found"


def test_nifty_tickers_have_ns_suffix():
    for t in NIFTY50_TICKERS:
        assert t.endswith(".NS"), f"{t} should end with .NS for NSE"


# Feature computation is tested in tests/unit (pfo.features, Phase 0-1); the v1
# data/ingestion/feature_engineering.py was removed in Phase 2.


# ── File existence tests (run after pipeline executes) ────────────

def test_raw_data_files_exist():
    from data.config import RAW_DIR
    parquet_files = list(RAW_DIR.glob("*.parquet"))
    # Lenient check — at least some files should exist after running pfo-download
    # Skip this test if data hasn't been downloaded yet
    if len(parquet_files) == 0:
        pytest.skip("Raw data not downloaded yet — run pfo-download first")
    assert len(parquet_files) >= 5, f"Expected at least 5 Parquet files, found {len(parquet_files)}"


def test_fresh_download_manifest_is_consistent():
    """Every file listed in data/raw/_manifest.json exists and matches its SHA-256 (pfo-download)."""
    import hashlib
    import json

    from data.config import RAW_DIR
    manifest_path = RAW_DIR / "_manifest.json"
    if not manifest_path.exists():
        pytest.skip("Market data not downloaded - run `tasks.ps1 data` (pfo-download) first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["n_files"] >= 20
    assert not [t for t in manifest["failures"] if t.startswith("^")], "benchmark download failed"
    for fname, meta in manifest["files"].items():
        path = RAW_DIR / fname
        assert path.exists(), fname
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"], f"{fname} changed after download"
        df = pd.read_parquet(path)
        assert {"Open", "High", "Low", "Close", "Volume"} <= set(df.columns)
        assert df.index.is_monotonic_increasing and not df.index.has_duplicates
