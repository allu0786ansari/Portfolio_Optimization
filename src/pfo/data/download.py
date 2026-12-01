"""Fresh market-data download (replaces v1 ``data/ingestion/fetch_data.py``).

v1 skipped any ticker whose file already existed ("Cache hit: loading from
disk"), so the data never refreshed, and its END_DATE was hard-coded. This
downloader:

* deletes the previous price files and re-downloads everything by default
  (``--resume`` keeps files that are already present and valid);
* downloads up to *today* from ``--start`` (default 2010-01-01);
* validates every series (enough rows, positive prices, no impossible jumps);
* writes ``data/raw/_manifest.json`` (time of download, library version,
  rows / first / last date / SHA-256 per file) so every result can be traced
  to an exact data snapshot.

File layout (Phase 1)::

    data/raw/<TICKER>.parquet            equities: the full candidate pool (v1 names included)
    data/raw/benchmark_<name>.parquet    index levels (^NSEI, ^GSPC)
    data/raw/benchmark_<name>_tr.parquet total-return proxies (NIFTYBEES.NS, SPY: adjusted ETF closes)
    data/raw/fx/<PAIR>.parquet           FX (USDINR) for the global USD universe
    data/raw/macro/<NAME>.parquet        macro series (VIX, rates, DXY, gold, oil)
    data/raw/_manifest.json              sha256 + rows + dates per file (keys are relative paths)

All files have columns Open, High, Low, Close, Volume (dividend/split-adjusted).
Equities and benchmarks stay flat in ``data/raw`` so the Phase 0 tools
(``pfo-v1-baseline``, legacy env) keep working on the v1 names.

Usage::

    pfo-download                          # fresh: both pools + benchmarks + FX + macro
    pfo-download --members v1 --no-extras # Phase 0 set only (20 + 20 names)
    pfo-download --universe sp500 --start 2015-01-01
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from pfo.data.universes import FX_SERIES, MACRO_SERIES, UNAVAILABLE, UNIVERSES, safe_name

Fetcher = Callable[[str, str, str], pd.DataFrame]
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
MIN_ROWS = 252
MAX_ABS_DAILY_RETURN = 0.6  # larger moves are almost always bad ticks / unadjusted splits


def yfinance_fetcher(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily OHLCV for one ticker from Yahoo Finance."""
    import yfinance as yf

    df = yf.Ticker(ticker).history(start=start, end=end, interval="1d", auto_adjust=True, actions=False)
    return df


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=COLUMNS)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    missing = [c for c in COLUMNS if c not in df.columns]
    for c in missing:
        df[c] = np.nan
    df = df[COLUMNS].copy()
    idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["Close"])


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty == valid)."""
    problems = []
    if len(df) < MIN_ROWS:
        problems.append(f"only {len(df)} rows (< {MIN_ROWS})")
    if (df["Close"] <= 0).any():
        problems.append("non-positive close prices")
    r = df["Close"].pct_change(fill_method=None).abs()
    if (r > MAX_ABS_DAILY_RETURN).any():
        worst = r.idxmax()
        problems.append(f"daily move {r.max():.0%} on {worst.date()} (bad tick or unadjusted split?)")
    return problems


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_with_retries(fetch: Fetcher, ticker: str, start: str, end: str, retries: int = 4,
                       backoff: float = 2.0, empty_retries: int = 1) -> pd.DataFrame:
    """Network errors are retried with exponential backoff; an empty answer (Yahoo's
    "possibly delisted") only ``empty_retries`` times, so a dead ticker costs ~2 s, not 30 s."""
    last: Exception | None = None
    empties = 0
    for attempt in range(1, retries + 1):
        try:
            df = _normalise(fetch(ticker, start, end))
            if not df.empty:
                return df
            empties += 1
            last = RuntimeError("no data (delisted or renamed ticker?)")
            if empties > empty_retries:
                break
        except Exception as exc:  # network errors, rate limits
            last = exc
        if attempt == retries:
            break
        wait = backoff ** attempt
        logger.warning(f"{ticker}: attempt {attempt}/{retries} failed ({last}); retrying in {wait:.0f}s")
        time.sleep(wait)
    raise RuntimeError(f"{ticker}: download failed: {last}")


def download(
    universes: list[str],
    out_dir: Path = Path("data/raw"),
    start: str = "2010-01-01",
    end: str | None = None,
    fresh: bool = True,
    fetch: Fetcher | None = None,
    pause: float = 0.3,
    members: str = "pool",
    extras: bool = True,
) -> dict:
    """Download universes + benchmarks (+ FX/macro) into ``out_dir`` and write the manifest.

    ``members``: ``"pool"`` (Phase 1 candidate pools incl. former members) or ``"v1"``.
    """
    if members not in ("pool", "v1"):
        raise ValueError("members must be 'pool' or 'v1'")
    fetch = fetch or yfinance_fetcher
    end = end or (date.today() + pd.Timedelta(days=1)).isoformat()  # yfinance's end is exclusive
    out_dir.mkdir(parents=True, exist_ok=True)
    if fresh:
        old = (list(out_dir.glob("*.parquet")) + list(out_dir.glob("fx/*.parquet"))
               + list(out_dir.glob("macro/*.parquet")) + list(out_dir.glob("_manifest.json")))
        for f in old:
            f.unlink()
        logger.info(f"fresh download: removed {len(old)} old files from {out_dir}")

    jobs: list[tuple[str, str, str]] = []  # (group, ticker, relative path)
    for u in universes:
        spec = UNIVERSES[u]
        names = spec["pool"] if members == "pool" else spec["tickers"]
        jobs += [(u, t, f"{safe_name(t)}.parquet") for t in names]
        jobs.append((u, str(spec["benchmark_ticker"]), f"benchmark_{spec['benchmark']}.parquet"))
        if extras:
            jobs.append((u, str(spec["benchmark_tr_ticker"]), f"benchmark_{spec['benchmark']}_tr.parquet"))
    if extras:
        (out_dir / "fx").mkdir(exist_ok=True)
        (out_dir / "macro").mkdir(exist_ok=True)
        jobs += [("fx", v["ticker"], f"fx/{k}.parquet") for k, v in FX_SERIES.items()]
        jobs += [("macro", v["ticker"], f"macro/{k}.parquet") for k, v in MACRO_SERIES.items()]

    files: dict[str, dict] = {}
    failures: dict[str, str] = {}
    logger.info(f"downloading {len(jobs)} series {start} -> {end} (about {len(jobs) // 40 + 1}-"
                f"{len(jobs) // 20 + 2} min; 'NOTE' lines are repaired or quarantined later by pfo-curate)")
    for k, (u, ticker, fname) in enumerate(jobs, 1):
        path = out_dir / fname
        if not fresh and path.exists():
            df = pd.read_parquet(path)
        else:
            try:
                df = fetch_with_retries(fetch, ticker, start, end)
            except RuntimeError as exc:
                failures[ticker] = str(exc)
                logger.warning(f"[{k:3d}/{len(jobs)}] {exc} - skipped")
                continue
            df.to_parquet(path)
            time.sleep(pause)
        problems = validate(df)
        files[fname] = {
            "ticker": ticker, "universe": u, "rows": int(len(df)),
            "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
            "sha256": _sha256(path), "problems": problems,
        }
        logger.info(f"[{k:3d}/{len(jobs)}] {ticker:>14}: {len(df):5d} rows {df.index[0].date()} -> "
                    f"{df.index[-1].date()}" + (f"  NOTE: {'; '.join(problems)}" if problems else ""))

    try:
        import yfinance

        yf_version = yfinance.__version__
    except Exception:
        yf_version = "n/a"
    manifest = {
        "downloaded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": "Yahoo Finance via yfinance (auto_adjust=True)",
        "yfinance_version": yf_version,
        "start": start, "end_exclusive": end, "universes": universes, "members": members,
        "extras": extras, "fresh": fresh,
        "n_files": len(files), "failures": failures,
        "not_downloaded": dict(UNAVAILABLE),  # known survivorship gaps (delisted / renamed)
        "files": files,
    }
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--universe", choices=["nifty", "sp500", "both"], default="both")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default=None, help="exclusive end date (default: tomorrow, i.e. include today)")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--resume", action="store_true", help="keep existing files instead of a fresh download")
    p.add_argument("--members", choices=["pool", "v1"], default="pool",
                   help="pool = Phase 1 candidate pools incl. former members (default); v1 = the 20+20 v1 names")
    p.add_argument("--no-extras", action="store_true", help="skip FX and macro series")
    a = p.parse_args(argv)
    universes = ["nifty", "sp500"] if a.universe == "both" else [a.universe]
    m = download(universes, Path(a.out), a.start, a.end, fresh=not a.resume,
                 members=a.members, extras=not a.no_extras)
    bad = {k: v["problems"] for k, v in m["files"].items() if v["problems"]}
    logger.info(f"wrote {m['n_files']} files + _manifest.json to {a.out}")
    if m["failures"]:
        logger.warning(f"{len(m['failures'])} series unavailable (excluded later): {list(m['failures'])}")
    if bad:
        logger.warning(f"{len(bad)} files have validation problems (see _manifest.json)")
    # Benchmarks and FX are mandatory; individual stocks and macro series may fail
    # (stocks are excluded by eligibility rules, macro features by the registry).
    fx_tickers = {v["ticker"] for v in FX_SERIES.values()}
    bench = {str(UNIVERSES[u]["benchmark_ticker"]) for u in universes}
    bench_failed = [t for t in m["failures"] if t in bench or t in fx_tickers]
    return 1 if bench_failed or m["n_files"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
