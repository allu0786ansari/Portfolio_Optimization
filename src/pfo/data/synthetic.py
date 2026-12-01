"""Synthetic raw data in the ``pfo-download`` layout (offline tests, CI smoke runs).

Generates the full Phase 1 raw set - pool equities on the real NSE/NYSE
holiday calendars, benchmarks, FX and macro series - through the real
``pfo.data.download.download`` code path (a fake fetcher replaces Yahoo).
Built-in realism that the pipeline must cope with:

* staggered listings (IPOs) and **delistings** after a crash (survivorship);
* heterogeneous drifts, so today's largest names are yesterday's winners;
* injected faults: an isolated bad tick, a weekend row, a stale run, a gap.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from pfo import calendars
from pfo.data.universes import FX_SERIES, MACRO_SERIES, UNIVERSES, exchange_of

Fetcher = Callable[[str, str, str], pd.DataFrame]


def _ohlcv(close: np.ndarray, shares: np.ndarray, rng: np.random.Generator, index: pd.DatetimeIndex) -> pd.DataFrame:
    gap = rng.normal(0, 0.003, len(close))
    open_ = np.r_[close[0], close[:-1]] * (1 + gap)
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, len(close))))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, len(close))))
    return pd.DataFrame({"Open": open_, "High": hi, "Low": lo, "Close": close, "Volume": shares}, index=index)


def synthetic_fetcher(start: str = "2014-01-01", end: str = "2021-01-01", n_per_region: int = 40,
                      seed: int = 0) -> tuple[Fetcher, dict[str, list[str]]]:
    """Return (fetch function, pools used) generating a coherent synthetic market."""
    rng = np.random.default_rng(seed)
    data: dict[str, pd.DataFrame] = {}
    pools: dict[str, list[str]] = {}
    for region in ("nifty", "sp500"):
        spec = UNIVERSES[region]
        pool = list(spec["pool"][:n_per_region])
        pools[region] = pool
        ex = spec["exchange"]
        sess = calendars.sessions(ex, start, pd.Timestamp(end) - pd.Timedelta(days=1))
        n = len(sess)
        market = rng.standard_t(5, n) * 0.008
        rets = []
        for i, t in enumerate(pool):
            beta = rng.uniform(0.6, 1.4)
            mu = rng.normal(0.0004, 0.0006)
            r = mu + beta * market + rng.standard_t(4, n) * 0.012
            first = 0 if rng.random() < 0.7 else int(rng.integers(60, n // 2))
            last = n
            if i % 7 == 3:  # crash and delist in the second half
                last = int(rng.integers(n // 2, n - 60))
                r[last - 40:last] -= 0.02
            r = np.clip(r, -0.3, 0.3)
            close = 50.0 * np.cumprod(1 + r)
            shares = rng.lognormal(np.log(2e6), 0.3, n) * rng.uniform(0.3, 3.0)
            idx = sess[first:last]
            df = _ohlcv(close[first:last], shares[first:last], rng, idx)
            if i == 0:  # isolated bad tick
                df.iloc[len(df) // 2, :4] *= 1.8
            if i == 1:  # stale run of 7 identical closes
                j = len(df) // 3
                df.iloc[j:j + 7, :4] = df.iloc[j, 3]
            if i == 2:  # 3-session gap
                j = len(df) // 4
                df = df.drop(df.index[j:j + 3])
            if i == 4:  # off-calendar (weekend) row
                extra = df.iloc[[10]].copy()
                extra.index = [df.index[10] + pd.offsets.Week(weekday=5)]
                df = pd.concat([df, extra]).sort_index()
                df = df[~df.index.duplicated(keep="first")]
            data[t] = df
            rets.append(pd.Series(r, index=sess).iloc[first:last])
        bench_r = pd.concat(rets, axis=1, sort=True).reindex(sess).mean(axis=1).fillna(0.0)
        lvl = 1000 * np.cumprod(1 + bench_r.to_numpy())
        data[str(spec["benchmark_ticker"])] = _ohlcv(lvl, np.full(n, 1e8), rng, sess)
        tr = lvl * np.exp(np.arange(n) * 0.00006)  # + ~1.5%/yr dividends
        data[str(spec["benchmark_tr_ticker"])] = _ohlcv(tr, np.full(n, 1e7), rng, sess)

    bdays = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    fx = 60 * np.exp(np.cumsum(rng.normal(0.0001, 0.003, len(bdays))))
    data[FX_SERIES["USDINR"]["ticker"]] = _ohlcv(fx, np.zeros(len(bdays)), rng, bdays)
    for name, m in MACRO_SERIES.items():
        idx = bdays if m["asof"] == "fixed" else calendars.sessions(m["asof"], bdays[0], bdays[-1])
        base = {"VIX": 18, "INDIAVIX": 16, "US10Y": 2.5, "US3M": 1.0, "DXY": 95, "GOLD": 1500, "OIL": 60}[name]
        lvl = base * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
        data[m["ticker"]] = _ohlcv(lvl, np.zeros(len(idx)), rng, idx)

    def fetch(ticker: str, start_: str, end_: str) -> pd.DataFrame:
        if ticker not in data:
            # names outside the synthetic subset: return a short history (excluded by min-history rules)
            ex = exchange_of(ticker)
            idx = calendars.sessions(ex, pd.Timestamp(end) - pd.Timedelta(days=60), pd.Timestamp(end) - pd.Timedelta(days=1))
            return _ohlcv(np.full(len(idx), 10.0), np.full(len(idx), 1e4), np.random.default_rng(0), idx)
        return data[ticker].copy()

    return fetch, pools


def write_synthetic_raw(out_dir: Path, start: str = "2014-01-01", end: str = "2021-01-01",
                        n_per_region: int = 40, seed: int = 0) -> dict:
    """Write a synthetic raw dataset (pool equities, benchmarks, FX, macro) + manifest to ``out_dir``."""
    from pfo.data import download as D

    fetch, _ = synthetic_fetcher(start, end, n_per_region, seed)
    return D.download(["nifty", "sp500"], out_dir, start=start, end=end, fresh=True, fetch=fetch, pause=0.0)
