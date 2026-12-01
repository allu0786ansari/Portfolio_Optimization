"""Exchange calendars and point-in-time (as-of) timestamps.

Every observation in the data platform carries the UTC instant at which it
became knowable (``asof_utc``). For exchange-traded prices that is the
session close of the exchange on that date (DST and early closes included,
from ``exchange_calendars``). A decision for a universe is taken at the close
of its decision exchange; only data with ``asof_utc <= decision_time`` may be
used. This is what prevents, e.g., an NSE decision at 10:00 UTC from using the
same day's US VIX, which is only known at 21:00 UTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import exchange_calendars as xc
import numpy as np
import pandas as pd
from loguru import logger


@dataclass(frozen=True)
class Exchange:
    code: str
    calendar: str  # exchange_calendars code
    currency: str
    tz: str


EXCHANGES: dict[str, Exchange] = {
    # NSE and BSE share the same trading holidays; exchange_calendars ships BSE as XBOM.
    "NSE": Exchange("NSE", "XBOM", "INR", "Asia/Kolkata"),
    "NYSE": Exchange("NYSE", "XNYS", "USD", "America/New_York"),
}

# Non-exchange series (FX, futures) get a fixed conservative publication time.
FIXED_ASOF_UTC_HOUR = 23


@lru_cache(maxsize=16)
def _calendar(code: str, start: str, end: str) -> xc.ExchangeCalendar:
    return xc.get_calendar(EXCHANGES[code].calendar, start=start, end=end)


@lru_cache(maxsize=4)
def coverage_end(code: str) -> pd.Timestamp | None:
    """Last date with holiday data in the installed ``exchange_calendars`` (None = rule-based, open-ended).

    XBOM (NSE/BSE) holidays are published year by year: exchange_calendars
    4.13 knows them to 2026-12-31. Past that date sessions are approximated by
    weekdays (with a warning) until the package is upgraded.
    """
    bound = type(xc.get_calendar(EXCHANGES[code].calendar)).bound_max()
    return None if bound is None else pd.Timestamp(bound).tz_localize(None).normalize()


def _bounds(code: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[str, str]:
    # exchange_calendars needs explicit bounds outside its default 20-year window
    lo, hi = start - pd.Timedelta(days=10), end + pd.Timedelta(days=10)
    cap = coverage_end(code)
    if cap is not None:
        hi = min(hi, cap)
        lo = min(lo, hi)
    return str(lo.date()), str(hi.date())


def _beyond_coverage(code: str, end: pd.Timestamp) -> pd.Timestamp | None:
    cap = coverage_end(code)
    return cap if cap is not None and end > cap else None


def sessions(exchange: str, start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    """Trading sessions (timezone-naive dates) of ``exchange`` in [start, end]."""
    s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    cap = _beyond_coverage(exchange, e)
    known_end = min(e, cap) if cap is not None else e
    out = pd.DatetimeIndex([])
    if s <= known_end:
        cal = _calendar(exchange, *_bounds(exchange, s, known_end))
        got = cal.sessions_in_range(s, known_end)
        out = pd.DatetimeIndex(got.tz_localize(None) if got.tz is not None else got)
    if cap is not None:
        extra = pd.bdate_range(max(s, cap + pd.Timedelta(days=1)), e)
        if len(extra):
            logger.warning(f"{exchange}: no holiday data after {cap.date()} in exchange_calendars "
                           f"{xc.__version__}; treating weekdays as sessions (upgrade the package)")
            out = out.append(extra)
    return pd.DatetimeIndex(out, name="date")


def close_times_utc(exchange: str, dates: pd.DatetimeIndex) -> pd.Series:
    """UTC close instant for each session date (NaT for non-sessions)."""
    if len(dates) == 0:
        return pd.Series([], dtype="datetime64[ns, UTC]")
    dates = pd.DatetimeIndex(dates)
    cap = _beyond_coverage(exchange, dates.max())
    known = dates[dates <= cap] if cap is not None else dates
    out = pd.Series(pd.NaT, index=dates, dtype="datetime64[ns, UTC]")
    if len(known):
        cal = _calendar(exchange, *_bounds(exchange, known.min(), known.max()))
        closes = cal.closes
        closes.index = pd.DatetimeIndex(closes.index.tz_localize(None) if closes.index.tz is not None
                                        else closes.index)
        got = closes.reindex(known)
        out.loc[known] = pd.to_datetime(got.to_numpy(), utc=True)
        if cap is not None:
            last_close = pd.Timestamp(closes.dropna().iloc[-1])
            offset = last_close - last_close.normalize()
            later = dates[(dates > cap) & (dates.day_of_week < 5)]
            out.loc[later] = later.tz_localize("UTC") + offset
    elif cap is not None:
        cal = _calendar(exchange, *_bounds(exchange, cap - pd.Timedelta(days=30), cap))
        last_close = pd.Timestamp(cal.closes.dropna().iloc[-1])
        offset = last_close - last_close.normalize()
        later = dates[dates.day_of_week < 5]
        out.loc[later] = later.tz_localize("UTC") + offset
    out.name = "close_utc"
    return out


def fixed_asof_utc(dates: pd.DatetimeIndex, hour: int = FIXED_ASOF_UTC_HOUR) -> pd.Series:
    """As-of time for series without an exchange session (FX, futures)."""
    ts = pd.DatetimeIndex(dates).tz_localize("UTC") + pd.Timedelta(hours=hour)
    return pd.Series(ts, index=dates, name="asof_utc")


def union_sessions(exchanges: list[str], start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DatetimeIndex:
    out = None
    for ex in exchanges:
        s = sessions(ex, start, end)
        out = s if out is None else out.union(s)
    assert out is not None
    return pd.DatetimeIndex(out, name="date")


def series_asof_utc(kind: str, dates: pd.DatetimeIndex, delay_min: int = 0) -> pd.Series:
    """As-of instants for a series published on ``kind`` ('NSE', 'NYSE' or 'fixed'), plus a delay."""
    if kind == "fixed":
        out = fixed_asof_utc(dates)
    else:
        # Off-session rows (rare vendor rows on holidays) are treated as known at the fixed hour.
        out = close_times_utc(kind, dates).fillna(fixed_asof_utc(dates))
    return out + pd.Timedelta(minutes=delay_min)


def asof_align(values: pd.Series | pd.DataFrame, asof_utc: pd.Series,
               decision_utc: pd.Series) -> pd.Series | pd.DataFrame:
    """Point-in-time join: for each decision instant, the latest row with ``asof_utc <= decision``.

    ``values`` and ``asof_utc`` share an index (the series' own dates). The
    result is indexed like ``decision_utc``. Rows never known yet are NaN.
    """
    asof = pd.Series(pd.to_datetime(asof_utc, utc=True).to_numpy(), index=asof_utc.index)
    order = np.argsort(asof.to_numpy(), kind="stable")
    t_sorted = asof.to_numpy()[order]
    dec = pd.to_datetime(decision_utc, utc=True).to_numpy()
    pos = np.searchsorted(t_sorted, dec, side="right") - 1
    vals = values.loc[asof.index].iloc[order]
    picked = vals.iloc[np.clip(pos, 0, None)]
    if isinstance(picked, pd.DataFrame):
        picked = picked.copy()
        picked.index = decision_utc.index
        picked.loc[pos < 0] = np.nan
        return picked
    out = pd.Series(picked.to_numpy(dtype=float), index=decision_utc.index, name=values.name)
    out[pos < 0] = np.nan
    return out


def decision_times_utc(decision_exchange: str, dates: pd.DatetimeIndex, members: list[str]) -> pd.Series:
    """Decision instant per calendar date: the latest member-exchange close on that date.

    For a single-exchange universe this is that exchange's close. For a
    multi-exchange universe on the union calendar, a date on which only one
    exchange trades uses that exchange's close.
    """
    frames = [close_times_utc(ex, dates) for ex in members]
    df = pd.concat(frames, axis=1)
    out = df.max(axis=1)
    # dates where no member traded fall back to the decision exchange's nominal close hour
    if out.isna().any():
        fallback = close_times_utc(decision_exchange, dates).ffill().bfill()
        out = out.fillna(fallback)
    return pd.Series(pd.to_datetime(out, utc=True), index=dates, name="decision_utc")
