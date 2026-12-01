"""Data-quality checks and repairs for one daily OHLCV series.

Every repair is counted and reported (``QualityReport``); nothing is silently
changed. Rules, in order:

1. rows on dates that are not sessions of the listing exchange are dropped
   (Yahoo occasionally emits weekend/holiday rows);
2. non-positive or missing prices become NaN; High/Low are made consistent
   with Open/Close;
3. **isolated spikes** (a move larger than ``spike_threshold`` that is
   reversed the next session to within ``revert_tolerance``) are bad ticks:
   the price is replaced by the geometric mean of its neighbours;
4. **unreversed extreme jumps** (|move| > ``jump_threshold``) in the first
   ``burn_in`` rows mean the start of the Yahoo history is unreliable (e.g.
   an unadjusted split): history before the jump is discarded. Later jumps
   beyond the threshold, and falls to ~1/k of the price (k = 2..10, an
   unadjusted split, e.g. -50%), are treated as **unadjusted corporate
   actions** and *neutralised*: earlier prices are multiplied and volumes
   divided by the jump factor (what a vendor split adjustment does, so
   traded value, returns before the break and liquidity ranks are
   unchanged). Example: Vedanta's 2026 demerger appears in Yahoo as a -65%
   day; shareholders received the demerged companies' shares, so booking it
   as a loss would be wrong. Large-cap one-day moves beyond +-60% are
   corporate actions in practice; the list is in the dataset card for review.
   Falls between ``flag_threshold`` and the threshold are kept as real moves
   and flagged (YESBANK 2020-03-05: -56%). Every jump starts a
   ``quarantine`` of ``quarantine_days`` sessions during which the curation
   layer makes the asset ineligible;
5. missing sessions inside the series' life are **gaps**; gaps up to
   ``max_fill`` sessions are forward-filled (marked ``filled``), longer gaps
   stay NaN (the asset is not tradable then);
6. a session is **stale** once the close has been unchanged for
   ``stale_run`` sessions in a row up to and including it (a causal count, so
   the flag never depends on later rows); the curation layer makes the asset
   ineligible while stale.

Only rule 3 (a spike is recognised by the next session's reversal) and rule 4
(burn-in truncation) use a later row. Both are applied when the raw history
is curated; ``tests/leakage`` checks that eligibility and prices at a date do
not change when the data after it is removed (beyond the one-session
spike-confirmation delay, which the decision lag covers).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from pfo import calendars

PRICE_COLS = ["Open", "High", "Low", "Close"]


@dataclass
class QualityReport:
    ticker: str
    exchange: str
    rows_in: int = 0
    off_calendar_dropped: int = 0
    nonpositive_prices: int = 0
    spikes_repaired: list[str] = field(default_factory=list)
    start_truncated_at: str | None = None
    jumps_flagged: list[str] = field(default_factory=list)
    jumps_neutralised: list[str] = field(default_factory=list)
    corporate_actions: list[str] = field(default_factory=list)
    gap_sessions_filled: int = 0
    gap_sessions_unfilled: int = 0
    off_calendar_dates: list[str] = field(default_factory=list)
    filled_gap_dates: list[str] = field(default_factory=list)
    stale_sessions: int = 0
    rows_out: int = 0
    first: str | None = None
    last: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def n_issues(self) -> int:
        return (self.off_calendar_dropped + self.nonpositive_prices + len(self.spikes_repaired)
                + int(self.start_truncated_at is not None) + len(self.jumps_flagged)
                + len(self.jumps_neutralised) + len(self.corporate_actions)
                + self.gap_sessions_filled + self.gap_sessions_unfilled + self.stale_sessions)


def _repair_spikes(close: pd.Series, spike_threshold: float, revert_tolerance: float) -> list[pd.Timestamp]:
    """Find isolated spikes on the close; returns their dates (caller repairs all price columns)."""
    c = close.to_numpy(dtype=float, copy=True)
    out = []
    for i in range(1, len(c) - 1):
        a, b, d = c[i - 1], c[i], c[i + 1]
        if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(d)):
            continue
        up = b / a - 1.0
        round_trip = d / a - 1.0
        if abs(up) > spike_threshold and abs(round_trip) < revert_tolerance:
            out.append(close.index[i])
            c[i] = np.sqrt(a * d)
    return out


def clean_ohlcv(
    df: pd.DataFrame,
    ticker: str,
    exchange: str,
    *,
    spike_threshold: float = 0.25,
    revert_tolerance: float = 0.05,
    jump_threshold: float = 0.6,
    flag_threshold: float = 0.4,
    burn_in: int = 60,
    max_fill: int = 5,
    stale_run: int = 5,
    quarantine_days: int = 21,
    split_tolerance: float = 0.03,
    known_events: list[tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, QualityReport]:
    """Return the cleaned series on the exchange's sessions plus a report.

    Output columns: Open, High, Low, Close, Volume, filled, stale, quarantine (bools).
    Index: every session of ``exchange`` from the first to the last valid close.
    """
    rep = QualityReport(ticker=ticker, exchange=exchange, rows_in=len(df))
    empty = pd.DataFrame(columns=[*PRICE_COLS, "Volume", "filled", "stale", "quarantine"])
    if df.empty:
        return empty, rep
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()

    sess = calendars.sessions(exchange, df.index.min(), df.index.max())
    on_cal = df.index.isin(sess)
    rep.off_calendar_dropped = int((~on_cal).sum())
    rep.off_calendar_dates = [str(d.date()) for d in df.index[~on_cal]]
    df = df.loc[on_cal]

    prices = df[PRICE_COLS].astype(float)
    bad = (prices <= 0) | prices.isna()
    rep.nonpositive_prices = int(((df[PRICE_COLS] <= 0).sum()).sum())
    prices = prices.mask(bad)
    # Fill a missing O/H/L from the close of the same day; drop days without a close.
    for col in ("Open", "High", "Low"):
        prices[col] = prices[col].fillna(prices["Close"])
    keep = prices["Close"].notna()
    prices, vol = prices.loc[keep], df["Volume"].astype(float).loc[keep].clip(lower=0).fillna(0.0)
    if prices.empty:
        return empty, rep

    for _ in range(2):  # a second pass catches spikes adjacent to a repaired one
        spikes = _repair_spikes(prices["Close"], spike_threshold, revert_tolerance)
        for d in spikes:
            i = prices.index.get_loc(d)
            assert isinstance(i, int)
            for col in PRICE_COLS:
                a, b = prices[col].iloc[i - 1], prices[col].iloc[i + 1]
                prices.iloc[i, prices.columns.get_loc(col)] = float(np.sqrt(a * b))
            rep.spikes_repaired.append(str(d.date()))
        if not spikes:
            break

    r = prices["Close"].pct_change(fill_method=None)

    def split_like(ratio: float) -> bool:
        return any(abs(ratio * k - 1.0) < split_tolerance for k in range(2, 11))

    # candidates: any move beyond the flag threshold (split-sized falls are caught there too)
    jumps = r[(r.abs() > flag_threshold).fillna(False)]
    known_days = {pd.Timestamp(d) for d, _ in known_events or []}
    breaks: list[pd.Timestamp] = []
    for d, v in jumps.items():
        if pd.Timestamp(d) in known_days:
            continue  # handled as a documented corporate action below
        pos = prices.index.get_loc(d)
        assert isinstance(pos, int)
        day = pd.Timestamp(d)
        ratio = 1.0 + float(v)
        corporate = abs(v) > jump_threshold or (v < -0.45 and split_like(ratio))
        if pos < burn_in:
            if corporate:
                rep.start_truncated_at = str(day.date())
            continue
        if corporate:
            before = prices.index < day
            prices.loc[before, PRICE_COLS] = prices.loc[before, PRICE_COLS] * ratio
            vol.loc[before] = vol.loc[before] / ratio
            rep.jumps_neutralised.append(f"{day.date()}:{v:+.0%}")
        else:
            rep.jumps_flagged.append(f"{day.date()}:{v:+.0%}")
        breaks.append(day)
    if rep.start_truncated_at is not None:
        cut = pd.Timestamp(rep.start_truncated_at)
        prices, vol = prices.loc[cut:], vol.loc[cut:]
        breaks = [b for b in breaks if b >= cut]

    # Documented corporate actions (e.g. demergers Yahoo leaves unadjusted): neutralise the
    # ex-date return whatever its size, unless the jump rule above already did.
    for date_str, note in known_events or []:
        day = pd.Timestamp(date_str)
        if day not in prices.index or day in breaks:
            continue
        pos = prices.index.get_loc(day)
        assert isinstance(pos, int)
        if pos == 0:
            continue
        ratio = float(prices["Close"].iloc[pos] / prices["Close"].iloc[pos - 1])
        before = prices.index < day
        prices.loc[before, PRICE_COLS] = prices.loc[before, PRICE_COLS] * ratio
        vol.loc[before] = vol.loc[before] / ratio
        rep.corporate_actions.append(f"{day.date()}:{ratio - 1:+.0%} ({note})")
        breaks.append(day)

    hi = prices.max(axis=1)
    lo = prices.min(axis=1)
    prices["High"], prices["Low"] = hi, lo

    life = calendars.sessions(exchange, prices.index.min(), prices.index.max())
    out = prices.reindex(life)
    out["Volume"] = vol.reindex(life)
    missing = out["Close"].isna()
    # Fill gaps of at most max_fill consecutive sessions.
    run_id = (~missing).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    fillable = missing & (run_len <= max_fill)
    filled_close = out["Close"].ffill()
    out.loc[fillable, PRICE_COLS] = np.repeat(filled_close[fillable].to_numpy()[:, None], 4, axis=1)
    out.loc[fillable, "Volume"] = 0.0
    out["filled"] = fillable
    rep.gap_sessions_filled = int(fillable.sum())
    rep.filled_gap_dates = [str(d.date()) for d in out.index[fillable.to_numpy()]]
    rep.gap_sessions_unfilled = int((missing & ~fillable).sum())

    c = out["Close"]
    same = c.eq(c.shift(1)) & c.notna() & ~out["filled"]
    grp = (~same).cumsum()
    run_so_far = same.astype(int).groupby(grp).cumsum()  # causal: counts only repeats up to t
    out["stale"] = same & (run_so_far >= stale_run - 1)
    rep.stale_sessions = int(out["stale"].sum())
    quarantine = pd.Series(False, index=out.index)
    for b in breaks:
        pos = int(out.index.searchsorted(b))
        quarantine.iloc[pos:pos + quarantine_days] = True
    out["quarantine"] = quarantine

    out.index.name = "date"
    rep.rows_out = int(out["Close"].notna().sum())
    rep.first, rep.last = str(out.index[0].date()), str(out.index[-1].date())
    return out, rep


def abdi_ranaldo_spread(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 63) -> pd.Series:
    """Rolling proportional bid-ask spread estimate (Abdi & Ranaldo, 2017).

    s^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})], eta = mid of log high/low. The
    estimate at t only uses pairs (t-1, t), so it is known at the close of t.
    """
    c = np.log(close)
    eta = (np.log(high) + np.log(low)) / 2.0
    prod = (c.shift(1) - eta.shift(1)) * (c.shift(1) - eta)
    s2 = 4.0 * prod.rolling(window, min_periods=max(10, window // 3)).mean()
    return pd.Series(np.sqrt(s2.clip(lower=0.0)), index=close.index)
