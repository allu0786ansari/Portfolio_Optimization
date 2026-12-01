"""Curated universes A / B / C with point-in-time eligibility (``pfo-curate``).

Input: the raw layout written by ``pfo-download``. Output, per universe,
``data/curated/<name>/``::

    close/open/high/low.parquet    T x N prices in the BASE currency
    volume.parquet                 shares traded (0 on non-session days)
    adv.parquet                    63-session median traded value, base currency
    vol.parquet                    63-session daily volatility of log returns
    spread.parquet                 Abdi-Ranaldo proportional spread estimate
    session.parquet                True where the asset's exchange is open
    eligible.parquet               PIT membership & priced & not stale & not quarantined
    static_eligible.parquet        naive "today's top-K" universe (survivorship demo)
    benchmark.parquet              total-return benchmark (ETF proxy) + price index, base currency
    calendar.parquet               decision_utc + per-exchange session flags
    assets.parquet                 ticker -> exchange, currency, region
    fx.parquet                     as-of FX used for conversion (universe C)
    quality.json, card.json        data-quality report and dataset card (hashes)

Rules
-----
* Calendar: the listing exchange's sessions (A, B) or the union of NSE and
  NYSE sessions (C), ending on the last date every exchange has reported
  (a run at 11:00 UTC has today's NSE close but not today's NYSE close). On a date where an asset's exchange is closed its price
  is carried (return 0) and it cannot trade; dates are never dropped.
* Every value is point-in-time: FX is joined as of the decision instant
  (``pfo.calendars``), so an NSE price is converted with the last FX fix
  published before the decision, not the same day's later fix.
* Eligibility on each month-end: the ``k_per_region`` most liquid names of
  each regional pool by trailing ADV, among names with at least
  ``min_history`` sessions of history, a current price and no stale run -
  computed only from data up to that date, held until the next month-end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

from pfo import calendars
from pfo.data import contracts
from pfo.data.quality import abdi_ranaldo_spread, clean_ohlcv
from pfo.data.universes import (
    CURATED,
    FX_SERIES,
    KNOWN_CORPORATE_ACTIONS,
    UNAVAILABLE,
    UNIVERSES,
    CuratedSpec,
    exchange_of,
    safe_name,
)

if TYPE_CHECKING:
    from pfo.data.market import MarketData

PANELS = ("close", "open", "high", "low", "volume", "adv", "vol", "spread")
MASKS = ("session", "eligible", "static_eligible")
LIMITATIONS = (
    "Pools contain current and former index members that are still listed on Yahoo Finance; "
    "fully delisted or merged companies are missing, so survivorship bias is reduced, not removed. "
    "Eligibility is a liquidity-ranked proxy for index membership, not the official constituent list. "
    "Prices are Yahoo split/dividend-adjusted closes; volumes are split-adjusted shares."
)


@dataclass
class CuratedData:
    key: str
    name: str
    base_currency: str
    close: pd.DataFrame
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame
    adv: pd.DataFrame
    vol: pd.DataFrame
    spread: pd.DataFrame
    session: pd.DataFrame
    eligible: pd.DataFrame
    static_eligible: pd.DataFrame
    benchmark: pd.Series  # total return (ETF proxy) in base currency
    calendar: pd.DataFrame
    assets: pd.DataFrame
    fx: pd.DataFrame | None = None
    benchmark_price: pd.Series | None = None  # price index (no dividends), for reference
    card: dict = field(default_factory=dict)
    quality: dict = field(default_factory=dict)

    @property
    def returns(self) -> pd.DataFrame:
        return self.close.pct_change(fill_method=None)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.close.index)

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def first_investable(self, min_names: int | None = None) -> int:
        """First row with at least ``min_names`` (default K/2) eligible names."""
        need = min_names if min_names is not None else max(2, int(self.card.get("k", 2)) // 2)
        ok = np.flatnonzero(self.eligible.sum(axis=1).to_numpy() >= need)
        if len(ok) == 0:
            raise ValueError(f"{self.name}: never {need} eligible names")
        return int(ok[0])

    def until(self, last_row: int) -> CuratedData:
        """Rows 0..last_row of every panel (all curated values are causal, so this is a valid past view)."""
        sl = slice(0, last_row + 1)
        out = CuratedData(
            key=self.key, name=self.name, base_currency=self.base_currency,
            **{n: getattr(self, n).iloc[sl] for n in (*PANELS, *MASKS)},
            benchmark=self.benchmark.iloc[sl], calendar=self.calendar.iloc[sl], assets=self.assets,
            fx=None if self.fx is None else self.fx.iloc[sl], card=dict(self.card), quality=self.quality,
            benchmark_price=None if self.benchmark_price is None else self.benchmark_price.iloc[sl],
        )
        out.card["truncated_at"] = str(self.dates[last_row].date())
        return out

    def to_market(self) -> MarketData:
        from pfo.data.market import MarketData

        return MarketData(name=self.name, prices=self.close, benchmark=self.benchmark,
                          currency=self.base_currency)


# --------------------------------------------------------------------- helpers
def _read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df.sort_index()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _per_asset_stats(clean: pd.DataFrame, window: int) -> pd.DataFrame:
    """Own-session statistics (local currency); all trailing, known at the close."""
    c = clean["Close"]
    logret = np.log(c).diff()
    traded_value = (c * clean["Volume"]).where(clean["Volume"] > 0)
    stats = pd.DataFrame(index=clean.index)
    stats["vol"] = logret.rolling(window, min_periods=window // 2).std()
    stats["adv_local"] = traded_value.rolling(window, min_periods=window // 3).median()
    stats["spread"] = abdi_ranaldo_spread(clean["High"], clean["Low"], c, window).clip(1e-4, 0.05)
    stats["history"] = c.notna().cumsum()
    return stats


def _to_calendar(s: pd.Series, own_sessions: pd.DatetimeIndex, calendar: pd.DatetimeIndex) -> pd.Series:
    """Carry own-session values over non-session calendar dates (label-based: NaN gaps stay NaN)."""
    s = s.reindex(own_sessions)
    out = s.reindex(calendar, method="ffill")
    if len(own_sessions):
        out[calendar < own_sessions[0]] = np.nan
        out[calendar > own_sessions[-1]] = np.nan
    return out


def month_end_sessions(exchanges: list[str], first: pd.Timestamp, last: pd.Timestamp) -> pd.DatetimeIndex:
    """Last session of each calendar month, from the EXCHANGE calendar (not from the data).

    Using the data's last date would make the final, possibly mid-month, day of
    a download look like a month-end and change eligibility when more data
    arrives - a live/backtest inconsistency.
    """
    ext = calendars.union_sessions(exchanges, first, last + pd.offsets.MonthEnd(0))
    s = pd.Series(ext, index=ext)
    ends = pd.DatetimeIndex(s.groupby([ext.year, ext.month]).max().to_numpy())
    return ends[ends <= last]


def pit_eligibility(
    adv_base: pd.DataFrame,
    history: pd.DataFrame,
    priced: pd.DataFrame,
    stale: pd.DataFrame,
    regions: dict[str, str],
    k_per_region: int,
    min_history: int,
    rebal: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Top-K by ADV per region on each ``rebal`` date (data up to that date only), held until the next one."""
    dates = adv_base.index
    current: set[str] = set()
    rebal_set = set(rebal)
    by_region: dict[str, list[str]] = {}
    for t, r in regions.items():
        by_region.setdefault(r, []).append(t)
    rows = []
    for d in dates:
        if d in rebal_set:
            ok = (history.loc[d] >= min_history) & priced.loc[d] & ~stale.loc[d] & adv_base.loc[d].notna()
            current = set()
            for _, names in by_region.items():
                cand = adv_base.loc[d, names][ok[names]]
                current |= set(cand.sort_values(ascending=False).index[:k_per_region])
        rows.append([t in current for t in adv_base.columns])
    member = pd.DataFrame(rows, index=dates, columns=adv_base.columns)
    return member & priced & ~stale


# --------------------------------------------------------------------- curate
def curate(
    spec: CuratedSpec | str,
    raw_dir: Path = Path("data/raw"),
    *,
    min_history: int = 252,
    liq_window: int = 63,
    k_per_region: int | None = None,
    start: str | None = None,
    end: str | None = None,
) -> CuratedData:
    spec = CURATED[spec] if isinstance(spec, str) else spec
    k = k_per_region or spec.k_per_region
    logger.info(f"curating {spec.key} ({spec.name}): regions={spec.regions} K/region={k} base={spec.base_currency}")

    cleaned: dict[str, pd.DataFrame] = {}
    meta: dict[str, dict] = {}
    quality: dict[str, dict] = {}
    inputs: dict[str, str] = {}
    missing: list[str] = []
    for region in spec.regions:
        u = UNIVERSES[region]
        for t in u["pool"]:
            path = raw_dir / f"{safe_name(t)}.parquet"
            if not path.exists():
                missing.append(t)
                continue
            raw = _read_raw(path)
            contracts.validate_raw(raw.dropna(subset=["Close"]))
            if start:
                raw = raw.loc[pd.Timestamp(start):]
            if end:
                raw = raw.loc[:pd.Timestamp(end)]
            ex = exchange_of(t)
            clean, rep = clean_ohlcv(raw, t, ex, known_events=KNOWN_CORPORATE_ACTIONS.get(t))
            quality[t] = rep.to_dict()
            if clean["Close"].notna().sum() < 20:
                missing.append(t)
                continue
            cleaned[t] = clean
            inputs[path.name] = _sha256(path)
            meta[t] = {"exchange": ex, "currency": "INR" if ex == "NSE" else "USD", "region": region}
    if not cleaned:
        raise FileNotFoundError(f"no raw files for {spec.name} under {raw_dir}; run pfo-download first")

    first = min(c.index[0] for c in cleaned.values())
    # Ragged edge: end at the last date for which EVERY exchange has reported (e.g. a run at
    # 11:00 UTC has today's NSE close but not yet today's NYSE close).
    last_by_exchange: dict[str, pd.Timestamp] = {}
    for t, c in cleaned.items():
        ex = meta[t]["exchange"]
        last_by_exchange[ex] = max(last_by_exchange.get(ex, c.index[-1]), c.index[-1])
    last = min(last_by_exchange.values())
    calendar = calendars.union_sessions(spec.exchanges, first, last)
    decision_utc = calendars.decision_times_utc(spec.decision_exchange, calendar, spec.exchanges)

    # FX: base per local unit, joined as of the decision instant.
    fx_frame = None
    to_base: dict[str, pd.Series] = {}
    for ccy in sorted({m["currency"] for m in meta.values()}):
        if ccy == spec.base_currency:
            to_base[ccy] = pd.Series(1.0, index=calendar)
            continue
        if {ccy, spec.base_currency} != {"INR", "USD"}:
            raise ValueError(f"no FX series for {ccy}->{spec.base_currency}")
        fx_path = raw_dir / "fx" / "USDINR.parquet"
        if not fx_path.exists():
            raise FileNotFoundError(f"{fx_path} missing: universe {spec.key} needs FX (pfo-download with extras)")
        fx_raw = _read_raw(fx_path)["Close"].astype(float)
        fx_raw = fx_raw[fx_raw > 0].dropna()
        inputs["fx/USDINR.parquet"] = _sha256(fx_path)
        asof = calendars.series_asof_utc(FX_SERIES["USDINR"]["asof"], pd.DatetimeIndex(fx_raw.index))
        usdinr = calendars.asof_align(fx_raw, asof, decision_utc)
        assert isinstance(usdinr, pd.Series)
        usdinr = usdinr.ffill()
        factor = 1.0 / usdinr if spec.base_currency == "USD" else usdinr
        to_base[ccy] = factor
        fx_frame = pd.DataFrame({"USDINR_asof": usdinr, "to_base_INR": factor})

    cols: dict[str, dict[str, pd.Series]] = {p: {} for p in (*PANELS, "history", "stale", "session")}
    for t, clean in cleaned.items():
        own = pd.DatetimeIndex(clean.index)
        stats = _per_asset_stats(clean, liq_window)
        fx = to_base[meta[t]["currency"]]
        for col in ("Close", "Open", "High", "Low"):
            cols[col.lower()][t] = _to_calendar(clean[col], own, calendar) * fx
        sess_flag = pd.Series(calendar.isin(own), index=calendar)
        vol_shares = _to_calendar(clean["Volume"], own, calendar).where(sess_flag, 0.0)
        cols["volume"][t] = vol_shares
        cols["adv"][t] = _to_calendar(stats["adv_local"], own, calendar) * fx
        cols["vol"][t] = _to_calendar(stats["vol"], own, calendar)
        cols["spread"][t] = _to_calendar(stats["spread"], own, calendar)
        cols["history"][t] = _to_calendar(stats["history"], own, calendar).fillna(0)
        blocked = clean["stale"] | clean["quarantine"]  # stale run or after a corporate-action-like jump
        cols["stale"][t] = _to_calendar(blocked.astype(float), own, calendar).fillna(0).astype(bool)
        cols["session"][t] = sess_flag & cols["close"][t].notna()

    frames = {p: pd.DataFrame(v, index=calendar) for p, v in cols.items()}
    for p in frames:
        frames[p].index.name = "date"
    close = frames["close"]
    priced = close.notna()
    regions = {t: m["region"] for t, m in meta.items()}
    rebal = month_end_sessions(spec.exchanges, calendar[0], calendar[-1])
    eligible = pit_eligibility(frames["adv"], frames["history"], priced, frames["stale"].astype(bool),
                               regions, k, min_history, rebal)
    # Survivorship demo: "today's" top-K per region by final ADV, treated as known all along.
    last_adv = frames["adv"].ffill().iloc[-1]
    static: set[str] = set()
    for r in spec.regions:
        names = [t for t, rr in regions.items() if rr == r]
        static |= set(last_adv[names].dropna().sort_values(ascending=False).index[:k])
    static_eligible = priced & pd.DataFrame({t: t in static for t in close.columns}, index=calendar)

    # Benchmarks (base currency), composite for multi-region universes. ``benchmark`` is total
    # return (ETF proxy, spliced onto the price index before the ETF's history starts) because
    # stock returns are dividend-adjusted; ``benchmark_price`` is the price index for reference.
    bench_ret = pd.Series(0.0, index=calendar)
    price_ret = pd.Series(0.0, index=calendar)
    bench_source: dict[str, str] = {}

    bench_quality: dict[str, dict] = {}

    def _bench_level(path: Path, ticker: str, region: str) -> pd.Series:
        inputs[path.name] = _sha256(path)
        ex = UNIVERSES[region]["exchange"]
        b_clean, b_rep = clean_ohlcv(_read_raw(path), ticker, ex)
        bench_quality[ticker] = {k: v for k, v in b_rep.to_dict().items()
                                 if k in ("spikes_repaired", "start_truncated_at", "jumps_neutralised",
                                          "jumps_flagged", "off_calendar_dropped", "gap_sessions_filled")}
        lvl = _to_calendar(b_clean["Close"], pd.DatetimeIndex(b_clean.index), calendar)
        return lvl.ffill() * to_base[UNIVERSES[region]["currency"]]

    for r, w in spec.benchmark_weights.items():
        u = UNIVERSES[r]
        bpath = raw_dir / f"benchmark_{u['benchmark']}.parquet"
        if not bpath.exists():
            raise FileNotFoundError(f"{bpath} missing (benchmarks are mandatory)")
        p_ret = _bench_level(bpath, str(u["benchmark_ticker"]), r).pct_change(fill_method=None)
        t_ret = p_ret
        source = f"{u['benchmark_ticker']} (price index, no dividends)"
        tr_path = raw_dir / f"benchmark_{u['benchmark']}_tr.parquet"
        if tr_path.exists():
            tr = _bench_level(tr_path, str(u["benchmark_tr_ticker"]), r).pct_change(fill_method=None)
            start_tr = tr.first_valid_index()
            t_ret = tr.where(tr.notna(), p_ret)
            source = (f"{u['benchmark_tr_ticker']} (total-return ETF proxy) from {pd.Timestamp(start_tr).date()}"
                      f"; {u['benchmark_ticker']} before")
        bench_source[r] = source
        bench_ret = bench_ret + w * t_ret.fillna(0.0)
        price_ret = price_ret + w * p_ret.fillna(0.0)
    benchmark = (1.0 + bench_ret).cumprod() * 100.0
    benchmark.name = "benchmark"
    benchmark_price = ((1.0 + price_ret).cumprod() * 100.0).rename("benchmark_price")

    cal = pd.DataFrame({"decision_utc": decision_utc}, index=calendar)
    for ex in spec.exchanges:
        cal[f"open_{ex}"] = calendar.isin(calendars.sessions(ex, calendar[0], calendar[-1]))
    assets = pd.DataFrame.from_dict(meta, orient="index").reindex(close.columns)
    assets.index.name = "ticker"

    data = CuratedData(
        key=spec.key, name=spec.name, base_currency=spec.base_currency,
        close=close, open=frames["open"], high=frames["high"], low=frames["low"],
        volume=frames["volume"], adv=frames["adv"], vol=frames["vol"], spread=frames["spread"],
        session=frames["session"].astype(bool), eligible=eligible.astype(bool),
        static_eligible=static_eligible.astype(bool), benchmark=benchmark, calendar=cal,
        assets=assets, fx=fx_frame, quality=quality, benchmark_price=benchmark_price,
    )
    validate_curated(data, k * len(spec.regions))
    n_elig = eligible.sum(axis=1)
    issues = {t: q for t, q in quality.items() if q["off_calendar_dropped"] or q["spikes_repaired"]
              or q["start_truncated_at"] or q["jumps_flagged"] or q["jumps_neutralised"] or q["corporate_actions"]
              or q["gap_sessions_unfilled"] or q["stale_sessions"]}
    data.card = {
        "key": spec.key, "name": spec.name, "base_currency": spec.base_currency,
        "exchanges": spec.exchanges, "decision_exchange": spec.decision_exchange,
        "k": k * len(spec.regions), "k_per_region": k, "min_history": min_history,
        "liq_window": liq_window, "reconstitution": "month-end",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "code_version": _git_sha(),
        "rows": len(calendar), "first": str(calendar[0].date()), "last": str(calendar[-1].date()),
        "pool_size": sum(len(UNIVERSES[r]["pool"]) for r in spec.regions),
        "loaded": len(cleaned), "missing_or_empty": sorted(missing),
        "eligible_per_day": {"min": int(n_elig.min()), "median": float(n_elig.median()),
                             "max": int(n_elig.max())},
        "ever_eligible": int(eligible.any().sum()), "static_names": sorted(static),
        "first_investable": str(calendar[data.first_investable()].date()),
        "quality_summary": {
            "spikes_repaired": sum(len(q["spikes_repaired"]) for q in quality.values()),
            "starts_truncated": sum(q["start_truncated_at"] is not None for q in quality.values()),
            "jumps_flagged": sum(len(q["jumps_flagged"]) for q in quality.values()),
            "jumps_neutralised": sum(len(q["jumps_neutralised"]) for q in quality.values()),
            "corporate_actions_applied": sum(len(q["corporate_actions"]) for q in quality.values()),
            "off_calendar_rows_dropped": sum(q["off_calendar_dropped"] for q in quality.values()),
            "gap_sessions_filled": sum(q["gap_sessions_filled"] for q in quality.values()),
            "gap_sessions_unfilled": sum(q["gap_sessions_unfilled"] for q in quality.values()),
            "stale_sessions": sum(q["stale_sessions"] for q in quality.values()),
            "assets_with_issues": sorted(issues),
        },
        "benchmark": bench_source, "benchmark_quality": bench_quality,
        "known_unavailable": {t: why for t, why in UNAVAILABLE.items()
                              if any(t.endswith(".NS") == (UNIVERSES[r]["exchange"] == "NSE")
                                     for r in spec.regions)},
        "inputs_sha256": inputs, "limitations": LIMITATIONS,
    }
    manifest = raw_dir / "_manifest.json"
    if manifest.exists():
        data.card["raw_manifest_sha256"] = _sha256(manifest)
    return data


def validate_curated(d: CuratedData, k_max: int) -> None:
    for name in ("close", "open", "high", "low"):
        contracts.PRICE_PANEL.validate(getattr(d, name), lazy=True)
    for name in ("volume", "adv", "vol", "spread"):
        contracts.NONNEG_PANEL.validate(getattr(d, name), lazy=True)
    for name in MASKS:
        contracts.BOOL_PANEL.validate(getattr(d, name), lazy=True)
    contracts.eligibility_contract(k_max, d.close).validate(d.eligible, lazy=True)
    if not d.close.index.equals(d.calendar.index):
        raise ValueError("calendar mismatch")


# --------------------------------------------------------------------- io
def save_curated(d: CuratedData, root: Path = Path("data/curated")) -> Path:
    out = root / d.name
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in (*PANELS, *MASKS):
        path = out / f"{name}.parquet"
        getattr(d, name).to_parquet(path)
        hashes[path.name] = _sha256(path)
    bench = d.benchmark.to_frame()
    if d.benchmark_price is not None:
        bench["benchmark_price"] = d.benchmark_price
    bench.to_parquet(out / "benchmark.parquet")
    d.calendar.to_parquet(out / "calendar.parquet")
    d.assets.to_parquet(out / "assets.parquet")
    for extra in ("benchmark.parquet", "calendar.parquet", "assets.parquet"):
        hashes[extra] = _sha256(out / extra)
    if d.fx is not None:
        d.fx.to_parquet(out / "fx.parquet")
        hashes["fx.parquet"] = _sha256(out / "fx.parquet")
    (out / "quality.json").write_text(json.dumps(d.quality, indent=2), encoding="utf-8")
    d.card["outputs_sha256"] = hashes
    (out / "card.json").write_text(json.dumps(d.card, indent=2), encoding="utf-8")
    return out


def load_curated(name: str, root: Path = Path("data/curated")) -> CuratedData:
    """Load ``data/curated/<name>`` (name ``nifty``/``sp500``/``global`` or key ``A``/``B``/``C``)."""
    if name in CURATED:
        name = CURATED[name].name
    d = root / name
    if not (d / "card.json").exists():
        raise FileNotFoundError(f"{d} not found: run `pfo-curate` first")
    card = json.loads((d / "card.json").read_text(encoding="utf-8"))
    read = {n: pd.read_parquet(d / f"{n}.parquet") for n in (*PANELS, *MASKS)}
    for n in MASKS:
        read[n] = read[n].astype(bool)
    fx = pd.read_parquet(d / "fx.parquet") if (d / "fx.parquet").exists() else None
    quality = json.loads((d / "quality.json").read_text(encoding="utf-8"))
    bench = pd.read_parquet(d / "benchmark.parquet")
    return CuratedData(
        key=card["key"], name=card["name"], base_currency=card["base_currency"], **read,
        benchmark=bench["benchmark"],
        benchmark_price=bench["benchmark_price"] if "benchmark_price" in bench else None,
        calendar=pd.read_parquet(d / "calendar.parquet"), assets=pd.read_parquet(d / "assets.parquet"),
        fx=fx, card=card, quality=quality,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--universe", nargs="+", default=["A", "B", "C"], choices=[*CURATED, "all"])
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/curated")
    p.add_argument("--k-per-region", type=int, default=None)
    p.add_argument("--min-history", type=int, default=252)
    p.add_argument("--liq-window", type=int, default=63)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    a = p.parse_args(argv)
    keys = list(CURATED) if "all" in a.universe else a.universe
    for key in keys:
        d = curate(key, Path(a.raw), min_history=a.min_history, liq_window=a.liq_window,
                   k_per_region=a.k_per_region, start=a.start, end=a.end)
        out = save_curated(d, Path(a.out))
        c = d.card
        logger.info(
            f"{key} {d.name}: {c['loaded']}/{c['pool_size']} names, {c['rows']} days "
            f"{c['first']} -> {c['last']}, eligible/day median {c['eligible_per_day']['median']:.0f}, "
            f"ever eligible {c['ever_eligible']}, first investable {c['first_investable']} -> {out}"
        )
        qs = c["quality_summary"]
        logger.info(f"{key} quality: spikes {qs['spikes_repaired']}, truncated starts {qs['starts_truncated']}, "
                    f"neutralised jumps {qs['jumps_neutralised']}, corporate actions "
                    f"{qs['corporate_actions_applied']}, flagged jumps {qs['jumps_flagged']}, "
                    f"stale sessions {qs['stale_sessions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
