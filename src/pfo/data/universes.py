"""Asset universes.

Phase 0 used two fixed lists of today's mega caps (``NIFTY_V1``/``SP500_V1``),
which builds survivorship bias into every backtest: the names were chosen
*because* they are large today. Phase 1 replaces them with

* candidate **pools** that also contain former index members that are still
  listed (YESBANK, ZEEL, IDEA, GE, INTC, ...), and
* a **point-in-time** eligibility rule applied in ``pfo.data.curate``: on each
  rebalance date the top-K names of the pool by trailing dollar volume, using
  only data known on that date, with at least one year of history.

Limitation (recorded in the dataset card): Yahoo Finance drops fully delisted
or merged companies (e.g. HDFC Ltd after its 2023 merger), so the pools still
under-represent failures. Exact PIT index membership needs a licensed source
(CRSP/Compustat, NSE index archives); the interface (an eligibility mask) does
not change when one is plugged in.

The v1 lists are kept because the Phase 0 baseline (``pfo-v1-baseline``)
reproduces v1 on exactly those names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

NIFTY_V1: tuple[str, ...] = (
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BAJFINANCE.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "TITAN.NS",
    "NESTLEIND.NS", "WIPRO.NS", "ULTRACEMCO.NS", "POWERGRID.NS", "NTPC.NS",
)
SP500_V1: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL",
    "META", "BRK-B", "LLY", "TSLA", "AVGO",
    "JPM", "V", "UNH", "XOM", "MA",
    "PG", "COST", "HD", "JNJ", "ABBV",
)

_NIFTY_CURRENT_EXTRA = (
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "BAJAJ-AUTO", "BAJAJFINSV", "BEL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "GRASIM", "HCLTECH", "HDFCLIFE",
    "HINDALCO", "ITC", "JSWSTEEL", "M&M", "ONGC", "SBILIFE", "SHRIRAMFIN",
    "SUNPHARMA", "TATACONSUM", "TATASTEEL", "TECHM", "TRENT", "ETERNAL", "JIOFIN",
    "INDIGO", "MAXHEALTH",
)
_NIFTY_FORMER = (
    "YESBANK", "ZEEL", "BHEL", "VEDL", "IOC", "GAIL", "BPCL", "UPL", "IDEA", "DLF",
    "BANKBARODA", "PNB", "HEROMOTOCO", "DIVISLAB", "BRITANNIA", "SHREECEM",
    "INDUSINDBK", "TATAPOWER", "AMBUJACEM", "ACC", "SIEMENS", "LUPIN", "AUROPHARMA",
    "BOSCHLTD", "INDUSTOWER",
    "LTM",  # LTIMindtree: NSE symbol LTIM -> LTM on 2026-02-27 (NSE circular NSE/CML/72948)
    "TMPV",  # Tata Motors: TATAMOTORS -> TMPV on 2025-10-24 after the CV demerger
    "TMCV",  # Tata Motors Commercial Vehicles: listed 2025-11-12 (demerged from Tata Motors)
)
NIFTY_POOL: tuple[str, ...] = tuple(dict.fromkeys(
    list(NIFTY_V1) + [f"{t}.NS" for t in _NIFTY_CURRENT_EXTRA + _NIFTY_FORMER]
))

_US_CURRENT_EXTRA = (
    "NFLX", "CRM", "AMD", "ADBE", "ORCL", "PEP", "KO", "WMT", "MRK", "PFE", "CVX",
    "BAC", "WFC", "CSCO", "TMO", "ABT", "MCD", "DIS", "LIN", "ACN", "INTU", "QCOM",
    "TXN", "AMGN", "HON", "IBM", "CAT", "GE", "GS", "MS", "UNP", "COP", "NKE",
)
_US_FORMER_OR_FADED = (
    "INTC", "C", "T", "VZ", "MMM", "BA", "F", "AIG", "MO", "SLB", "GILD", "HPQ",
    "UPS", "MDT", "BMY", "CMCSA", "XRX", "GM", "FCX", "HAL", "DVN", "KHC",
)

# Former members that Yahoo no longer serves at all. They are NOT downloaded (each would only
# burn retries); they are listed in the manifest and dataset cards as known survivorship gaps.
UNAVAILABLE: dict[str, str] = {
    "HDFC.NS": "HDFC Ltd, merged into HDFC Bank on 2023-07-13; delisted",
    "WBA": "Walgreens Boots Alliance, taken private in August 2025; delisted",
    "LTIM.NS": "renamed: now LTM.NS (in the pool)",
    "TATAMOTORS.NS": "renamed: now TMPV.NS (in the pool)",
}

# Corporate actions that Yahoo leaves unadjusted (Indian demergers). On these ex-dates the
# one-day return is a transfer of value to the demerged company, not a loss: pfo-curate
# neutralises the return and quarantines the name, whatever the size of the move.
KNOWN_CORPORATE_ACTIONS: dict[str, list[tuple[str, str]]] = {
    "TMPV.NS": [("2025-10-14", "demerger of the commercial-vehicle business (TMCV), record date")],
    "VEDL.NS": [("2026-04-30", "demerger (appears in Yahoo as a -65% day)")],
}
SP500_POOL: tuple[str, ...] = tuple(dict.fromkeys(list(SP500_V1) + list(_US_CURRENT_EXTRA + _US_FORMER_OR_FADED)))

# Phase 0 compatibility: legacy env / v1 baseline / old LSTM pipeline read these.
UNIVERSES: dict[str, dict[str, Any]] = {
    # benchmark_ticker: the price index; benchmark_tr_ticker: an ETF whose adjusted close includes
    # dividends - the total-return proxy used for comparisons (stock returns include dividends too).
    "nifty": {"tickers": NIFTY_V1, "pool": NIFTY_POOL, "benchmark": "nifty50",
              "benchmark_ticker": "^NSEI", "benchmark_tr_ticker": "NIFTYBEES.NS",
              "currency": "INR", "exchange": "NSE"},
    "sp500": {"tickers": SP500_V1, "pool": SP500_POOL, "benchmark": "sp500",
              "benchmark_ticker": "^GSPC", "benchmark_tr_ticker": "SPY",
              "currency": "USD", "exchange": "NYSE"},
}

# Non-equity series used by curation (FX) and the macro feature set (as-of joined).
FX_SERIES: dict[str, dict[str, str]] = {
    "USDINR": {"ticker": "INR=X", "asof": "fixed", "note": "INR per 1 USD"},
}
MACRO_SERIES: dict[str, dict[str, str]] = {
    # asof: exchange whose close stamps the value ('fixed' = 23:00 UTC); delay_min: publication lag
    # after that close (VIX settles 15 min after the NYSE close, so a decision AT the close cannot use it).
    "VIX": {"ticker": "^VIX", "asof": "NYSE", "delay_min": "30"},
    "INDIAVIX": {"ticker": "^INDIAVIX", "asof": "NSE", "delay_min": "30"},
    "US10Y": {"ticker": "^TNX", "asof": "NYSE", "delay_min": "30"},
    "US3M": {"ticker": "^IRX", "asof": "NYSE", "delay_min": "30"},
    "DXY": {"ticker": "DX-Y.NYB", "asof": "fixed", "delay_min": "0"},
    "GOLD": {"ticker": "GC=F", "asof": "fixed", "delay_min": "0"},
    "OIL": {"ticker": "CL=F", "asof": "fixed", "delay_min": "0"},
}


def exchange_of(ticker: str) -> str:
    """Listing exchange calendar of a Yahoo ticker (US listings use the NYSE calendar)."""
    return "NSE" if ticker.endswith(".NS") else "NYSE"


def safe_name(ticker: str) -> str:
    """File-name-safe form of a ticker (``M&M.NS`` and ``^NSEI`` are valid on Windows, ``/`` is not)."""
    return ticker.replace("/", "_")


@dataclass(frozen=True)
class CuratedSpec:
    """A curated universe: pools, size, base currency, decision exchange."""

    key: str
    name: str
    regions: tuple[str, ...]  # keys of UNIVERSES providing pools
    k_per_region: int
    base_currency: str
    decision_exchange: str
    benchmark_weights: dict[str, float] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return self.k_per_region * len(self.regions)

    @property
    def exchanges(self) -> list[str]:
        return [UNIVERSES[r]["exchange"] for r in self.regions]


CURATED: dict[str, CuratedSpec] = {
    "A": CuratedSpec("A", "nifty", ("nifty",), 30, "INR", "NSE", {"nifty": 1.0}),
    "B": CuratedSpec("B", "sp500", ("sp500",), 30, "USD", "NYSE", {"sp500": 1.0}),
    # Global: 30 + 30 (regional quotas; a single USD dollar-volume ranking would pick only US names).
    "C": CuratedSpec("C", "global", ("nifty", "sp500"), 30, "USD", "NYSE", {"nifty": 0.5, "sp500": 0.5}),
}
