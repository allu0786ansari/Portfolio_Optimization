"""Data contracts (pandera) for raw downloads and curated panels.

A contract violation raises ``pandera.errors.SchemaError(s)``: the pipeline
stops instead of training or backtesting on malformed data.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa


def _monotonic_unique(idx: pd.Index) -> bool:
    return bool(idx.is_monotonic_increasing and idx.is_unique)


def _is_datetime(idx: pd.Index) -> bool:
    return isinstance(idx, pd.DatetimeIndex) and idx.tz is None


_INDEX_CHECKS = [
    pa.Check(_is_datetime, element_wise=False, error="index must be a tz-naive DatetimeIndex"),
    pa.Check(_monotonic_unique, element_wise=False, error="index must be unique and increasing"),
]

RAW_OHLCV = pa.DataFrameSchema(
    {
        "Open": pa.Column(float, pa.Check.gt(0), nullable=True, coerce=True),
        "High": pa.Column(float, pa.Check.gt(0), nullable=True, coerce=True),
        "Low": pa.Column(float, pa.Check.gt(0), nullable=True, coerce=True),
        "Close": pa.Column(float, pa.Check.gt(0), nullable=False, coerce=True),
        "Volume": pa.Column(float, pa.Check.ge(0), nullable=True, coerce=True),
    },
    checks=[
        pa.Check(lambda d: (d["High"] >= d["Low"] * (1 - 1e-6)) | d["High"].isna() | d["Low"].isna(),
                 error="High < Low"),
        pa.Check(lambda d: _monotonic_unique(d.index), element_wise=False, error="index not unique/increasing"),
    ],
    strict=False,
    name="raw_ohlcv",
)


def wide_panel(name: str, *, positive: bool = False, nonneg: bool = False, dtype: type = float,
               nullable: bool = True) -> pa.DataFrameSchema:
    """Schema for a T x N panel (date index, one column per ticker)."""
    checks = []
    if positive:
        checks.append(pa.Check.gt(0))
    if nonneg:
        checks.append(pa.Check.ge(0))
    return pa.DataFrameSchema(
        {".+": pa.Column(dtype, checks=checks, nullable=nullable, regex=True)},
        checks=[pa.Check(lambda d: _is_datetime(d.index), element_wise=False, error="index not datetime"),
                pa.Check(lambda d: _monotonic_unique(d.index), element_wise=False, error="index not unique")],
        name=name,
    )


PRICE_PANEL = wide_panel("curated_prices", positive=True)
NONNEG_PANEL = wide_panel("curated_nonneg", nonneg=True)
BOOL_PANEL = wide_panel("curated_mask", dtype=bool, nullable=False)


def eligibility_contract(k_max: int, prices: pd.DataFrame) -> pa.DataFrameSchema:
    """Eligible names must have a price that day and never exceed K per day."""

    def priced(d: pd.DataFrame) -> bool:
        p = prices.reindex(index=d.index, columns=d.columns)
        return bool((~d.to_numpy() | p.notna().to_numpy()).all())

    return pa.DataFrameSchema(
        {".+": pa.Column(bool, nullable=False, regex=True)},
        checks=[
            pa.Check(lambda d: bool((d.sum(axis=1) <= k_max).all()), element_wise=False,
                     error=f"more than {k_max} eligible names on a day"),
            pa.Check(priced, element_wise=False, error="eligible name without a price"),
        ],
        name="eligibility",
    )


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    return RAW_OHLCV.validate(df, lazy=True)
