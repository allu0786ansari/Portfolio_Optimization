"""Versioned, point-in-time feature registry (replaces the v1 Feast plan).

A ``FeatureSpec`` is a named, **versioned** recipe. Materialising it writes
``data/features/<universe>/<name>@v<version>.parquet`` plus a metadata file
with three hashes: the recipe's source code, its parameters and the curated
data it was computed from. A cached file is reused only if all three match,
and changing a recipe's code without bumping its version is an error - so a
feature name always means one exact computation.

Feast was dropped deliberately (decision recorded in the Phase 1 runlog): it
needs a registry service and an online store, is awkward on Windows, and its
point-in-time join is replaced here by ``pfo.calendars.asof_align`` on true
UTC publication times, which also handles the cross-exchange case Feast's
date-based joins do not (US data of day *t* is not known at the NSE close of
day *t*).

Feature kinds:
* ``asset``  -> DataFrame with columns MultiIndex (feature, ticker);
* ``market`` -> DataFrame with one column per feature.
Both are indexed by the universe calendar; row *t* uses only information
published at or before the universe's decision instant on *t*.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pfo import calendars
from pfo.data.curate import CuratedData
from pfo.data.universes import FX_SERIES, MACRO_SERIES
from pfo.features.basic import FEATURE_NAMES, compute_features


@dataclass
class FeatureContext:
    data: CuratedData
    raw_dir: Path = Path("data/raw")


FeatureFn = Callable[[FeatureContext, dict[str, Any]], pd.DataFrame]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    version: int
    kind: str  # "asset" | "market"
    description: str
    fn: FeatureFn
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.name}@v{self.version}"

    @property
    def code_sha(self) -> str:
        src = inspect.getsource(self.fn)
        return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]

    @property
    def params_sha(self) -> str:
        return hashlib.sha256(json.dumps(self.params, sort_keys=True, default=str).encode()).hexdigest()[:16]


REGISTRY: dict[str, FeatureSpec] = {}


def register(spec: FeatureSpec) -> FeatureSpec:
    if spec.kind not in ("asset", "market"):
        raise ValueError("kind must be 'asset' or 'market'")
    if spec.key in REGISTRY and REGISTRY[spec.key].code_sha != spec.code_sha:
        raise ValueError(f"{spec.key} already registered with different code: bump the version")
    REGISTRY[spec.key] = spec
    return spec


def data_sha(data: CuratedData) -> str:
    """Fingerprint of the curated inputs (card output hashes, or a content hash for in-memory data)."""
    hashes = data.card.get("outputs_sha256")
    if hashes:
        payload = json.dumps(hashes, sort_keys=True)
    else:
        payload = str(pd.util.hash_pandas_object(data.close.fillna(-1.0), index=True).sum())
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def compute(key: str, ctx: FeatureContext) -> pd.DataFrame:
    spec = REGISTRY[key]
    out = spec.fn(ctx, spec.params)
    if not out.index.equals(ctx.data.close.index):
        raise ValueError(f"{key}: output not on the universe calendar")
    return out


def materialize(key: str, ctx: FeatureContext, root: Path = Path("data/features"),
                force: bool = False) -> pd.DataFrame:
    """Compute (or load from cache) feature set ``key`` for ``ctx.data``."""
    spec = REGISTRY[key]
    out_dir = root / ctx.data.name
    path = out_dir / f"{spec.key}.parquet"
    meta_path = out_dir / f"{spec.key}.json"
    dsha = data_sha(ctx.data)
    if meta_path.exists() and path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["code_sha"] != spec.code_sha:
            raise RuntimeError(
                f"{spec.key}: cached features were produced by different code ({meta['code_sha']} != "
                f"{spec.code_sha}). Bump the FeatureSpec version or re-run with force=True."
            )
        if meta["params_sha"] == spec.params_sha and meta["data_sha"] == dsha:
            return _read(path, spec.kind)
    df = compute(key, ctx)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(df, path, spec.kind)
    meta = {
        "key": spec.key, "kind": spec.kind, "description": spec.description,
        "code_sha": spec.code_sha, "params": spec.params, "params_sha": spec.params_sha,
        "data_sha": dsha, "universe": ctx.data.name, "rows": len(df), "columns": int(df.shape[1]),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df


def _write(df: pd.DataFrame, path: Path, kind: str) -> None:
    if kind == "asset":
        long = df.copy()
        long.columns = [f"{f}|{t}" for f, t in df.columns]
        long.to_parquet(path)
    else:
        df.to_parquet(path)


def _read(path: Path, kind: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if kind == "asset":
        df.columns = pd.MultiIndex.from_tuples([tuple(c.split("|", 1)) for c in df.columns],
                                               names=["feature", "ticker"])
    return df


def asset_tensor(df: pd.DataFrame, tickers: list[str], features: list[str] | None = None) -> np.ndarray:
    """(T, N, F) array from an asset feature frame."""
    feats = features or list(dict.fromkeys(df.columns.get_level_values(0)))
    return np.stack([df[f].reindex(columns=tickers).to_numpy(dtype=float) for f in feats], axis=-1)


# --------------------------------------------------------------------- feature sets
def _price_basic(ctx: FeatureContext, params: dict[str, Any]) -> pd.DataFrame:
    """The Phase 0 per-asset set on curated base-currency closes (causal rolling windows)."""
    feats = compute_features(ctx.data.close, ctx.data.benchmark)
    return pd.concat({k: feats[k] for k in FEATURE_NAMES}, axis=1, names=["feature", "ticker"])


def _risk_liquidity(ctx: FeatureContext, params: dict[str, Any]) -> pd.DataFrame:
    """Risk/liquidity descriptors used by cost models and allocators."""
    d = ctx.data
    logp = np.log(d.close)
    lr = logp.diff()
    feats = {
        "vol_63d": d.vol * np.sqrt(252),
        "log_adv": np.log(d.adv.where(d.adv > 0)),
        "spread": d.spread,
        "mom_12_1": logp.shift(21) - logp.shift(252),
        "reversal_5d": -(logp - logp.shift(5)),
        "downside_vol_63d": lr.clip(upper=0).pow(2).rolling(63, min_periods=32).mean().pow(0.5) * np.sqrt(252),
    }
    return pd.concat(feats, axis=1, names=["feature", "ticker"])


def load_macro_raw(raw_dir: Path) -> dict[str, tuple[pd.Series, pd.Series]]:
    """name -> (close series on its own dates, as-of UTC instants)."""
    out: dict[str, tuple[pd.Series, pd.Series]] = {}
    specs = {**{k: {**v, "delay_min": v.get("delay_min", "0")} for k, v in MACRO_SERIES.items()},
             **{k: {**v, "delay_min": "0"} for k, v in FX_SERIES.items()}}
    for name, m in specs.items():
        sub = "fx" if name in FX_SERIES else "macro"
        path = raw_dir / sub / f"{name}.parquet"
        if not path.exists():
            continue
        s = pd.read_parquet(path)["Close"].astype(float)
        idx = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
        s.index = idx.tz_localize(None) if idx.tz is not None else idx
        s = s[~s.index.duplicated(keep="last")].sort_index()
        s = s[s > 0].dropna()
        asof = calendars.series_asof_utc(m["asof"], pd.DatetimeIndex(s.index), int(m["delay_min"]))
        out[name] = (s, asof)
    return out


def _macro(ctx: FeatureContext, params: dict[str, Any]) -> pd.DataFrame:
    """Macro state, transformed on each series' own dates, then as-of joined to decision instants."""
    raw = load_macro_raw(ctx.raw_dir)
    decision = ctx.data.calendar["decision_utc"]
    cols: dict[str, pd.Series] = {}

    def join(name: str, values: pd.Series) -> pd.Series:
        s, asof = raw[name]
        out = calendars.asof_align(values, asof.reindex(values.index), decision)
        assert isinstance(out, pd.Series)
        return out

    if "VIX" in raw:
        v = raw["VIX"][0]
        cols["vix"] = join("VIX", v)
        cols["vix_chg_5d"] = join("VIX", np.log(v).diff(5))
    if "INDIAVIX" in raw:
        cols["india_vix"] = join("INDIAVIX", raw["INDIAVIX"][0])
    if "US10Y" in raw:
        cols["us10y"] = join("US10Y", raw["US10Y"][0] / 10.0 if params.get("tnx_scaled") else raw["US10Y"][0])
    if "US3M" in raw:
        cols["us3m"] = join("US3M", raw["US3M"][0])
    if "us10y" in cols and "us3m" in cols:
        cols["term_spread"] = cols["us10y"] - cols["us3m"]
    for name, col in (("DXY", "dxy_ret_21d"), ("GOLD", "gold_ret_21d"), ("OIL", "oil_ret_21d"),
                      ("USDINR", "usdinr_ret_21d")):
        if name in raw:
            s = raw[name][0]
            cols[col] = join(name, np.log(s).diff(21))
    if not cols:
        raise FileNotFoundError(f"no macro/fx series under {ctx.raw_dir}: run pfo-download (with extras)")
    out = pd.DataFrame(cols, index=ctx.data.close.index)
    out.index.name = "date"
    return out


register(FeatureSpec("price_basic", 1, "asset", "Phase 0 v1-equivalent causal price features", _price_basic))
register(FeatureSpec("risk_liquidity", 1, "asset", "vol, ADV, spread, 12-1 momentum, reversal", _risk_liquidity))
register(FeatureSpec("macro", 1, "market", "PIT as-of joined macro state (VIX, rates, DXY, gold, oil, FX)",
                     _macro, {"tnx_scaled": False}))


def main(argv: list[str] | None = None) -> int:
    """``pfo-features``: materialise every registered feature set for the curated universes."""
    import argparse

    from loguru import logger

    from pfo.data.curate import load_curated

    p = argparse.ArgumentParser(description="Materialise registered feature sets (data/features/<universe>/).")
    p.add_argument("--universe", nargs="+", default=["A", "B", "C"])
    p.add_argument("--curated", default="data/curated")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/features")
    p.add_argument("--force", action="store_true", help="recompute even if the cache is valid")
    a = p.parse_args(argv)
    for key in a.universe:
        d = load_curated(key, Path(a.curated))
        ctx = FeatureContext(d, Path(a.raw))
        for fkey in sorted(REGISTRY):
            df = materialize(fkey, ctx, Path(a.out), force=a.force)
            logger.info(f"{key} {d.name}: {fkey} -> {df.shape[0]} rows x {df.shape[1]} columns")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
