"""Shared data loading utilities for all dashboard pages.

Uses st.cache_data to avoid reloading backtest results on every
page interaction — critical for dashboard responsiveness.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

RESULTS_PATH = Path("backtesting/backtest_results.json")
API_BASE_URL = os.getenv("API_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")  # no default secret: the API answers 401/503 without one


V1_WARNING = (
    "These are v1-format backtest results. A Phase 0 audit found look-ahead bias and overlapping "
    "test windows in v1, so v1 numbers are NOT valid. The corrected baseline is in "
    "reports/phase0/real/report.md. The v2 pages (Quantum Lab, Router Decisions, Operations) read the v2 artifacts."
)


@st.cache_data(ttl=300)   # cache for 5 minutes
def _load_results() -> dict | None:
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def load_backtest_results() -> dict | None:
    """Load walk-forward backtest results from JSON file (with the Phase 0 validity warning)."""
    results = _load_results()
    if results is not None and "pfo_version" not in results:
        st.warning(V1_WARNING)
    return results


@st.cache_data(ttl=300)
def get_equity_df(results: dict) -> pd.DataFrame:
    """Build a tidy DataFrame of equity curves for all strategies."""
    dates = results.get("dates", [])
    eq    = results.get("equity_curves", {})
    df = pd.DataFrame({
        "date":         pd.to_datetime(dates),
        "RL Agent":     eq.get("rl", []),
        "Markowitz":    eq.get("markowitz", []),
        "Equal-Weight": eq.get("equal_weight", []),
    })
    return df.set_index("date")


@st.cache_data(ttl=300)
def get_metrics_df(results: dict) -> pd.DataFrame:
    """Build a comparison DataFrame of all strategy metrics."""
    strategies = results.get("strategies", {})
    rows = []
    labels = {
        "rl":           f"RL-{results.get('algo','PPO').upper()} Agent",
        "markowitz":    "Markowitz (MVO)",
        "equal_weight": "Equal-Weight (1/N)",
    }
    metric_labels = {
        "sharpe":       "Sharpe Ratio",
        "sortino":      "Sortino Ratio",
        "calmar":       "Calmar Ratio",
        "cagr":         "CAGR",
        "max_drawdown": "Max Drawdown",
        "var_95":       "VaR 95%",
        "cvar_95":      "CVaR 95%",
    }
    for key, label in labels.items():
        s = strategies.get(key, {})
        row = {"Strategy": label}
        for mkey, mlabel in metric_labels.items():
            v = s.get(mkey, 0.0)
            if mkey in ("cagr", "max_drawdown", "var_95", "cvar_95"):
                row[mlabel] = f"{v:.1%}"
            else:
                row[mlabel] = f"{v:.3f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("Strategy")


def call_predict_api(tickers: list[str]) -> dict | None:
    """Kept for the v1 page layout: asks API v2 for the champion allocation of the US universe."""
    res = call_allocate_api("B")
    if res is None or "error" in res:
        return res
    w = res["weights"]
    return {"weights": {t: w.get(t, 0.0) for t in tickers} if tickers else w, "model": res["model"],
            "as_of": res["as_of"]}


def _api_headers() -> dict[str, str]:
    return {"X-API-Key": API_KEY}


def call_allocate_api(universe: str = "B", model: str = "champion", as_of: str | None = None) -> dict | None:
    """POST /v2/allocate -> certified weights of a registered strategy."""
    try:
        import httpx

        body = {"universe": universe, "model": model, **({"as_of": as_of} if as_of else {})}
        r = httpx.post(f"{API_BASE_URL}/v2/allocate", json=body, headers=_api_headers(), timeout=30.0)
        if r.status_code == 200:
            return r.json()["result"]
        return {"error": f"API error {r.status_code}: {r.text[:300]}"}
    except Exception as e:
        return {"error": f"Could not reach API: {e}"}


def api_get(path: str) -> dict | None:
    try:
        import httpx

        r = httpx.get(f"{API_BASE_URL}{path}", headers=_api_headers(), timeout=10.0)
        return r.json() if r.status_code == 200 else {"error": f"API error {r.status_code}"}
    except Exception as e:
        return {"error": f"Could not reach API: {e}"}


ARTIFACTS = Path(__file__).resolve().parent.parent / "runlog"


def load_artifact_json(rel: str) -> dict | None:
    p = ARTIFACTS / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_artifact_csv(rel: str) -> pd.DataFrame | None:
    p = ARTIFACTS / rel
    return pd.read_csv(p) if p.exists() else None


def get_rolling_sharpe_df(results: dict) -> pd.DataFrame:
    """Build rolling Sharpe DataFrame."""
    dates = results.get("dates", [])
    rs    = results.get("rolling_sharpe", {})
    df = pd.DataFrame({
        "date":         pd.to_datetime(dates),
        "RL Agent":     [v if v == v else None for v in rs.get("rl", [])],
        "Equal-Weight": [v if v == v else None for v in rs.get("equal_weight", [])],
    })
    return df.set_index("date")