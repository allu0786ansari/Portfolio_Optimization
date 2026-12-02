"""Alert rules with Prometheus semantics (pending -> firing after ``for``; resolved when false).

The same rules exist as code for Prometheus in ``mlops/monitoring/alerts.yml`` (unit-tested with
``promtool test rules`` in CI); this module evaluates them on snapshots of the monitors, which is
what the paper trader, the drills and the daily pipeline use. Thresholds come from
``config/operations.json`` - one source for both.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OPS = Path(__file__).resolve().parents[3] / "config" / "operations.json"


def load_ops(path: Path = OPS) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Rule:
    name: str
    expr: Callable[[dict[str, float]], bool]
    for_s: float
    severity: str
    summary: str


@dataclass
class AlertState:
    active_since: float | None = None
    firing: bool = False
    history: list[tuple[float, str]] = field(default_factory=list)


def default_rules(ops: dict[str, Any] | None = None) -> list[Rule]:
    a = (ops or load_ops())["alerts"]

    def g(s: dict[str, float], k: str, default: float = float("nan")) -> float:
        return float(s.get(k, default))

    return [
        Rule("ServiceLatencyHigh", lambda s: g(s, "optimize_p99_ms") > a["service_latency"]["threshold_ms"],
             60 * a["service_latency"]["for_minutes"], "page", "classical /v2/optimize p99 above the SLO"),
        Rule("ServiceErrorRateHigh", lambda s: g(s, "error_rate") > a["service_errors"]["threshold"],
             60 * a["service_errors"]["for_minutes"], "page", "5xx share above 2 %"),
        Rule("DataDrift", lambda s: g(s, "psi_features_over", 0) >= a["data_drift"]["min_features"], 0, "ticket",
             "PSI > 0.25 on >= 3 key features"),
        Rule("PredictionDrift", lambda s: g(s, "ic_negative_weeks", 0) >= a["prediction_drift"]["consecutive_weeks"], 0,
             "ticket", "21-day IC < 0 for 2 consecutive weeks"),
        Rule("PerformanceDrift", lambda s: g(s, "paper_sharpe_63d") < g(s, "paper_sharpe_63d_floor"), 0, "page",
             "63-day paper Sharpe below the 5th percentile of the backtest"),
        Rule("SolverFallbackHigh", lambda s: g(s, "router_requests", 0) >= a["solver_fallback"]["min_requests"]
             and g(s, "fallback_rate", 0) > a["solver_fallback"]["threshold"], 0, "ticket",
             "more than 5 % of router requests answered by the safety net"),
        Rule("BudgetHigh", lambda s: g(s, "spend_ratio", 0) > a["budget"]["threshold"], 0, "ticket",
             "spend above 80 % of the monthly allowance"),
    ]


class AlertEngine:
    def __init__(self, rules: list[Rule] | None = None) -> None:
        self.rules = rules or default_rules()
        self.state = {r.name: AlertState() for r in self.rules}

    def evaluate(self, ts: float, snapshot: dict[str, float]) -> list[str]:
        """Evaluate every rule at time ``ts`` (seconds); returns the names of firing alerts."""
        for r in self.rules:
            s = self.state[r.name]
            try:
                cond = bool(r.expr(snapshot))
            except Exception:
                cond = False
            if cond:
                if s.active_since is None:
                    s.active_since = ts
                if not s.firing and ts - s.active_since >= r.for_s:
                    s.firing = True
                    s.history.append((ts, "firing"))
            else:
                if s.firing:
                    s.history.append((ts, "resolved"))
                s.active_since, s.firing = None, False
        return self.firing()

    def firing(self) -> list[str]:
        return [n for n, s in self.state.items() if s.firing]
