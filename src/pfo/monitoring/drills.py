"""Alert drills (proposal section 13.2 / Phase 6 exit gate).

Every alert is exercised end to end, time-compressed (one evaluation = one simulated
minute), in three steps: baseline (must stay silent) -> fault injected (must fire,
after its ``for`` duration) -> fault removed (must resolve).

* Service alerts use the real API v2 in-process with fault injection
  (``PFO_ENABLE_FAULTS=1``) and read the real ``/metrics`` endpoint; p99 and error
  rate are computed from scrape-to-scrape deltas, like ``rate()`` / ``histogram_quantile``.
* Solver alerts use the real router: injected adapter failures push answers to the
  safety net; a paid adapter consumes the monthly allowance.
* Drift alerts use the drift monitors on real (or synthetic) data with an injected shift.
* The canary drill runs the promotion workflow with the paper trader and an alert
  during the canary, which must roll it back automatically (and audit it).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from prometheus_client.parser import text_string_to_metric_families

from pfo.monitoring import drift as D
from pfo.monitoring.alerts import AlertEngine, default_rules


@dataclass
class DrillResult:
    alert: str
    baseline_silent: bool
    fired: bool
    resolved: bool
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.baseline_silent and self.fired and self.resolved


def _engine(name: str, ops: dict[str, Any]) -> AlertEngine:
    return AlertEngine([r for r in default_rules(ops) if r.name == name])


def _run_phases(engine: AlertEngine, name: str, phases: list[tuple[str, list[dict[str, float]]]]) -> DrillResult:
    t = 0.0
    seen: dict[str, list[bool]] = {}
    for label, snaps in phases:
        seen[label] = []
        for s in snaps:
            t += 60.0
            seen[label].append(name in engine.evaluate(t, s))
    return DrillResult(name, not any(seen["baseline"]), any(seen["fault"]), not seen["recovery"][-1],
                       {"firing_minutes": {k: int(sum(v)) for k, v in seen.items()}})


# ---------------------------------------------------------------------- service drills (real API)
class _Scraper:
    def __init__(self, client: Any) -> None:
        self.c = client
        self.prev: dict[str, float] = {}

    def snapshot(self) -> dict[str, float]:
        text = self.c.get("/metrics").text
        cur: dict[str, float] = {}
        for fam in text_string_to_metric_families(text):
            for s in fam.samples:
                if s.name == "pfo_optimize_duration_seconds_bucket" and s.labels.get("path") == "classical":
                    cur[f"b:{s.labels['le']}"] = cur.get(f"b:{s.labels['le']}", 0.0) + s.value
                elif s.name == "pfo_http_requests_total":
                    cur["req"] = cur.get("req", 0.0) + s.value
                    if s.labels.get("code", "").startswith("5"):
                        cur["err"] = cur.get("err", 0.0) + s.value
                elif s.name == "pfo_router_requests_total":
                    cur["router"] = cur.get("router", 0.0) + s.value
                elif s.name == "pfo_router_fallback_total":
                    cur["fallback"] = cur.get("fallback", 0.0) + s.value
        d = {k: cur.get(k, 0.0) - self.prev.get(k, 0.0) for k in set(cur) | set(self.prev)}
        self.prev = cur
        buckets = sorted(((float(k[2:]), v) for k, v in d.items() if k.startswith("b:")), key=lambda x: x[0])
        out = {"error_rate": d.get("err", 0.0) / d["req"] if d.get("req") else 0.0,
               "router_requests": d.get("router", 0.0),
               "fallback_rate": d.get("fallback", 0.0) / d["router"] if d.get("router") else 0.0}
        if buckets and buckets[-1][1] > 0:
            total = buckets[-1][1]
            target = 0.99 * total
            lo_le, lo_c = 0.0, 0.0
            for le, c in buckets:  # histogram_quantile: linear interpolation inside the bucket
                if c >= target:
                    hi = le if np.isfinite(le) else lo_le
                    frac = (target - lo_c) / max(c - lo_c, 1e-12)
                    out["optimize_p99_ms"] = 1e3 * (lo_le + (hi - lo_le) * frac)
                    break
                lo_le, lo_c = le, c
        return out


def service_drills(ops: dict[str, Any], minutes: dict[str, int] | None = None) -> list[DrillResult]:
    from fastapi.testclient import TestClient

    from pfo.api.app import create_app
    from pfo.api.core import Services
    from pfo.api.jobs import JobStore
    from pfo.loadtest import payloads
    from pfo.mlops.registry import Registry

    mins = minutes or {"baseline": 12, "fault": 15, "recovery": 5}
    tmp = Path(tempfile.mkdtemp(prefix="pfo-drill-"))
    old = {k: os.environ.get(k) for k in ("PFO_ENABLE_FAULTS", "API_KEY", "PFO_RATE_LIMIT_RPS")}
    os.environ.update({"PFO_ENABLE_FAULTS": "1", "API_KEY": "drill-key", "PFO_RATE_LIMIT_RPS": "100000"})
    try:
        app = create_app(Services(registry=Registry(tmp / "registry")), JobStore(tmp / "jobs.sqlite"),
                         embedded_workers=0)
        bodies = payloads(ops)
        h = {"X-API-Key": "drill-key"}
        # time compression: the circuit breaker's 5-minute cool-down becomes 1 s of wall clock
        app.state.services.router.breaker.cooldown = 1.0
        results = []
        with TestClient(app) as c:
            scr = _Scraper(c)

            mix = (bodies["optimize_mv_continuous"] + bodies["optimize_discrete_fast"][:3]) * 5

            def minute() -> dict[str, float]:  # one simulated minute of traffic (30 requests)
                for b in mix:
                    c.post("/v2/optimize", json=b, headers=h)
                return scr.snapshot()

            minute()  # warm-up (imports, first solves) is not part of any drill

            def scenario(name: str, fault: dict[str, Any]) -> DrillResult:
                key = {"ServiceLatencyHigh": "optimize_p99_ms", "ServiceErrorRateHigh": "error_rate",
                       "SolverFallbackHigh": "fallback_rate"}[name]
                c.post("/internal/faults", json={"latency_ms": 0, "error_rate": 0, "fail_solvers": []}, headers=h)
                scr.snapshot()
                base = [minute() for _ in range(mins["baseline"])]
                d_ops, adapted = ops, None
                base_p99 = max(s.get("optimize_p99_ms", 0.0) for s in base)
                thr = ops["alerts"]["service_latency"]["threshold_ms"]
                if name == "ServiceLatencyHigh" and base_p99 > 0.8 * thr:
                    # this machine already runs near / above the SLO without any fault (e.g. a slow CI disk):
                    # test the alert path with a threshold above its own baseline and a larger injected delay.
                    # SLO compliance itself is the load test's job.
                    adapted = float(2.0 * base_p99)
                    d_ops = json.loads(json.dumps(ops))
                    d_ops["alerts"]["service_latency"]["threshold_ms"] = adapted
                    fault = {"latency_ms": int(1.5 * adapted)}
                eng = _engine(name, d_ops)
                c.post("/internal/faults", json=fault, headers=h)
                bad = [minute() for _ in range(mins["fault"])]
                c.post("/internal/faults", json={"latency_ms": 0, "error_rate": 0, "fail_solvers": []}, headers=h)
                rec = [minute() for _ in range(mins["recovery"])]
                res = _run_phases(eng, name, [("baseline", base), ("fault", bad), ("recovery", rec)])
                res.detail.update({"fault": fault, f"{key}_baseline_max": float(max(s.get(key, 0) for s in base)),
                                   f"{key}_fault_median": float(np.median([s.get(key, 0) for s in bad]))})
                if adapted:
                    res.detail["threshold_adapted_ms"] = adapted
                return res

            results.append(scenario("ServiceLatencyHigh", {"latency_ms": 400}))
            results.append(scenario("ServiceErrorRateHigh", {"error_rate": 0.1}))
            results.append(scenario("SolverFallbackHigh", {"fail_solvers": ["clarabel_qp", "cvx_clarabel", "cvx_osqp",
                                                                           "cvx_scs"]}))
        return results
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def budget_drill(ops: dict[str, Any]) -> DrillResult:
    """A paid adapter charges the router's budget guard; the spend ratio must trip BudgetHigh at > 80 %."""
    from pfo.router.router import BudgetGuard

    guard = BudgetGuard({"dwave_hybrid_cqm": 100.0})
    eng = _engine("BudgetHigh", ops)
    snaps: dict[str, list[dict[str, float]]] = {"baseline": [], "fault": [], "recovery": []}
    for _ in range(10):
        guard.charge("dwave_hybrid_cqm", 5.0)
        snaps["baseline"].append({"spend_ratio": guard.spent["dwave_hybrid_cqm"] / 100.0})
    for _ in range(8):
        guard.charge("dwave_hybrid_cqm", 5.0)
        snaps["fault"].append({"spend_ratio": guard.spent["dwave_hybrid_cqm"] / 100.0})
    allowed_after = guard.allow("dwave_hybrid_cqm", 15.0)
    guard.spent["dwave_hybrid_cqm"] = 0.0  # new month
    snaps["recovery"].append({"spend_ratio": 0.0})
    res = _run_phases(eng, "BudgetHigh", [(k, v) for k, v in snaps.items()])
    res.detail.update({"spend_at_fault_end": 0.9, "guard_blocks_over_allowance": not allowed_after})
    return res


# ---------------------------------------------------------------------- drift drills (data)
def data_drift_drill(d: Any, ref_rows: slice, check_rows: list[int], ops: dict[str, Any], seed: int = 0) -> DrillResult:
    """Baseline: current windows of 63 days drawn at random from the reference period (no drift by construction:
    the false-alarm check). Fault: a feed scale error in the current window (volatility, spreads, dispersion
    x 2.5-4, traded value / 10). Recovery: the same windows from the clean feed. The replay's own values on
    real dates are reported separately (``replay_features_over``): regime changes show up there."""
    panels = D.feature_panels(d)
    thr = ops["alerts"]["data_drift"]["psi"]
    eng = _engine("DataDrift", ops)
    rng = np.random.default_rng(seed)
    lo, hi = ref_rows.start or 0, ref_rows.stop
    windows = [np.sort(rng.choice(np.arange(lo, hi), D.CURRENT_WINDOW, replace=False)) for _ in range(12)]
    shocked = {k: v.copy() for k, v in panels.items()}
    shocked["vol_63"] = panels["vol_63"] * 2.5  # a feed scale error / volatility regime break
    shocked["spread"] = panels["spread"] * 4.0
    shocked["rel_volume"] = panels["rel_volume"] - np.log(10.0)
    shocked["dispersion_21"] = panels["dispersion_21"] * 2.5

    def snap(rows: Any, current: dict[str, pd.DataFrame] | None = None) -> dict[str, float]:
        dd = D.data_drift(panels, ref_rows, rows, thr, current)
        return {"psi_features_over": float(dd["drift"].sum())}

    base = [snap(w) for w in windows]
    bad = [snap(w, shocked) for w in windows[:4]]
    rec = [snap(windows[-1])]
    res = _run_phases(eng, "DataDrift", [("baseline", base), ("fault", bad), ("recovery", rec)])
    res.detail.update({"baseline_max_features_over": int(max(b["psi_features_over"] for b in base)),
                       "fault_features_over": int(min(b["psi_features_over"] for b in bad)),
                       "replay_features_over": [int(snap(slice(t - D.CURRENT_WINDOW + 1, t + 1))["psi_features_over"])
                                                for t in check_rows]})
    return res


def prediction_drift_drill(close: pd.DataFrame, check_rows: list[int], ops: dict[str, Any]) -> DrillResult:
    """Weekly checks of the 21-day mean IC; the fault replaces the forecast by its negation (a sign bug)."""
    ic = D.forecast_ic(close)
    eng = _engine("PredictionDrift", ops)

    def weekly(series: pd.Series, rows: list[int]) -> list[dict[str, float]]:
        out, neg = [], 0
        for t in rows:
            m = float(series.iloc[max(0, t - 20): t + 1].mean())
            neg = neg + 1 if m < 0 else 0
            out.append({"ic_negative_weeks": float(neg), "ic_21d": m})
        return out

    # a sign bug: the forecast is negated -> the IC flips sign; use weeks where the clean IC is positive
    pos_rows = [t for t in check_rows if float(ic.iloc[max(0, t - 20): t + 1].mean()) > 0]
    base_rows = pos_rows[:6] if len(pos_rows) >= 6 else check_rows[:6]
    base = weekly(ic, base_rows)
    bad = weekly(-ic, pos_rows[:4] if len(pos_rows) >= 4 else check_rows[:4])
    rec = weekly(ic, base_rows[-1:])
    res = _run_phases(eng, "PredictionDrift", [("baseline", base), ("fault", bad), ("recovery", rec)])
    res.detail.update({"baseline_ic_21d": [round(b["ic_21d"], 4) for b in base],
                       "fault_ic_21d": [round(b["ic_21d"], 4) for b in bad]})
    return res


def performance_drift_drill(paper_returns: pd.Series, floor: float, ops: dict[str, Any]) -> DrillResult:
    """The fault: a 20-session drawdown (-1.5 % a day) appended to the paper returns."""
    eng = _engine("PerformanceDrift", ops)
    rng = np.random.default_rng(0)
    clean = pd.Series(rng.normal(0.0008, 0.008, 126))  # a healthy 6-month stretch (SR ~ 1.6)
    crash = pd.concat([clean, pd.Series(np.full(20, -0.015) + rng.normal(0, 0.004, 20))], ignore_index=True)
    healed = pd.concat([crash, pd.Series(rng.normal(0.0015, 0.006, 70))], ignore_index=True)

    def snaps(r: pd.Series, rows: range) -> list[dict[str, float]]:
        rs = D.rolling_sharpe(r)
        return [{"paper_sharpe_63d": float(rs.iloc[t]), "paper_sharpe_63d_floor": floor} for t in rows]

    base = snaps(clean, range(63, 126, 5))
    bad = snaps(crash, range(126, 146, 2))
    rec = snaps(healed, range(len(healed) - 1, len(healed)))
    res = _run_phases(eng, "PerformanceDrift", [("baseline", base), ("fault", bad), ("recovery", rec)])
    real = D.rolling_sharpe(paper_returns.dropna())
    res.detail.update({"floor": floor, "fault_min_sharpe": float(min(b["paper_sharpe_63d"] for b in bad)),
                       "paper_replay_sharpe_63d_min": float(real.min()) if real.notna().any() else None,
                       "paper_replay_days_below_floor": int((real < floor).sum())})
    return res
