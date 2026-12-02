"""Operational pipelines (run by workers; Airflow only enqueues them through the API).

* ``daily``: refresh data (download + curate), forward paper trading of the champion from
  ``forward_start`` (deterministic replay = identical to a stateful book), drift monitors,
  alert evaluation; writes the monitor snapshot that ``/metrics`` exports.
* ``retrain``: backtests of the registered challengers on the research window, statistical
  gate, registry update (shadow / archived) - the promotion workflow then advances at each
  paper-trading rebalance.
* ``benchmark``: nightly refresh of the router evaluation (``pfo-phase5 --quick``).

CLI: ``pfo-pipeline daily|retrain|benchmark``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(os.getenv("PFO_MONITOR_SNAPSHOT", ROOT / "artifacts" / "monitoring" / "latest.json"))
FORWARD_START = os.getenv("PFO_FORWARD_START", "2026-12-01")  # first session after the holdout window


def _sh(cmd: list[str]) -> None:
    logger.info("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def daily(universes: list[str], refresh: bool = True, curated_root: Path | None = None) -> dict[str, Any]:
    from pfo.data.curate import load_curated
    from pfo.mlops.registry import Registry
    from pfo.monitoring import drift as D
    from pfo.monitoring.alerts import AlertEngine, load_ops
    from pfo.paper.trader import PaperTrader

    t0 = time.time()
    if refresh:
        _sh([sys.executable, "-m", "pfo.data.download", "--universe", "both"])
        for u in universes:
            _sh([sys.executable, "-m", "pfo.data.curate", "--universe", u])
    ops = load_ops()
    reg = Registry(os.getenv("PFO_REGISTRY", ROOT / "artifacts" / "registry"))
    if not reg.aliases().get("champion"):
        m = reg.register("equal_weight", {"strategy": "equal_weight"}, actor="pipeline")
        reg.set_alias("champion", m, actor="pipeline", reason="initial champion")
    snap: dict[str, Any] = {"generated_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "universes": {}}
    worst: dict[str, float] = {}
    for u in universes:
        d = load_curated(u, curated_root or Path(os.getenv("PFO_CURATED", ROOT / "data" / "curated")))
        start = int(d.dates.searchsorted(pd.Timestamp(FORWARD_START)))
        last = len(d.dates) - 1
        panels = D.feature_panels(d)
        ref = slice(max(0, last - (D.REFERENCE_YEARS + 1) * 252), last - 252)
        dd = D.data_drift(panels, ref, slice(last - D.CURRENT_WINDOW + 1, last + 1), ops["alerts"]["data_drift"]["psi"])
        ic = D.forecast_ic(d.close)
        weekly = [float(ic.iloc[max(0, t - 20): t + 1].mean()) for t in range(last - 20 * 5, last + 1, 5)]
        neg = D.ic_negative_weeks(ic, last)
        out: dict[str, Any] = {"last_date": str(d.dates[last].date()), "psi": dd.set_index("feature")["psi"].round(4).to_dict(),
                               "psi_features_over_threshold": int(dd["drift"].sum()), "ic_21d": weekly[-1],
                               "ic_negative_weeks": neg}
        if start <= last:  # forward paper trading exists only after the holdout window
            pt = ops["paper_trading"]
            trader = PaperTrader(d, reg, pt["accounts"], pt["initial_capital"].get(u, 1e5),
                                 ops["promotion"]["canary_fraction"], pt["rebalance_sessions"])
            trader.run(start, last)
            led = Path(os.getenv("PFO_PAPER_DIR", ROOT / "artifacts" / "paper")) / f"ledger_{u}.sqlite"
            trader.ledger.save(led)
            nav = pd.DataFrame(trader.ledger.nav)
            r = nav[nav["account"] == trader.accounts[-1].id]["ret"].reset_index(drop=True)
            rs = D.rolling_sharpe(r)
            from pfo.reports.phase6 import backtests

            spec = reg.resolve("champion")[1]["spec"]
            from pfo import holdout

            bt = backtests(d, holdout.research_end(d.dates), [spec])[spec["strategy"]]  # floor from research data only
            out.update({"paper_days": int(len(r)), "paper_nav": float(trader.accounts[-1].nav),
                        "paper_sharpe_63d": float(rs.iloc[-1]) if len(rs) and np.isfinite(rs.iloc[-1]) else None,
                        "paper_sharpe_63d_floor": D.sharpe_floor(bt.iloc[-5 * 252:])})
        else:
            out["paper_days"] = 0
        snap["universes"][u] = out
        worst["psi_features_over_threshold"] = max(worst.get("psi_features_over_threshold", 0), out["psi_features_over_threshold"])
        worst["ic_negative_weeks"] = max(worst.get("ic_negative_weeks", 0), neg)
    snap["worst"] = worst
    eng = AlertEngine()
    snap["alerts"] = eng.evaluate(time.time(), {"psi_features_over": worst.get("psi_features_over_threshold", 0),
                                                "ic_negative_weeks": worst.get("ic_negative_weeks", 0)})
    snap["seconds"] = round(time.time() - t0, 1)
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")
    return snap


def retrain(universes: list[str]) -> dict[str, Any]:
    from pfo import holdout
    from pfo.data.curate import load_curated
    from pfo.mlops.promotion import Promoter
    from pfo.mlops.registry import Registry
    from pfo.monitoring.alerts import load_ops
    from pfo.reports.phase6 import CHALLENGERS, backtests, gate_all

    ops = load_ops()
    reg = Registry(os.getenv("PFO_REGISTRY", ROOT / "artifacts" / "registry"))
    promoter = Promoter(reg, ops["promotion"])
    out: dict[str, Any] = {}
    for u in universes:
        d = load_curated(u, Path(os.getenv("PFO_CURATED", ROOT / "data" / "curated")))
        end = holdout.research_end(d.dates)  # research window only until Phase 7 unlocks the holdout
        bt = backtests(d, end, [{"strategy": "equal_weight"}, *CHALLENGERS])
        gates = gate_all(bt, ops["promotion"]["gate"], d.dates[d.first_investable() + 252], 2000)
        models = {spec["strategy"]: reg.register(spec["strategy"], spec, {"gate": gates[spec["strategy"]].as_dict(),
                                                                          "universe": u}, actor="retrain")
                  for spec in CHALLENGERS}
        for k, v in promoter.submit_round(models, gates, actor="retrain").items():
            out[f"{u}:{models[k]}"] = v
    return out


def benchmark() -> dict[str, Any]:
    _sh([sys.executable, "-m", "pfo.reports.phase5", "--quick", "--out", "reports/phase5/nightly"])
    return {"report": "reports/phase5/nightly/report.md"}


def main() -> int:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipeline", choices=["daily", "retrain", "benchmark"])
    ap.add_argument("--universes", nargs="+", default=["A", "B"])
    ap.add_argument("--no-refresh", action="store_true", help="daily: skip download + curate")
    a = ap.parse_args()
    if a.pipeline == "daily":
        res = daily(a.universes, refresh=not a.no_refresh)
    elif a.pipeline == "retrain":
        res = retrain(a.universes)
    else:
        res = benchmark()
    print(json.dumps(res, indent=2, default=str))
    return 0
