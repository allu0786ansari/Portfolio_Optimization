"""Page 7: Operations - paper trading, drift monitors, alerts, registry and promotion audit (Phase 6)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data_utils import api_get, load_artifact_csv, load_artifact_json

st.set_page_config(page_title="Operations", page_icon="🛠️", layout="wide")
st.title("🛠️ Operations")

s = load_artifact_json("phase6/artifacts/real/summary.json")
if s is None:
    st.info("No Phase 6 artifacts found (runlog/phase6/artifacts/real).")
    st.stop()
g = s["gate"]
c1, c2, c3 = st.columns(3)
c1.metric("Exit gate", "PASS" if g["passed"] else "FAIL")
lt = s["load_test"]["classical_optimize"]
c2.metric("Classical /v2/optimize p99", f"{lt['p99_ms']:.0f} ms", f"SLO {s['slo']['classical_optimize_p99_ms']} ms")
c3.metric("Drills passed", sum(d["passed"] for d in s["drills"]) + int(s["promotion_drill"]["passed"]))

st.subheader("Paper trading (replay before the holdout)")
uni = st.selectbox("Universe", list(s["paper"]))
nav = load_artifact_csv(f"phase6/artifacts/real/paper_nav_{uni}.csv")
if nav is not None:
    nav["date"] = pd.to_datetime(nav["date"])
    st.plotly_chart(px.line(nav, x="date", y="nav", color="account", title=f"Paper NAV - {uni}"), use_container_width=True)
st.json(s["paper"][uni]["check"])

st.subheader("Monitors at each rebalance")
obs = load_artifact_csv("phase6/artifacts/real/monitor_observations.csv")
if obs is not None:
    o = obs[obs["universe"] == uni].copy()
    o["date"] = pd.to_datetime(o["date"])
    st.plotly_chart(px.line(o, x="date", y=["psi_features_over", "ic_21d", "paper_sharpe_63d", "paper_sharpe_63d_floor"],
                            title="Drift monitors"), use_container_width=True)
    st.dataframe(o[o["alerts"].fillna("") != ""][["date", "alerts"]], use_container_width=True)

st.subheader("Alert drills")
st.dataframe(pd.DataFrame(s["drills"])[["alert", "baseline_silent", "fired", "resolved", "passed"]], use_container_width=True)

st.subheader("Registry and promotion audit (live API)")
r = api_get("/v2/registry?audit_tail=50")
if r and "error" not in r:
    st.write("Aliases:", r["aliases"], "Audit chain valid:", r["audit_chain_valid"])
    st.dataframe(pd.DataFrame(r["audit"])[["ts", "event", "actor", "details"]], use_container_width=True)
else:
    st.caption("API not reachable; showing the replay's promotion drill instead.")
    st.json(s["promotion_drill"])
