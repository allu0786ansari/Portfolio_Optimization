"""Page 5: Quantum Lab - the pre-registered quantum benchmark (Phase 4), proposal section 10.6."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data_utils import load_artifact_csv, load_artifact_json

st.set_page_config(page_title="Quantum Lab", page_icon="🧪", layout="wide")
st.title("🧪 Quantum Lab")
st.caption("Pre-registered benchmark of quantum, quantum-inspired and classical solvers (Phase 4, RQ3)")

summary = load_artifact_json("phase4/artifacts/real/summary.json")
per = load_artifact_csv("phase4/artifacts/real/per_instance.csv")
if summary is None or per is None:
    st.warning("No Phase 4 artifacts found (runlog/phase4/artifacts/real). Run the Phase 4 workflow first.")
    st.stop()

g = summary["gate"]
c1, c2, c3 = st.columns(3)
c1.metric("Exit gate", "PASS" if g["passed"] else "FAIL")
c2.metric("Instances", summary["n_instances"])
c3.metric("Seeds per cell", len(summary["config"]["seeds"]))

st.subheader("Leaderboard by class")
lb = pd.DataFrame(summary["statistics"]["by_class"])
cls = st.selectbox("Problem class", sorted(lb["problem"].unique()))
view = lb[lb["problem"] == cls][["solver", "instances", "median_raw_gap", "median_pp_gap", "mean_p_hit",
                                 "mean_feasible_rate", "median_seconds", "median_tts99_s"]]
st.dataframe(view.sort_values("median_raw_gap").style.format({"median_raw_gap": "{:.2%}", "median_pp_gap": "{:.2%}",
                                                               "mean_p_hit": "{:.2f}", "mean_feasible_rate": "{:.2f}",
                                                               "median_seconds": "{:.3g}", "median_tts99_s": "{:.3g}"}),
             use_container_width=True)

st.subheader("Optimality gap vs size")
p = per[per["problem"] == cls].copy()
p["n_assets"] = p["instance"].str.extract(r"_N(\d+)_").astype(int)
p["raw gap (capped 1000 %)"] = p["median_raw_gap"].clip(upper=10)
fig = px.line(p.groupby(["solver", "n_assets"], as_index=False)["raw gap (capped 1000 %)"].median(),
              x="n_assets", y="raw gap (capped 1000 %)", color="solver", markers=True, log_y=True)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Time to solution (TTS99) vs size")
t = p.replace([float("inf")], pd.NA).dropna(subset=["tts99_s"])
if len(t):
    st.plotly_chart(px.scatter(t, x="n_assets", y="tts99_s", color="solver", log_y=True), use_container_width=True)
else:
    st.info("No solver reached the 0.1 % target on this class.")

st.subheader("Hypotheses")
for k, v in summary["statistics"]["hypotheses"].items():
    st.markdown(f"**{k}**: {'supported' if v.get('supported') else 'not supported' if v.get('supported') is False else 'n/a'}")
st.caption("Hardware: " + "; ".join(r["status"] for r in summary["hardware"]))
