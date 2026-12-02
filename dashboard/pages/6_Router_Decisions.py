"""Page 6: Router Decisions - the Solver Router's evaluation (Phase 5) and live decisions from API v2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data_utils import api_get, load_artifact_csv, load_artifact_json

st.set_page_config(page_title="Router Decisions", page_icon="🧭", layout="wide")
st.title("🧭 Router Decisions")
st.caption("Which solver the router picks, why (features -> predicted utility), and what it costs")

s = load_artifact_json("phase5/artifacts/real/summary.json")
if s is not None:
    st.subheader("Held-out evaluation (deployed router)")
    pol = pd.DataFrame(s["policies"]["deployed"])[["policy", "median_regret", "within_1pct", "infeasible",
                                                   "mean_cpu_s", "median_latency_s"]]
    st.dataframe(pol.style.format({"median_regret": "{:.3%}", "within_1pct": "{:.1%}", "mean_cpu_s": "{:.2f}",
                                   "median_latency_s": "{:.2f}"}), use_container_width=True)
    ev = load_artifact_csv("phase5/artifacts/real/policy_eval_deployed.csv")
    if ev is not None:
        le = ev[ev["policy"] == "learned"]
        st.plotly_chart(px.histogram(le, x="chosen", color="problem", title="Learned policy: chosen solver by class"),
                        use_container_width=True)
        st.plotly_chart(px.box(ev[ev["policy"].isin(["learned", "race_all", "single_best", "safety_net_only"])],
                               x="policy", y="cpu_s", log_y=True, title="CPU seconds per request"),
                        use_container_width=True)
else:
    st.info("No Phase 5 artifacts found (runlog/phase5/artifacts/real).")

st.subheader("Live decisions (API v2)")
d = api_get("/v2/router/decisions?limit=100")
if d is None or "error" in d:
    st.warning(f"API not reachable or not authorised: {d.get('error') if d else ''}. Set API_URL and API_KEY.")
else:
    df = pd.DataFrame(d["decisions"])
    if df.empty:
        st.info("No optimisation requests yet.")
    else:
        df["created"] = pd.to_datetime(df["created"], unit="s")
        st.dataframe(df[["created", "problem", "problem_class", "policy", "chosen", "objective", "fallback", "total_ms"]],
                     use_container_width=True)
        st.caption("Top predicted utilities of the latest learned decision:")
        latest = next((x for x in d["decisions"] if x["decision"]), None)
        if latest:
            st.dataframe(pd.DataFrame(latest["decision"]), use_container_width=True)
