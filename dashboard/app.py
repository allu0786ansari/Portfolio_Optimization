"""Streamlit multi-page app entry point.

Run with: streamlit run dashboard/app.py

Pages are in dashboard/pages/ — Streamlit auto-discovers them
by filename prefix (1_, 2_, 3_, 4_) and shows them in the sidebar.
"""
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title = "Portfolio Optimization Engine",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── Sidebar ──────────────────────────────────────────────────────
st.sidebar.title("📈 Portfolio Optimizer")
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Portfolio optimisation platform (v2)**

Point-in-time data, CPCV-validated strategies, a quantum benchmark and a certified Solver Router.

---
**Stack**
- API v2 (FastAPI) + job workers
- Solver Router: SCIP, SA/Tabu/SB, QAOA sims, convex
- Monitoring: Prometheus / Grafana, drift monitors
- Paper trading + promotion workflow
""")
st.sidebar.markdown("---")
st.sidebar.caption("Navigate using the pages above ↑")

# ── Home page ─────────────────────────────────────────────────────
st.title("Portfolio Optimization Engine")
st.markdown("""
An end-to-end AI engineering project demonstrating:
- **Reinforcement Learning** for portfolio allocation (PPO/SAC agents)
- **MLOps** with MLflow experiment tracking and model registry
- **Walk-forward backtesting** across 11 market windows (5 years)
- **Production serving** via FastAPI with auto model hot-reload
- **CI/CD** with Docker and GitHub Actions

---
**Navigate using the sidebar** to explore:
- 📊 **Performance**, ⚖️ **Comparison**, 🔵 **Frontier** — v1 pages (kept for reference; see the warning on each)
- 🥧 **Allocation** — certified weights of the champion strategy from API v2 (`/v2/allocate`)
- 🧪 **Quantum Lab** — the pre-registered quantum benchmark (Phase 4)
- 🧭 **Router Decisions** — router evaluation and live decisions (Phase 5)
- 🛠️ **Operations** — paper trading, drift, alerts, registry and promotion audit (Phase 6)
""")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Universes", "3", "India, US, global")
with col2:
    st.metric("Data", "2010 -> today", "holdout locked from 2025-12-01")
with col3:
    st.metric("Champion", "1/N", "nothing beat it after DSR / SPA (Phase 3)")