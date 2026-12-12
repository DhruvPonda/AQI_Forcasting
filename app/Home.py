"""AQI Forecasting dashboard — entry point.

Run with:  streamlit run app/Home.py
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

st.set_page_config(
    page_title="AQI Forecast · India",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from src import ui  # noqa: E402  (needs sys.path + page config first)

ui.inject_css()
ui.ensure_fresh_data()

# ── Sidebar: status + manual controls ───────────────────────────────
with st.sidebar:
    st.subheader("Data & model")
    status = ui.load_status_cached()
    metrics = ui.load_metrics() or {}
    st.caption(f"Data updated: **{ui.time_ago(status.get('last_update_ist'))}**")
    st.caption(f"Model trained: **{ui.time_ago(metrics.get('trained_at'))}**")
    if status.get("cities_failed"):
        st.warning("Some cities failed to update: "
                   + ", ".join(f["city"] for f in status["cities_failed"]))
    if st.button("🔄 Fetch latest data", width="stretch"):
        ui.manual_refresh()
        st.rerun()
    if st.button("🧠 Retrain model", width="stretch"):
        ui.manual_refresh(retrain=True)
        st.rerun()
    st.divider()
    st.caption("Data: Open-Meteo Air Quality (CAMS) & Weather APIs. "
               "AQI is the US EPA index, daily mean of hourly values.")

pages = [
    st.Page("views/overview.py", title="Overview", icon="🗺️", default=True),
    st.Page("views/city.py", title="City forecast", icon="📈", url_path="city"),
    st.Page("views/compare.py", title="Compare cities", icon="📊", url_path="compare"),
    st.Page("views/model.py", title="Model accuracy", icon="🎯", url_path="model"),
]
st.navigation(pages, position="top").run()
