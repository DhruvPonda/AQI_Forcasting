"""
AQI Dashboard — one city at a time.

User selects a city, then sees its AQI details, pollutant levels, and history.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CITIES
from src.collect import run_collection
from src.storage import storage
from src.utils import get_aqi_category_and_color

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AQI Dashboard",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    st.divider()
    if st.button("🔄 Fetch latest AQI data", use_container_width=True):
        with st.spinner("Fetching from Open-Meteo…"):
            result = run_collection(past_days=7)
        ok = len(result["cities_success"])
        fail = len(result["cities_failed"])
        if fail:
            st.warning(f"Done — {ok} OK, {fail} failed")
        else:
            st.success(f"Fetched AQI for {ok} cities ✓")
        st.cache_data.clear()


# ── Auto-fetch whenever the app opens ────────────────────────────────
if "auto_fetched" not in st.session_state:
    st.session_state["auto_fetched"] = True
    with st.spinner("Fetching latest AQI data from Open-Meteo…"):
        try:
            run_collection(past_days=7)
            st.cache_data.clear()
        except Exception as e:
            st.warning(f"Auto-fetch failed: {e}")


@st.cache_data(ttl=300)
def load_data():
    df = storage.load_parquet("processed/daily_dataset.parquet")
    if df is None or df.empty:
        try:
            run_collection(past_days=7)
            df = storage.load_parquet("processed/daily_dataset.parquet")
        except Exception:
            pass
    return df


daily_df = load_data()

# ── Header + city selector ───────────────────────────────────────────
st.title("🌬️ AQI Dashboard")
st.caption("Air Quality Index for Indian cities · Powered by Open-Meteo")

city_names = [c["name"] for c in CITIES]

if daily_df is not None and not daily_df.empty:
    cities_with_data = sorted(daily_df["city"].dropna().unique())
    # Put cities with data first, then any configured cities without data
    all_cities = list(dict.fromkeys(cities_with_data + city_names))
else:
    all_cities = city_names

selected_city = st.selectbox("Select a city", all_cities)

if daily_df is None or daily_df.empty:
    st.warning(
        "No AQI data available yet. Click **Fetch latest AQI data** in the sidebar to get started."
    )
    st.stop()

# ── Filter data for selected city ────────────────────────────────────
daily_df["date"] = pd.to_datetime(daily_df["date"], errors="coerce")
daily_df["us_aqi_mean"] = pd.to_numeric(daily_df["us_aqi_mean"], errors="coerce")

city_data = (
    daily_df[daily_df["city"] == selected_city]
    .dropna(subset=["us_aqi_mean"])
    .sort_values("date")
    .copy()
)

if city_data.empty:
    st.info(f"No AQI records found for **{selected_city}**. Fetch data from the sidebar.")
    st.stop()

# ── Latest AQI card ─────────────────────────────────────────────────
latest = city_data.iloc[-1]
aqi_val = float(latest["us_aqi_mean"])
category, color = get_aqi_category_and_color(aqi_val)
obs_date = latest["date"].strftime("%B %d, %Y") if pd.notna(latest["date"]) else "—"

st.markdown("---")

c1, c2, c3 = st.columns(3)
c1.metric("Current AQI", f"{aqi_val:.0f}")
c2.metric("Category", category)
c3.metric("Last Updated", obs_date)

# Color badge
st.markdown(
    f'<span style="display:inline-block;padding:6px 18px;border-radius:20px;'
    f'font-weight:600;font-size:0.9rem;color:#000;background:{color}">'
    f'{category}</span>',
    unsafe_allow_html=True,
)

# ── AQI trend chart ─────────────────────────────────────────────────
st.markdown("---")
st.subheader(f"AQI Trend — {selected_city}")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=city_data["date"],
    y=city_data["us_aqi_mean"],
    mode="lines+markers",
    name="US AQI",
    line=dict(color="#2997FF", width=2),
    marker=dict(size=5),
))

# Threshold reference lines
for threshold, label in [(50, "Good"), (100, "Moderate"), (150, "USG"), (200, "Unhealthy")]:
    fig.add_hline(
        y=threshold, line_dash="dot", line_color="rgba(255,255,255,0.15)",
        annotation_text=label, annotation_position="right",
        annotation_font_color="rgba(255,255,255,0.4)",
    )

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="US AQI",
    hovermode="x unified",
    height=380,
    margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font_color="#FAFAFA",
)
st.plotly_chart(fig, use_container_width=True)

# ── Pollutant breakdown ─────────────────────────────────────────────
pollutant_map = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "nitrogen_dioxide": "NO₂",
    "sulphur_dioxide": "SO₂",
    "ozone": "O₃",
    "carbon_monoxide": "CO",
}
available = {k: v for k, v in pollutant_map.items() if k in city_data.columns}

if available:
    st.markdown("---")
    st.subheader(f"Pollutant Levels — {selected_city}")

    fig_p = go.Figure()
    colors = ["#2997FF", "#FF7E00", "#00E400", "#FF4566", "#8F3F97", "#FFFF00"]
    for idx, (col, label) in enumerate(available.items()):
        fig_p.add_trace(go.Scatter(
            x=city_data["date"],
            y=pd.to_numeric(city_data[col], errors="coerce"),
            mode="lines",
            name=label,
            line=dict(color=colors[idx % len(colors)], width=2),
        ))

    fig_p.update_layout(
        xaxis_title="Date",
        yaxis_title="Concentration",
        hovermode="x unified",
        height=350,
        margin=dict(l=10, r=10, t=20, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA",
    )
    st.plotly_chart(fig_p, use_container_width=True)

# ── Data table ───────────────────────────────────────────────────────
st.markdown("---")
with st.expander(f"📋 View raw data for {selected_city}"):
    show_cols = ["date", "us_aqi_mean"] + [c for c in available if c in city_data.columns]
    table = city_data[show_cols].copy()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    table = table.rename(columns={"us_aqi_mean": "AQI", **available})
    st.dataframe(table, hide_index=True, use_container_width=True)


