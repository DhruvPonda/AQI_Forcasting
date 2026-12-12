"""Shared helpers for the Streamlit dashboard: data loading, refresh, styling, chart building."""

from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.collect import AQ_DAILY_KEY, AQ_HOURLY_KEY, CAMS_DAILY_KEY, WEATHER_KEY, load_status
from src.config import CITIES
from src.model import BACKTEST_KEY, FORECAST_KEY, METRICS_KEY, load_model
from src.pipeline import data_is_stale, run_pipeline
from src.storage import storage
from src.utils import (
    AQI_BANDS,
    POLLUTANT_LABELS,
    get_aqi_category_and_color,
    get_current_ist_time,
    text_color_for,
)

CITY_NAMES = [c["name"] for c in CITIES]
CITY_INFO = {c["name"]: c for c in CITIES}

# Fixed categorical order (dark-mode steps) — colour follows the city, never its rank.
_SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
CITY_COLORS = {name: _SERIES[i % len(_SERIES)] for i, name in enumerate(CITY_NAMES)}

TEXT = "#efefef"
TEXT_MUTED = "#9c9c9c"
GRID = "rgba(255,255,255,0.07)"
FORECAST_COLOR = "#338ced"
CAMS_COLOR = "#e76624"


# ── Data refresh ─────────────────────────────────────────────────────
def ensure_fresh_data() -> None:
    """Once per browser session: refresh data if stale, (re)train if needed, forecast."""
    if st.session_state.get("_data_checked"):
        return
    st.session_state["_data_checked"] = True

    has_history = storage.load_parquet(AQ_DAILY_KEY) is not None
    needs_model = load_model() is None
    stale = data_is_stale()
    if not (stale or needs_model or not has_history):
        return

    if not has_history:
        msg = "First run: downloading ~4 years of air-quality and weather history (about a minute)…"
    elif needs_model:
        msg = "Training the forecasting model…"
    else:
        msg = "Fetching the latest air-quality data and updating the forecast…"
    with st.spinner(msg):
        try:
            run_pipeline(refresh=stale or not has_history)
        except Exception as exc:
            st.warning(f"Data refresh failed: {exc}")
    st.cache_data.clear()


def manual_refresh(retrain: bool = False) -> None:
    with st.spinner("Retraining model…" if retrain else "Fetching latest data…"):
        run_pipeline(refresh=not retrain, retrain=retrain)
    st.cache_data.clear()


# ── Cached loaders ───────────────────────────────────────────────────
def _load(key: str) -> Optional[pd.DataFrame]:
    df = storage.load_parquet(key)
    if df is None or df.empty:
        return None
    for col in ("date", "anchor_date", "forecast_date", "target_date", "time"):
        if col in df:
            df[col] = pd.to_datetime(df[col])
    if "city" in df:
        df["city"] = df["city"].astype(str)
    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_daily() -> Optional[pd.DataFrame]:
    return _load(AQ_DAILY_KEY)


@st.cache_data(ttl=300, show_spinner=False)
def load_hourly() -> Optional[pd.DataFrame]:
    return _load(AQ_HOURLY_KEY)


@st.cache_data(ttl=300, show_spinner=False)
def load_cams() -> Optional[pd.DataFrame]:
    return _load(CAMS_DAILY_KEY)


@st.cache_data(ttl=300, show_spinner=False)
def load_weather() -> Optional[pd.DataFrame]:
    return _load(WEATHER_KEY)


@st.cache_data(ttl=300, show_spinner=False)
def load_forecast() -> Optional[pd.DataFrame]:
    return _load(FORECAST_KEY)


@st.cache_data(ttl=300, show_spinner=False)
def load_backtest() -> Optional[pd.DataFrame]:
    return _load(BACKTEST_KEY)


@st.cache_data(ttl=300, show_spinner=False)
def load_metrics() -> Optional[Dict[str, Any]]:
    return storage.load_json(METRICS_KEY)


@st.cache_data(ttl=60, show_spinner=False)
def load_status_cached() -> Dict[str, Any]:
    return load_status()


def current_conditions() -> pd.DataFrame:
    """Latest observed hour per city with dominant pollutant."""
    hourly = load_hourly()
    if hourly is None:
        return pd.DataFrame()
    obs = hourly[~hourly["is_forecast"]].dropna(subset=["us_aqi"])
    latest = obs.sort_values("time").groupby("city").tail(1).set_index("city")
    sub_cols = [f"us_aqi_{p}" for p in POLLUTANT_LABELS if f"us_aqi_{p}" in latest]
    latest["dominant"] = latest[sub_cols].astype(float).idxmax(axis=1).str.replace("us_aqi_", "", regex=False)
    return latest


def time_ago(iso_ts: Optional[str]) -> str:
    if not iso_ts:
        return "never"
    try:
        delta = get_current_ist_time() - datetime.fromisoformat(iso_ts)
    except ValueError:
        return "unknown"
    mins = int(delta.total_seconds() // 60)
    if mins < 1:
        return "just now"
    if mins < 60:
        return f"{mins} min ago"
    if mins < 60 * 24:
        return f"{mins // 60} h ago"
    return f"{mins // (60 * 24)} days ago"


# ── City selection shared across pages ──────────────────────────────
def city_selector(label: str = "City") -> str:
    if st.session_state.get("city") not in CITY_NAMES:
        st.session_state["city"] = CITY_NAMES[0]
    choice = st.segmented_control(
        label, CITY_NAMES, key="city_picker", default=st.session_state["city"],
        label_visibility="collapsed",
    )
    if choice:
        st.session_state["city"] = choice
    return st.session_state["city"]


# ── HTML snippets ────────────────────────────────────────────────────
def aqi_badge(aqi: Optional[float], small: bool = False) -> str:
    cat, color = get_aqi_category_and_color(aqi)
    size = "0.72rem" if small else "0.82rem"
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;font-weight:600;'
        f'font-size:{size};color:{text_color_for(color)};background:{color};white-space:nowrap">{cat}</span>'
    )


def inject_css() -> None:
    st.html("""
    <style>
      .block-container {padding-top: 4.5rem; max-width: 1300px;}
      .aqi-card {background:#1d2025;border:1px solid rgba(255,255,255,0.08);border-radius:14px;
                 padding:16px 18px;height:100%;}
      .aqi-card .city {font-size:1.05rem;font-weight:600;color:#efefef;}
      .aqi-card .state {font-size:0.78rem;color:#9c9c9c;}
      .aqi-card .value {font-size:2.6rem;font-weight:700;line-height:1.1;margin:8px 0 6px;}
      .aqi-card .meta {font-size:0.8rem;color:#9c9c9c;margin-top:10px;display:flex;justify-content:space-between;gap:8px;}
      .aqi-card .meta b {color:#efefef;font-weight:600;}
      .day-card {background:#1d2025;border:1px solid rgba(255,255,255,0.08);border-radius:12px;
                 padding:10px 8px;text-align:center;}
      .day-card .d {font-size:0.78rem;color:#9c9c9c;}
      .day-card .v {font-size:1.6rem;font-weight:700;color:#efefef;margin:2px 0 4px;}
      .day-card .r {font-size:0.7rem;color:#9c9c9c;margin-top:4px;}
      .day-card .w {font-size:0.72rem;color:#9c9c9c;margin-top:6px;line-height:1.5;}
      .advice {border-radius:12px;padding:14px 16px;background:#1d2025;border-left:6px solid;}
      .advice .t {font-weight:600;color:#efefef;margin-bottom:4px;}
      .advice .b {color:#c9c9c9;font-size:0.92rem;}
    </style>
    """)


# ── Plotly helpers ───────────────────────────────────────────────────
def style_fig(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=8, r=8, t=30, b=8),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, size=12),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1d2025", bordercolor="#444", font_color=TEXT),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showline=False, tickfont_color=TEXT_MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False, tickfont_color=TEXT_MUTED)
    return fig


def add_category_bands(fig: go.Figure, ymax: float) -> None:
    """Faint background bands for each AQI category, labelled on the right."""
    lower = 0
    for upper, label, short, color, _ in AQI_BANDS:
        if lower >= ymax:
            break
        top = min(upper, ymax)
        fig.add_hrect(y0=lower, y1=top, fillcolor=color, opacity=0.06, line_width=0, layer="below")
        fig.add_annotation(
            x=1, xref="paper", xanchor="right", y=(lower + top) / 2, yref="y",
            text=short, showarrow=False, font=dict(size=10, color=TEXT_MUTED),
        )
        lower = upper


def aqi_colorscale():
    """Discrete colourscale over 0–500 matching the EPA bands."""
    scale, lower = [], 0
    for upper, _, _, color, _ in AQI_BANDS:
        up = min(upper, 500)
        scale += [[lower / 500, color], [up / 500, color]]
        lower = up
    return scale


def category_heatmap(z: pd.DataFrame, x_labels, y_labels, hover_text, height: int = 320) -> go.Figure:
    """Heatmap coloured by AQI category, with per-cell value labels in a readable ink."""
    fig = go.Figure(go.Heatmap(
        z=z.values, x=x_labels, y=y_labels, zmin=0, zmax=500, colorscale=aqi_colorscale(),
        showscale=False, xgap=3, ygap=3, hoverinfo="text", text=hover_text,
    ))
    for yi, y in enumerate(y_labels):
        for xi, x in enumerate(x_labels):
            v = z.values[yi, xi]
            if pd.isna(v):
                continue
            color = get_aqi_category_and_color(v)[1]
            fig.add_annotation(x=x, y=y, text=f"{v:.0f}", showarrow=False,
                               font=dict(color=text_color_for(color), size=12))
    style_fig(fig, height=height, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return fig
