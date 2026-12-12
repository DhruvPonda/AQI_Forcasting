"""Compare cities over a chosen period."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.utils import get_aqi_category_and_color

st.title("📊 Compare cities")

daily = ui.load_daily()
if daily is None:
    st.warning("No data yet — use **Fetch latest data** in the sidebar.")
    st.stop()

c1, c2, c3 = st.columns([3, 2, 1])
cities = c1.multiselect("Cities", ui.CITY_NAMES, default=ui.CITY_NAMES, key="cmp_cities")
period = c2.segmented_control("Period", ["30D", "90D", "1Y", "All"], default="90D", key="cmp_period") or "90D"
smooth = c3.toggle("7-day average", value=True, key="cmp_smooth")

if not cities:
    st.info("Pick at least one city.")
    st.stop()

end = daily["date"].max()
start = {"30D": end - pd.Timedelta(days=30), "90D": end - pd.Timedelta(days=90),
         "1Y": end - pd.Timedelta(days=365), "All": daily["date"].min()}[period]
d = daily[(daily["city"].isin(cities)) & (daily["date"] > start)].sort_values("date")

# ── Trend lines (colour follows the city, not its rank) ─────────────
fig = go.Figure()
for city in [c for c in ui.CITY_NAMES if c in cities]:
    s = d[d["city"] == city].set_index("date")["us_aqi_mean"]
    if smooth:
        s = s.rolling(7, min_periods=3).mean()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name=city, mode="lines",
                             line=dict(color=ui.CITY_COLORS[city], width=2),
                             hovertemplate=f"{city}: %{{y:.0f}}<extra></extra>"))
ymax = (d["us_aqi_mean"].max() if not d.empty else 200) * 1.08
ui.add_category_bands(fig, ymax)
fig.update_layout(hovermode="x unified", yaxis_title="US AQI" + (" (7-day avg)" if smooth else " (daily mean)"))
fig.update_yaxes(range=[0, ymax])
ui.style_fig(fig, height=430)
st.plotly_chart(fig, width="stretch")

# ── Summary table ────────────────────────────────────────────────────
st.subheader("Summary for the period")
summary = d.groupby("city").agg(
    mean=("us_aqi_mean", "mean"),
    median=("us_aqi_mean", "median"),
    worst=("us_aqi_mean", "max"),
    good=("us_aqi_mean", lambda s: (s <= 50).mean() * 100),
    unhealthy=("us_aqi_mean", lambda s: (s > 150).mean() * 100),
    days=("us_aqi_mean", "size"),
).sort_values("mean")
summary.insert(1, "category", summary["mean"].map(lambda v: get_aqi_category_and_color(v)[0]))
summary = summary.reset_index().rename(columns={
    "city": "City", "mean": "Average AQI", "category": "Average category", "median": "Median",
    "worst": "Worst day", "good": "Good days %", "unhealthy": "Unhealthy+ days %", "days": "Days",
})
st.dataframe(
    summary, hide_index=True, width="stretch",
    column_config={
        "Average AQI": st.column_config.NumberColumn(format="%.0f"),
        "Median": st.column_config.NumberColumn(format="%.0f"),
        "Worst day": st.column_config.NumberColumn(format="%.0f"),
        "Good days %": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
        "Unhealthy+ days %": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
    },
)

# ── Month × city heatmap ─────────────────────────────────────────────
st.subheader("Typical AQI by month")
st.caption("Average daily AQI for each calendar month across the full history")
all_d = daily[daily["city"].isin(cities)]
mm = all_d.groupby([all_d["city"], all_d["date"].dt.month])["us_aqi_mean"].mean().unstack()
mm = mm.reindex([c for c in ui.CITY_NAMES if c in mm.index])
months = [pd.Timestamp(2024, m, 1).strftime("%b") for m in mm.columns]
hover = [[f"<b>{c}</b> · {months[j]}<br>avg AQI {mm.iloc[i, j]:.0f}" for j in range(mm.shape[1])]
         for i, c in enumerate(mm.index)]
st.plotly_chart(ui.category_heatmap(mm, months, list(mm.index), hover, height=60 + 46 * len(mm)),
                width="stretch", config={"displayModeBar": False})
