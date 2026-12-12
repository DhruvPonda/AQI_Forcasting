"""Overview: current AQI for every city, 7-day forecast grid and a map."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.utils import POLLUTANT_LABELS, get_aqi_category_and_color

st.title("🌬️ Air Quality Forecast — India")
status = ui.load_status_cached()
st.caption(
    f"Live US AQI and 7-day machine-learning forecast for {len(ui.CITY_NAMES)} cities · "
    f"updated {ui.time_ago(status.get('last_update_ist'))}"
)

now = ui.current_conditions()
forecast = ui.load_forecast()
daily = ui.load_daily()

if now.empty or forecast is None:
    st.warning("No data yet — use **Fetch latest data** in the sidebar.")
    st.stop()

# ── City cards ───────────────────────────────────────────────────────
st.subheader("Right now")
cols = st.columns(3)
for i, city in enumerate(ui.CITY_NAMES):
    if city not in now.index:
        continue
    row = now.loc[city]
    aqi = float(row["us_aqi"])
    _, color = get_aqi_category_and_color(aqi)
    fc = forecast[forecast["city"] == city].set_index("horizon")
    tomorrow = fc["predicted_aqi"].get(2)
    peak = fc.loc[fc["predicted_aqi"].idxmax()] if not fc.empty else None
    arrow = ""
    if tomorrow is not None:
        diff = tomorrow - aqi
        arrow = "↑" if diff > 10 else "↓" if diff < -10 else "→"
    dom = POLLUTANT_LABELS.get(row["dominant"], row["dominant"])
    peak_txt = (f"<b>{peak['predicted_aqi']:.0f}</b> on {peak['forecast_date']:%a}"
                if peak is not None else "—")
    tomorrow_txt = f"<b>{tomorrow:.0f}</b> {arrow}" if tomorrow is not None else "—"
    with cols[i % 3]:
        st.html(f"""
        <div class="aqi-card" style="border-top:4px solid {color}">
          <div class="city">{city}</div>
          <div class="state">{ui.CITY_INFO[city].get('state', '')} · as of {row['time']:%H:%M}</div>
          <div class="value" style="color:#efefef">{aqi:.0f}</div>
          {ui.aqi_badge(aqi)}
          <div class="meta">
            <span>Main pollutant <b>{dom}</b></span>
            <span>Tomorrow {tomorrow_txt}</span>
            <span>7-day peak {peak_txt}</span>
          </div>
        </div>""")

# ── Forecast grid ────────────────────────────────────────────────────
st.subheader("7-day forecast")
st.caption("Predicted daily mean US AQI. Colour shows the EPA category; hover for the likely range.")
grid = forecast.pivot(index="city", columns="forecast_date", values="predicted_aqi")
grid = grid.reindex([c for c in ui.CITY_NAMES if c in grid.index])
lo = forecast.pivot(index="city", columns="forecast_date", values="lower_bound").reindex(grid.index)
hi = forecast.pivot(index="city", columns="forecast_date", values="upper_bound").reindex(grid.index)
x_labels = [d.strftime("%a %d %b") for d in grid.columns]
hover = [
    [
        f"<b>{city}</b> · {x_labels[j]}<br>AQI {grid.iloc[i, j]:.0f} "
        f"({get_aqi_category_and_color(grid.iloc[i, j])[0]})<br>"
        f"Likely range {lo.iloc[i, j]:.0f}–{hi.iloc[i, j]:.0f}"
        for j in range(grid.shape[1])
    ]
    for i, city in enumerate(grid.index)
]
fig = ui.category_heatmap(grid, x_labels, list(grid.index), hover, height=60 + 48 * len(grid))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ── Map + ranking ────────────────────────────────────────────────────
left, right = st.columns([3, 2])
with left:
    st.subheader("Map")
    m = now.reset_index()
    m["lat"] = m["city"].map(lambda c: ui.CITY_INFO[c]["lat"])
    m["lon"] = m["city"].map(lambda c: ui.CITY_INFO[c]["lon"])
    m["color"] = m["us_aqi"].map(lambda v: get_aqi_category_and_color(v)[1])
    m["cat"] = m["us_aqi"].map(lambda v: get_aqi_category_and_color(v)[0])
    fmap = go.Figure(go.Scattermap(
        lat=m["lat"], lon=m["lon"], mode="markers+text",
        marker=dict(size=m["us_aqi"].clip(40, 300) / 6 + 14, color=m["color"], opacity=0.9),
        text=[f"{c} {v:.0f}" for c, v in zip(m["city"], m["us_aqi"])],
        textposition="top center", textfont=dict(color="#efefef", size=12),
        hovertext=[f"<b>{c}</b><br>AQI {v:.0f} · {k}" for c, v, k in zip(m["city"], m["us_aqi"], m["cat"])],
        hoverinfo="text",
    ))
    fmap.update_layout(
        map=dict(style="carto-darkmatter", center=dict(lat=22.5, lon=79.5), zoom=3.6),
        height=470, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
    )
    st.plotly_chart(fmap, width="stretch", config={"displayModeBar": False})

with right:
    st.subheader("Last 30 days")
    st.caption("Share of days in each AQI category")
    recent = daily[daily["date"] > daily["date"].max() - pd.Timedelta(days=30)].copy()
    recent["cat"] = recent["us_aqi_mean"].map(lambda v: get_aqi_category_and_color(v)[0])
    order = [b[1] for b in ui.AQI_BANDS]
    share = (recent.groupby(["city", "cat"]).size().unstack(fill_value=0)
             .reindex(columns=order, fill_value=0))
    share = share.reindex([c for c in ui.CITY_NAMES if c in share.index])
    fbar = go.Figure()
    for upper, label, short, color, _ in ui.AQI_BANDS:
        if share[label].sum() == 0:
            continue
        fbar.add_trace(go.Bar(
            y=share.index, x=share[label], name=short, orientation="h",
            marker=dict(color=color, line=dict(color="#0e1117", width=2)),
            hovertemplate=f"%{{y}}: %{{x}} days {short}<extra></extra>",
        ))
    fbar.update_layout(barmode="stack", legend_traceorder="normal")
    ui.style_fig(fbar, height=470)
    fbar.update_yaxes(autorange="reversed", showgrid=False)
    fbar.update_xaxes(title="days")
    st.plotly_chart(fbar, width="stretch", config={"displayModeBar": False})

with st.expander("What do the AQI categories mean?"):
    st.html("".join(
        f'<div style="margin:6px 0">{ui.aqi_badge(b[0] if b[0] != float("inf") else 400)} '
        f'<span style="color:#9c9c9c;font-size:0.85rem">'
        f'{"0" if i == 0 else int(ui.AQI_BANDS[i-1][0]) + 1}–{"500" if b[0] == float("inf") else int(b[0])}'
        f' · {b[4]}</span></div>'
        for i, b in enumerate(ui.AQI_BANDS)
    ))
