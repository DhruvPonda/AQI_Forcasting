"""City detail: current conditions, 7-day forecast, hourly outlook, pollutants, seasonal patterns."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.utils import (
    AQI_BANDS,
    POLLUTANT_LABELS,
    get_aqi_category_and_color,
    get_aqi_short_label,
    get_health_advice,
)

city = ui.city_selector()
info = ui.CITY_INFO[city]
st.title(f"{city}")
st.caption(f"{info.get('state', '')} · {info['lat']:.2f}°N, {info['lon']:.2f}°E")

daily = ui.load_daily()
forecast = ui.load_forecast()
cams = ui.load_cams()
hourly = ui.load_hourly()
now = ui.current_conditions()

if daily is None or forecast is None or now.empty or city not in now.index:
    st.warning("No data for this city yet — use **Fetch latest data** in the sidebar.")
    st.stop()

hist = daily[daily["city"] == city].sort_values("date")
fc = forecast[forecast["city"] == city].sort_values("horizon")
cur = now.loc[city]
cur_aqi = float(cur["us_aqi"])
cat, color = get_aqi_category_and_color(cur_aqi)

# ── Current conditions ───────────────────────────────────────────────
g_col, info_col = st.columns([2, 3])
with g_col:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=cur_aqi,
        number=dict(font=dict(size=54, color=ui.TEXT)),
        title=dict(text=f"US AQI now · {cur['time']:%d %b %H:%M}", font=dict(size=13, color=ui.TEXT_MUTED)),
        gauge=dict(
            axis=dict(range=[0, 400], tickcolor=ui.TEXT_MUTED, tickfont=dict(color=ui.TEXT_MUTED)),
            bar=dict(color="#efefef", thickness=0.25),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[lo, min(hi, 400)], color=c)
                   for lo, (hi, _, _, c, _) in zip([0] + [b[0] for b in AQI_BANDS[:-1]], AQI_BANDS)],
        ),
    ))
    ui.style_fig(gauge, height=250, legend=False)
    gauge.update_layout(margin=dict(l=25, r=25, t=50, b=0))
    st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})

with info_col:
    st.html(f"""
    <div class="advice" style="border-left-color:{color}">
      <div class="t">{ui.aqi_badge(cur_aqi)} &nbsp; Main pollutant: {POLLUTANT_LABELS.get(cur['dominant'], cur['dominant'])}</div>
      <div class="b">{get_health_advice(cur_aqi)}</div>
    </div>""")
    m1, m2, m3 = st.columns(3)
    today_fc = fc[fc["horizon"] == 1]
    tom_fc = fc[fc["horizon"] == 2]
    yesterday = hist.iloc[-1]
    if not today_fc.empty:
        m1.metric("Today (daily avg)", f"{today_fc['predicted_aqi'].iloc[0]:.0f}",
                  f"{today_fc['predicted_aqi'].iloc[0] - yesterday['us_aqi_mean']:+.0f} vs yesterday",
                  delta_color="inverse", border=True)
    if not tom_fc.empty:
        m2.metric("Tomorrow", f"{tom_fc['predicted_aqi'].iloc[0]:.0f}",
                  get_aqi_short_label(tom_fc["predicted_aqi"].iloc[0]),
                  delta_color="off", border=True)
    if not fc.empty:
        peak = fc.loc[fc["predicted_aqi"].idxmax()]
        m3.metric("7-day peak", f"{peak['predicted_aqi']:.0f}", f"{peak['forecast_date']:%A}",
                  delta_color="off", border=True)

# ── Forecast cards ───────────────────────────────────────────────────
st.subheader("7-day forecast")
cards = st.columns(len(fc)) if not fc.empty else []
for col, (_, r) in zip(cards, fc.iterrows()):
    day = "Today" if r["horizon"] == 1 else r["forecast_date"].strftime("%a")
    rain = r.get("precipitation", 0) or 0
    with col:
        st.html(f"""
        <div class="day-card">
          <div class="d">{day} · {r['forecast_date']:%d %b}</div>
          <div class="v">{r['predicted_aqi']:.0f}</div>
          {ui.aqi_badge(r['predicted_aqi'], small=True)}
          <div class="r">range {r['lower_bound']:.0f}–{r['upper_bound']:.0f}</div>
          <div class="w">🌡 {r.get('temperature', float('nan')):.0f}°C · 💨 {r.get('wind_speed', float('nan')):.0f} km/h<br>
          {'🌧 ' + f'{rain:.1f} mm' if rain >= 0.5 else '☀️ dry'}</div>
        </div>""")

# ── History + forecast chart ─────────────────────────────────────────
days_back = st.segmented_control("History window", [30, 60, 90, 180], default=60,
                                 format_func=lambda d: f"{d} days", key="hist_window") or 60
recent = hist[hist["date"] > hist["date"].max() - pd.Timedelta(days=days_back)]
city_cams = cams[cams["city"] == city] if cams is not None else pd.DataFrame()

fig = go.Figure()
if not fc.empty:
    band_x = pd.concat([fc["forecast_date"], fc["forecast_date"][::-1]])
    band_y = pd.concat([fc["upper_bound"], fc["lower_bound"][::-1]])
    fig.add_trace(go.Scatter(
        x=band_x, y=band_y, fill="toself", fillcolor="rgba(51,140,237,0.18)", line=dict(width=0),
        name=f"{int((ui.load_metrics() or {}).get('interval', 0.8) * 100)}% range", hoverinfo="skip",
    ))
fig.add_trace(go.Scatter(
    x=recent["date"], y=recent["us_aqi_mean"], name="Observed", mode="lines",
    line=dict(color="#efefef", width=2),
    hovertemplate="%{y:.0f}<extra>Observed</extra>",
))
if not fc.empty:
    link_x = [recent["date"].iloc[-1]] + fc["forecast_date"].tolist()
    link_y = [recent["us_aqi_mean"].iloc[-1]] + fc["predicted_aqi"].tolist()
    fig.add_trace(go.Scatter(
        x=link_x, y=link_y, name="Our forecast", mode="lines+markers",
        line=dict(color=ui.FORECAST_COLOR, width=2, dash="dash"), marker=dict(size=8),
        hovertemplate="%{y:.0f}<extra>Our forecast</extra>",
    ))
if not city_cams.empty:
    fig.add_trace(go.Scatter(
        x=city_cams["date"], y=city_cams["us_aqi_mean"], name="CAMS forecast (Open-Meteo)",
        mode="lines+markers", line=dict(color=ui.CAMS_COLOR, width=2, dash="dot"), marker=dict(size=8),
        hovertemplate="%{y:.0f}<extra>CAMS</extra>",
    ))
ymax = max(recent["us_aqi_mean"].max(), fc["upper_bound"].max() if not fc.empty else 0) * 1.12
ui.add_category_bands(fig, ymax)
fig.add_vline(x=hist["date"].max() + pd.Timedelta(hours=12), line_dash="dot", line_color="#666")
fig.update_layout(hovermode="x unified", yaxis_title="Daily mean US AQI")
fig.update_yaxes(range=[0, ymax])
ui.style_fig(fig, height=420)
st.plotly_chart(fig, width="stretch")
st.caption("Our forecast is a gradient-boosted model trained on 4 years of history and the weather forecast. "
           "CAMS is the physics-based forecast Open-Meteo publishes — shown for comparison.")

# ── Hourly outlook ───────────────────────────────────────────────────
if hourly is not None:
    st.subheader("Hourly — last 3 days and next 4 days (CAMS)")
    h = hourly[hourly["city"] == city].sort_values("time")
    obs, fut = h[~h["is_forecast"]], h[h["is_forecast"]]
    fh = go.Figure()
    fh.add_trace(go.Scatter(x=obs["time"], y=obs["us_aqi"], name="Observed", mode="lines",
                            line=dict(color="#efefef", width=2), hovertemplate="%{y:.0f}<extra>Observed</extra>"))
    if not fut.empty:
        fh.add_trace(go.Scatter(
            x=pd.concat([obs["time"].tail(1), fut["time"]]), y=pd.concat([obs["us_aqi"].tail(1), fut["us_aqi"]]),
            name="CAMS hourly forecast", mode="lines", line=dict(color=ui.CAMS_COLOR, width=2, dash="dot"),
            hovertemplate="%{y:.0f}<extra>CAMS</extra>"))
    ymax_h = h["us_aqi"].max() * 1.12
    ui.add_category_bands(fh, ymax_h)
    fh.add_vline(x=cur["time"], line_dash="dot", line_color="#666")
    fh.add_annotation(x=cur["time"], y=ymax_h, text="now", showarrow=False, yanchor="top",
                      font=dict(color=ui.TEXT_MUTED, size=11), xshift=16)
    fh.update_layout(hovermode="x unified", yaxis_title="US AQI")
    fh.update_yaxes(range=[0, ymax_h])
    ui.style_fig(fh, height=320)
    st.plotly_chart(fh, width="stretch")

# ── Pollutants ───────────────────────────────────────────────────────
st.subheader("Pollutants")
p_left, p_right = st.columns([2, 3])
with p_left:
    st.caption("Sub-index per pollutant right now — the highest one sets the AQI")
    subs = {POLLUTANT_LABELS[p]: float(cur[f"us_aqi_{p}"]) for p in POLLUTANT_LABELS
            if f"us_aqi_{p}" in cur and pd.notna(cur[f"us_aqi_{p}"])}
    subs = dict(sorted(subs.items(), key=lambda kv: kv[1]))
    colors = [get_aqi_category_and_color(v)[1] for v in subs.values()]
    fp = go.Figure(go.Bar(
        x=list(subs.values()), y=list(subs.keys()), orientation="h",
        marker=dict(color=colors, cornerradius=4),
        text=[f"{v:.0f}" for v in subs.values()], textposition="outside",
        textfont=dict(color=ui.TEXT), cliponaxis=False,
        hovertemplate="%{y}: sub-AQI %{x:.0f}<extra></extra>",
    ))
    ui.style_fig(fp, height=300, legend=False)
    fp.update_xaxes(range=[0, max(subs.values()) * 1.2 if subs else 100], showgrid=False, showticklabels=False)
    st.plotly_chart(fp, width="stretch", config={"displayModeBar": False})

with p_right:
    units = {"carbon_monoxide": "µg/m³"}
    pol = st.selectbox("Pollutant trend (daily mean, µg/m³)", list(POLLUTANT_LABELS),
                       format_func=lambda p: POLLUTANT_LABELS[p], key="pollutant")
    pr = hist[hist["date"] > hist["date"].max() - pd.Timedelta(days=days_back)]
    ft = go.Figure(go.Scatter(x=pr["date"], y=pr[pol], mode="lines", line=dict(color=ui.FORECAST_COLOR, width=2),
                              hovertemplate=f"%{{x|%d %b}}: %{{y:.1f}} {units.get(pol, 'µg/m³')}<extra></extra>"))
    ui.style_fig(ft, height=250, legend=False)
    ft.update_yaxes(title=f"{POLLUTANT_LABELS[pol]} µg/m³", rangemode="tozero")
    st.plotly_chart(ft, width="stretch")

# ── Seasonal patterns ────────────────────────────────────────────────
st.subheader("Seasonal pattern")
s_left, s_right = st.columns([2, 3])
with s_left:
    st.caption(f"Average daily AQI by month ({hist['date'].dt.year.min()}–{hist['date'].dt.year.max()})")
    monthly = hist.groupby(hist["date"].dt.month)["us_aqi_mean"].mean()
    month_names = [pd.Timestamp(2024, m, 1).strftime("%b") for m in monthly.index]
    fm = go.Figure(go.Bar(
        x=month_names, y=monthly.values,
        marker=dict(color=[get_aqi_category_and_color(v)[1] for v in monthly.values], cornerradius=4),
        hovertemplate="%{x}: avg AQI %{y:.0f}<extra></extra>",
    ))
    ui.style_fig(fm, height=300, legend=False)
    fm.update_xaxes(showgrid=False)
    st.plotly_chart(fm, width="stretch", config={"displayModeBar": False})

with s_right:
    years = sorted(hist["date"].dt.year.unique(), reverse=True)
    year = st.selectbox("Calendar year", years, key="cal_year")
    yr = hist[hist["date"].dt.year == year].copy()
    yr["week"] = ((yr["date"] - pd.Timestamp(year, 1, 1)).dt.days + pd.Timestamp(year, 1, 1).dayofweek) // 7
    yr["dow"] = yr["date"].dt.dayofweek
    z = yr.pivot(index="dow", columns="week", values="us_aqi_mean").reindex(range(7))
    dates = yr.pivot(index="dow", columns="week", values="date").reindex(range(7))
    hover = [[(f"{dates.iloc[i, j]:%a %d %b %Y}: AQI {z.iloc[i, j]:.0f}" if pd.notna(z.iloc[i, j]) else "")
              for j in range(z.shape[1])] for i in range(7)]
    fc_cal = go.Figure(go.Heatmap(
        z=z.values, x=z.columns, y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        zmin=0, zmax=500, colorscale=ui.aqi_colorscale(), showscale=False, xgap=2, ygap=2,
        text=hover, hoverinfo="text",
    ))
    ui.style_fig(fc_cal, height=250, legend=False)
    fc_cal.update_yaxes(autorange="reversed", showgrid=False)
    month_starts = [((pd.Timestamp(year, m, 1) - pd.Timestamp(year, 1, 1)).days
                     + pd.Timestamp(year, 1, 1).dayofweek) // 7 for m in range(1, 13)]
    fc_cal.update_xaxes(showgrid=False, tickvals=month_starts,
                        ticktext=[pd.Timestamp(2024, m, 1).strftime("%b") for m in range(1, 13)])
    st.plotly_chart(fc_cal, width="stretch", config={"displayModeBar": False})

# ── Data ─────────────────────────────────────────────────────────────
with st.expander(f"📋 Daily data for {city}"):
    show = hist[["date", "us_aqi_mean", "us_aqi_max", "dominant_pollutant"] + list(POLLUTANT_LABELS)].copy()
    show = show.sort_values("date", ascending=False)
    show["dominant_pollutant"] = show["dominant_pollutant"].map(POLLUTANT_LABELS).fillna(show["dominant_pollutant"])
    show = show.rename(columns={"date": "Date", "us_aqi_mean": "AQI (mean)", "us_aqi_max": "AQI (max)",
                                "dominant_pollutant": "Main pollutant", **POLLUTANT_LABELS})
    st.dataframe(show, hide_index=True, width="stretch", height=320,
                 column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD")})
    st.download_button("Download CSV", show.to_csv(index=False).encode(), f"aqi_{city.lower()}.csv", "text/csv")
