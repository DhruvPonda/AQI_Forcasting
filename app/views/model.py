"""How good is the forecast? Backtest results and model details."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ui

st.title("🎯 Model accuracy")

metrics = ui.load_metrics()
backtest = ui.load_backtest()
if not metrics or backtest is None:
    st.warning("The model has not been trained yet — use **Retrain model** in the sidebar.")
    st.stop()

o = metrics["overall"]
ph = pd.DataFrame(metrics["per_horizon"])
st.caption(
    f"Backtest on the last {metrics['backtest_days']} days ({metrics['backtest_start']} → {metrics['data_end']}). "
    f"The model was trained only on data before that window, then retrained on everything for live forecasts."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Average error (MAE)", f"{o['mae']:.1f} AQI", border=True,
          help="Mean absolute difference between forecast and actual daily AQI, across all 7 horizons.")
k2.metric("Better than 'same as today'", f"{o['skill_vs_persistence']:.0%}", border=True,
          help=f"Persistence baseline (tomorrow = today) has MAE {o['mae_persistence']:.1f}.")
h1 = ph[ph["horizon"] == 1].iloc[0]
k3.metric("Tomorrow's error", f"{h1['mae']:.1f} AQI", border=True)
k4.metric("Right category, next day", f"{h1['category_accuracy']:.0%}", border=True,
          help="How often the forecast lands in the correct EPA category.")

# ── Error by horizon ─────────────────────────────────────────────────
left, right = st.columns(2)
with left:
    st.subheader("Error by days ahead")
    fig = go.Figure()
    series = [("mae", "Our model", ui.FORECAST_COLOR),
              ("mae_mean_7d", "Last 7-day average", "#00a888"),
              ("mae_persistence", "Same as today", ui.CAMS_COLOR)]
    for col, name, color in series:
        fig.add_trace(go.Scatter(x=ph["horizon"], y=ph[col], name=name, mode="lines+markers",
                                 line=dict(color=color, width=2), marker=dict(size=8),
                                 hovertemplate=f"{name}: %{{y:.1f}}<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Days ahead", dtick=1)
    fig.update_yaxes(title="MAE (AQI points, lower is better)", rangemode="tozero")
    ui.style_fig(fig, height=360)
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("What drives the forecast")
    fi = pd.DataFrame(metrics["feature_importance"]).head(12).iloc[::-1]
    nice = (fi["feature"].str.replace("target_", "forecast-day ", regex=False)
            .str.replace("anchor_", "today's ", regex=False)
            .str.replace("_lag_0", " today", regex=False)
            .str.replace("aqi_lag_", "AQI days ago: ", regex=False)
            .str.replace("_", " ", regex=False))
    ff = go.Figure(go.Bar(x=fi["importance"], y=nice, orientation="h",
                          marker=dict(color=ui.FORECAST_COLOR, cornerradius=4),
                          hovertemplate="%{y}: +%{x:.2f} MAE if shuffled<extra></extra>"))
    ui.style_fig(ff, height=360, legend=False)
    ff.update_xaxes(title="Error increase when feature is shuffled")
    ff.update_yaxes(showgrid=False)
    st.plotly_chart(ff, width="stretch", config={"displayModeBar": False})

# ── Backtest explorer ────────────────────────────────────────────────
st.subheader("Forecast vs actual")
b1, b2 = st.columns([3, 2])
with b1:
    city = ui.city_selector()
with b2:
    horizon = st.select_slider("Days ahead", options=list(range(1, int(ph["horizon"].max()) + 1)), value=1,
                               key="bt_h")
bt = backtest[(backtest["city"] == city) & (backtest["horizon"] == horizon)].sort_values("target_date")
fb = go.Figure()
fb.add_trace(go.Scatter(x=bt["target_date"], y=bt["target"], name="Actual", mode="lines",
                        line=dict(color="#efefef", width=2), hovertemplate="Actual: %{y:.0f}<extra></extra>"))
fb.add_trace(go.Scatter(x=bt["target_date"], y=bt["predicted"], name=f"Forecast made {horizon} day(s) earlier",
                        mode="lines", line=dict(color=ui.FORECAST_COLOR, width=2),
                        hovertemplate="Forecast: %{y:.0f}<extra></extra>"))
ymax = max(bt["target"].max(), bt["predicted"].max()) * 1.1
ui.add_category_bands(fb, ymax)
fb.update_yaxes(range=[0, ymax], title="Daily mean US AQI")
fb.update_layout(hovermode="x unified")
ui.style_fig(fb, height=380)
st.plotly_chart(fb, width="stretch")
mae_c = (bt["predicted"] - bt["target"]).abs().mean()
mae_p = (bt["persistence"] - bt["target"]).abs().mean()
st.caption(f"{city}, {horizon} day(s) ahead: MAE {mae_c:.1f} vs {mae_p:.1f} for 'same as today'.")

# ── Tables ───────────────────────────────────────────────────────────
with st.expander("Detailed metrics"):
    st.dataframe(
        ph.rename(columns={
            "horizon": "Days ahead", "mae": "MAE", "rmse": "RMSE", "mae_persistence": "MAE persistence",
            "mae_mean_7d": "MAE 7-day avg", "skill_vs_persistence": "Skill vs persistence",
            "category_accuracy": "Category accuracy", "category_accuracy_persistence": "Category acc. persistence",
            "samples": "Samples"}),
        hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="percent")
                       for c in ["Skill vs persistence", "Category accuracy", "Category acc. persistence"]},
    )
    st.dataframe(pd.DataFrame(metrics["per_city"]).rename(
        columns={"city": "City", "mae": "MAE", "mae_persistence": "MAE persistence"}),
        hide_index=True, width="stretch")

with st.expander("How the model works"):
    st.markdown(f"""
- **Target:** daily mean US AQI for each of the next {int(ph['horizon'].max())} days.
- **Model:** {metrics['model']}, one model for all cities and horizons.
- **Inputs:** recent AQI (today, lags, rolling averages and trend), today's pollutant levels,
  the city, the season, and the **weather forecast** for the target day (wind, humidity, temperature,
  rain, pressure, cloud cover, wind direction). Low wind and high humidity trap pollution, rain washes it out.
- **Training data:** {metrics['train_rows']:,} rows from {metrics['data_start']} to {metrics['data_end']}
  (Open-Meteo CAMS air quality + ERA5 weather).
- **Forecast range:** the shaded band is the {int(metrics['interval']*100)}% range of backtest errors at each horizon.
- **Retraining:** automatic once the model is older than a week, or via the sidebar.
""")
