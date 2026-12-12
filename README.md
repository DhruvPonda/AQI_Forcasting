# AQI Forecasting — India

Live air quality and a **7-day machine-learning AQI forecast** for Indian cities, served as a
multi-page **Streamlit** dashboard.

* **Data:** hourly air quality from the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
  (CAMS) since 2023, plus daily weather from the Open-Meteo archive (ERA5) and forecast APIs.
* **Model:** a gradient-boosted regressor (scikit-learn `HistGradientBoostingRegressor`) that predicts
  the daily mean US AQI 1–7 days ahead from recent AQI, pollutant levels, season, city and the
  **weather forecast** for the target day.
* **Evaluation:** a chronological backtest on the most recent 120 days, compared against two
  baselines ("same as today" and "last 7-day average"). The model typically cuts error by ~30%
  versus "same as today". Forecast ranges come from the backtest error distribution.
* **Storage:** Supabase Storage, or the local `data/` folder for development.

## Dashboard pages

| Page | What it shows |
|------|---------------|
| **Overview** | Current AQI for every city, a 7-day forecast grid, a map and the last 30 days by category |
| **City forecast** | AQI gauge + health advice, 7-day forecast with range and weather, history vs. forecast (with the CAMS forecast for comparison), hourly outlook, pollutant sub-indices, seasonal pattern and calendar heatmap, CSV download |
| **Compare cities** | Trend lines, period summary (average, worst day, % good / unhealthy days) and a month × city heatmap |
| **Model accuracy** | Backtest error by horizon vs. baselines, feature importance, forecast-vs-actual explorer |

## Cities

Configured in `config.yaml` — Delhi, Mumbai, Ahmedabad, Bhavnagar, Kolkata, Bengaluru.
Add a city by adding a line with its name and coordinates, then run a backfill.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env`. Use `STORAGE_MODE=local` for development, or fill in your Supabase
credentials.

## Run

```bash
streamlit run app/Home.py
```

On first start the app downloads ~4 years of history (about a minute) and trains the model
(~10 seconds). After that it refreshes data when it is more than an hour old and retrains weekly.
The sidebar has manual **Fetch latest data** and **Retrain model** buttons.

## Pipeline from the command line

```bash
python -m src.pipeline              # refresh data, retrain if stale, write the forecast
python -m src.pipeline --backfill   # re-download the full history
python -m src.pipeline --retrain    # force a retrain
```

Schedule the first command (cron, GitHub Actions, Task Scheduler) to keep forecasts fresh without
opening the dashboard.

## Project layout

```
app/Home.py            entry point: navigation, sidebar, auto-refresh
app/views/             overview, city, compare, model pages
src/collect.py         Open-Meteo download + daily aggregation
src/features.py        feature engineering (lags, rolling stats, weather, calendar)
src/model.py           training, backtest, forecasting
src/pipeline.py        refresh → train → forecast orchestration + CLI
src/ui.py              shared dashboard helpers (loaders, styling, charts)
src/storage.py         local / Supabase storage abstraction
config.yaml            cities, history start, model settings, API variables
```

## Deploy to Streamlit Community Cloud

1. Push to GitHub (`.env` and `data/` are gitignored).
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) pointing to `app/Home.py`.
3. Add these secrets in the Streamlit app settings:

```toml
STORAGE_MODE = "supabase"
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_SERVICE_ROLE_KEY = "your-service-role-key"
SUPABASE_BUCKET = "aqi-data"
```

## Notes on accuracy

AQI values are the US EPA index computed by Open-Meteo from CAMS model data, not ground-station
readings, so they can differ from CPCB station values. The forecast is trained on reanalysis weather
and run on forecast weather, so real-world error can be slightly higher than the backtest shows.
