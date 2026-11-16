# AQI Dashboard

Air Quality Index monitoring dashboard for Indian cities.

Fetches hourly AQI data from the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), aggregates it daily, stores it in **Supabase Storage** (or local disk for development), and displays it through a **Streamlit** dashboard.

## Cities Monitored

| City       | State         |
|------------|---------------|
| Delhi      | Delhi         |
| Mumbai     | Maharashtra   |
| Ahmedabad  | Gujarat       |
| Bhavnagar  | Gujarat       |
| Kolkata    | West Bengal   |
| Bengaluru  | Karnataka     |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your Supabase credentials:

```bash
cp .env.example .env
```

## Run locally

```bash
streamlit run app/Home.py
```

Click **Fetch latest AQI data** in the sidebar to populate data.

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

## Upload local data to Supabase

```bash
python scripts/upload_data_to_supabase.py
```

## Project Structure

```
├── app/
│   └── Home.py              # Streamlit dashboard
├── src/
│   ├── config.py            # Configuration loader
│   ├── collect.py           # AQI data fetcher
│   ├── storage.py           # Local / Supabase storage
│   └── utils.py             # Logging & helpers
├── scripts/
│   └── upload_data_to_supabase.py
├── config.yaml              # Cities, API endpoints, storage mode
├── requirements.txt
├── .env.example
└── .gitignore
```
