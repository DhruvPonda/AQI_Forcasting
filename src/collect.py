"""Fetch air-quality and weather data from Open-Meteo and store it as tidy daily tables.

Stored datasets (keys in the storage bucket / local data dir):

* ``processed/aq_daily.parquet``        – one row per city and *completed* day (history)
* ``processed/aq_hourly_recent.parquet`` – last ~3 days observed + next ~4 days CAMS forecast, hourly
* ``processed/cams_forecast_daily.parquet`` – Open-Meteo's own CAMS forecast aggregated per day
* ``processed/weather_daily.parquet``   – daily weather, history + 7-day weather forecast
* ``meta/status.json``                  – when data was last refreshed
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import APIS_CONFIG, CITIES, HISTORY_START, TIMEZONE
from src.storage import storage
from src.utils import POLLUTANT_LABELS, get_current_ist_time, logger

AQ_URL = APIS_CONFIG.get("air_quality_url", "https://air-quality-api.open-meteo.com/v1/air-quality")
WEATHER_ARCHIVE_URL = APIS_CONFIG.get("weather_archive_url", "https://archive-api.open-meteo.com/v1/archive")
WEATHER_FORECAST_URL = APIS_CONFIG.get("weather_forecast_url", "https://api.open-meteo.com/v1/forecast")
HOURLY_AQ_VARS: List[str] = APIS_CONFIG.get("hourly_aq_vars") or (
    ["us_aqi"] + list(POLLUTANT_LABELS) + [f"us_aqi_{p}" for p in POLLUTANT_LABELS]
)
DAILY_WEATHER_VARS: List[str] = APIS_CONFIG.get("daily_weather_vars") or [
    "temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean",
    "wind_speed_10m_max", "wind_direction_10m_dominant", "precipitation_sum",
]

AQ_DAILY_KEY = "processed/aq_daily.parquet"
AQ_HOURLY_KEY = "processed/aq_hourly_recent.parquet"
CAMS_DAILY_KEY = "processed/cams_forecast_daily.parquet"
WEATHER_KEY = "processed/weather_daily.parquet"
STATUS_KEY = "meta/status.json"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def _fetch_json(url: str, params: Dict[str, Any], timeout: int = 60) -> Dict[str, Any]:
    resp = requests.get(url, params=params, timeout=timeout)
    if resp.status_code >= 400:
        reason = ""
        try:
            reason = resp.json().get("reason", "")
        except ValueError:
            pass
        raise RuntimeError(f"HTTP {resp.status_code} from {url}: {reason or resp.text[:200]}")
    return resp.json()


# ── Air quality ──────────────────────────────────────────────────────
def fetch_aq_hourly(city: Dict[str, Any], **window: Any) -> pd.DataFrame:
    """Hourly air quality for one city. ``window`` is start_date/end_date or past_days/forecast_days."""
    params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "hourly": ",".join(HOURLY_AQ_VARS),
        "timezone": TIMEZONE,
        **window,
    }
    hourly = _fetch_json(AQ_URL, params).get("hourly", {})
    if not hourly.get("time"):
        return pd.DataFrame()
    df = pd.DataFrame({"time": pd.to_datetime(hourly["time"])})
    for col in HOURLY_AQ_VARS:
        df[col] = pd.to_numeric(pd.Series(hourly.get(col, [None] * len(df))), errors="coerce")
    df.insert(0, "city", city["name"])
    return df


def _dominant(row: pd.Series, sub_cols: List[str]) -> Optional[str]:
    vals = row[sub_cols].astype(float)
    if vals.isna().all():
        return None
    return str(vals.idxmax()).replace("us_aqi_", "")


def aq_hourly_to_daily(hourly: pd.DataFrame, min_hours: int = 18) -> pd.DataFrame:
    """Aggregate hourly air quality to daily means/maxes. Days with too few hours are dropped."""
    if hourly.empty:
        return pd.DataFrame()
    df = hourly.dropna(subset=["us_aqi"]).copy()
    df["date"] = df["time"].dt.normalize()
    pollutants = [p for p in POLLUTANT_LABELS if p in df.columns]
    sub_cols = [f"us_aqi_{p}" for p in pollutants if f"us_aqi_{p}" in df.columns]

    agg = {"us_aqi": ["mean", "max", "min", "count"]}
    agg.update({p: "mean" for p in pollutants})
    agg.update({c: "mean" for c in sub_cols})
    daily = df.groupby(["city", "date"]).agg(agg)
    daily.columns = [
        f"us_aqi_{stat}" if col == "us_aqi" else col for col, stat in daily.columns
    ]
    daily = daily.reset_index()
    daily = daily[daily["us_aqi_count"] >= min_hours].drop(columns="us_aqi_count")
    if sub_cols:
        daily["dominant_pollutant"] = daily.apply(_dominant, axis=1, sub_cols=sub_cols)
    return daily.reset_index(drop=True)


# ── Weather ──────────────────────────────────────────────────────────
def _daily_weather_frame(payload: Dict[str, Any], city_name: str) -> pd.DataFrame:
    daily = payload.get("daily", {})
    if not daily.get("time"):
        return pd.DataFrame()
    df = pd.DataFrame({"date": pd.to_datetime(daily["time"])})
    for col in DAILY_WEATHER_VARS:
        df[col] = pd.to_numeric(pd.Series(daily.get(col, [None] * len(df))), errors="coerce")
    df.insert(0, "city", city_name)
    return df.dropna(subset=[DAILY_WEATHER_VARS[0]])


def fetch_weather_archive(city: Dict[str, Any], start: str, end: str) -> pd.DataFrame:
    params = {
        "latitude": city["lat"], "longitude": city["lon"],
        "daily": ",".join(DAILY_WEATHER_VARS), "timezone": TIMEZONE,
        "start_date": start, "end_date": end,
    }
    return _daily_weather_frame(_fetch_json(WEATHER_ARCHIVE_URL, params, timeout=120), city["name"])


def fetch_weather_forecast(city: Dict[str, Any], past_days: int = 14, forecast_days: int = 9) -> pd.DataFrame:
    params = {
        "latitude": city["lat"], "longitude": city["lon"],
        "daily": ",".join(DAILY_WEATHER_VARS), "timezone": TIMEZONE,
        "past_days": past_days, "forecast_days": forecast_days,
    }
    return _daily_weather_frame(_fetch_json(WEATHER_FORECAST_URL, params), city["name"])


# ── Merge helpers ────────────────────────────────────────────────────
def _merge(existing: Optional[pd.DataFrame], new: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Combine old and new rows; new rows win on duplicate keys."""
    frames = [f for f in (existing, new) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.drop_duplicates(subset=keys, keep="last")
    return combined.sort_values(keys).reset_index(drop=True)


def load_status() -> Dict[str, Any]:
    return storage.load_json(STATUS_KEY) or {}


# ── Main entry point ─────────────────────────────────────────────────
def update_data(full_backfill: bool = False) -> Dict[str, Any]:
    """Refresh all datasets.

    A full backfill pulls everything since ``history_start``; otherwise only the last couple of
    weeks are re-fetched and merged into what is already stored. A full backfill also happens
    automatically when no history exists yet.
    """
    now = get_current_ist_time()
    today = pd.Timestamp(now.date())
    yesterday = today - timedelta(days=1)

    existing_aq = storage.load_parquet(AQ_DAILY_KEY)
    existing_wx = storage.load_parquet(WEATHER_KEY)
    backfill = full_backfill or existing_aq is None or existing_aq.empty
    logger.info("Updating data (%s) for %d cities", "full backfill" if backfill else "incremental", len(CITIES))

    aq_daily_parts, hourly_parts, cams_parts, wx_parts = [], [], [], []
    ok, failed = [], []
    now_naive = pd.Timestamp(now.replace(tzinfo=None))

    def collect_city(city: Dict[str, Any]):
        # Recent observed + CAMS forecast hours (always)
        recent = fetch_aq_hourly(city, past_days=14, forecast_days=5)
        if backfill:
            history = fetch_aq_hourly(
                city, start_date=HISTORY_START, end_date=yesterday.strftime("%Y-%m-%d")
            )
            observed = pd.concat([history, recent[recent["time"] <= now_naive]], ignore_index=True)
            observed = observed.drop_duplicates(subset=["city", "time"], keep="last")
        else:
            observed = recent[recent["time"] <= now_naive]
        daily = aq_hourly_to_daily(observed)

        window = recent[recent["time"] >= now_naive - timedelta(hours=72)].copy()
        window["is_forecast"] = window["time"] > now_naive
        cams = aq_hourly_to_daily(recent[recent["time"] >= today], min_hours=12)

        # Weather: archive (reanalysis) for history, forecast API for recent days + next week
        wx_frames = []
        if backfill:
            wx_frames.append(fetch_weather_archive(
                city, HISTORY_START, (today - timedelta(days=2)).strftime("%Y-%m-%d")
            ))
        wx_frames.append(fetch_weather_forecast(city, past_days=14, forecast_days=9))
        wx = _merge(None, pd.concat(wx_frames, ignore_index=True), ["city", "date"])
        return (daily[daily["date"] <= yesterday], window,
                cams[["city", "date", "us_aqi_mean", "us_aqi_max"]], wx)

    # Cities are fetched in parallel — the API calls dominate the run time.
    with ThreadPoolExecutor(max_workers=min(6, len(CITIES)) or 1) as pool:
        futures = {pool.submit(collect_city, city): city["name"] for city in CITIES}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                daily, window, cams, wx = fut.result()
            except Exception as exc:  # keep going for the other cities
                logger.error("Failed for %s: %s", name, exc)
                failed.append({"city": name, "error": str(exc)})
                continue
            aq_daily_parts.append(daily)
            hourly_parts.append(window)
            cams_parts.append(cams)
            wx_parts.append(wx)
            ok.append(name)
            logger.info("Fetched %s: %d daily AQ rows", name, len(daily))

    # On a full backfill, old rows are replaced — except for cities whose download failed.
    failed_names = [f["city"] for f in failed]

    def _base(existing: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if existing is None or not full_backfill:
            return existing
        return existing[existing["city"].isin(failed_names)]

    if aq_daily_parts:
        new_aq = pd.concat(aq_daily_parts, ignore_index=True)
        storage.save_parquet(AQ_DAILY_KEY, _merge(_base(existing_aq), new_aq, ["city", "date"]))
    if hourly_parts:
        storage.save_parquet(AQ_HOURLY_KEY, pd.concat(hourly_parts, ignore_index=True))
    if cams_parts:
        storage.save_parquet(CAMS_DAILY_KEY, pd.concat(cams_parts, ignore_index=True))
    if wx_parts:
        new_wx = pd.concat(wx_parts, ignore_index=True)
        storage.save_parquet(WEATHER_KEY, _merge(_base(existing_wx), new_wx, ["city", "date"]))

    status = {
        "last_update_ist": now.isoformat(),
        "mode": "backfill" if backfill else "incremental",
        "cities_success": ok,
        "cities_failed": failed,
    }
    if ok:  # don't mark data as fresh if every request failed
        storage.save_json(STATUS_KEY, status)
    logger.info("Data update done. Success: %d, Failed: %d", len(ok), len(failed))
    return status


# Backwards-compatible name used by older code
def run_collection(past_days: int = 7) -> Dict[str, Any]:  # noqa: ARG001
    return update_data()


if __name__ == "__main__":
    update_data()
