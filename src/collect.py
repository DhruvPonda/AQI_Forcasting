"""Fetch AQI data from Open-Meteo Air Quality API for all configured cities."""

import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

try:
    from tenacity import retry, stop_after_attempt, wait_exponential
except ImportError:
    def retry(*args, **kwargs):
        def decorator(f):
            def wrapper(*a, **kw):
                for attempt in range(3):
                    try:
                        return f(*a, **kw)
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 ** attempt)
            return wrapper
        return decorator
    stop_after_attempt = None
    wait_exponential = None

from src.config import APIS_CONFIG, CITIES, TIMEZONE
from src.storage import storage
from src.utils import get_current_ist_time, get_ist_today_str, logger


@retry(
    stop=stop_after_attempt(3) if stop_after_attempt else None,
    wait=wait_exponential(multiplier=1, min=2, max=10) if wait_exponential else None,
)
def _fetch_json(url: str, params: Dict[str, Any], timeout: int = 15) -> Dict[str, Any]:
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_aqi_for_city(
    city: Dict[str, Any],
    past_days: int = 7,
    forecast_days: int = 1,
) -> Dict[str, Any]:
    """Fetch hourly AQI data from Open-Meteo for a single city."""
    url = APIS_CONFIG.get(
        "air_quality_url",
        "https://air-quality-api.open-meteo.com/v1/air-quality",
    )
    hourly_vars = APIS_CONFIG.get("hourly_aq_vars", [
        "pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide",
        "sulphur_dioxide", "ozone", "us_aqi",
    ])
    params = {
        "latitude": city["lat"],
        "longitude": city["lon"],
        "hourly": ",".join(hourly_vars),
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": TIMEZONE,
    }
    data = _fetch_json(url, params)
    data["_metadata"] = {
        "city": city["name"],
        "latitude": city["lat"],
        "longitude": city["lon"],
        "fetch_time_ist": get_current_ist_time().isoformat(),
        "type": "air_quality",
    }
    return data


def parse_hourly_to_daily(raw: Dict[str, Any], city_name: str) -> pd.DataFrame:
    """Convert hourly Open-Meteo JSON response to a daily summary DataFrame."""
    hourly = raw.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        return pd.DataFrame()

    df = pd.DataFrame({"time": pd.to_datetime(times)})
    for col in hourly:
        if col == "time":
            continue
        df[col] = pd.to_numeric(pd.Series(hourly[col]), errors="coerce")

    df["date"] = df["time"].dt.date
    daily = df.drop(columns=["time"]).groupby("date").mean(numeric_only=True).reset_index()
    daily.insert(0, "city", city_name)

    # Rename us_aqi -> us_aqi_mean for clarity
    if "us_aqi" in daily.columns:
        daily = daily.rename(columns={"us_aqi": "us_aqi_mean"})

    return daily


def run_collection(past_days: int = 7) -> Dict[str, Any]:
    """Fetch AQI for all cities, aggregate daily, and store to Supabase/local."""
    today_str = get_ist_today_str()
    logger.info("Starting AQI collection for %d cities on %s", len(CITIES), today_str)

    results: Dict[str, Any] = {
        "date": today_str,
        "timestamp": get_current_ist_time().isoformat(),
        "cities_success": [],
        "cities_failed": [],
    }
    all_daily: List[pd.DataFrame] = []

    for city in CITIES:
        city_name = city["name"]
        city_slug = city_name.lower().replace(" ", "_")
        try:
            raw = fetch_aqi_for_city(city, past_days=past_days)
            # Save raw JSON
            raw_key = f"raw/air_quality/city={city_slug}/date={today_str}/data.json"
            storage.save_json(raw_key, raw)
            # Parse to daily
            daily = parse_hourly_to_daily(raw, city_name)
            if not daily.empty:
                all_daily.append(daily)
            results["cities_success"].append(city_name)
            logger.info("Collected AQI for %s", city_name)
        except Exception as e:
            logger.error("Failed for %s: %s", city_name, e)
            results["cities_failed"].append({"city": city_name, "error": str(e)})

    # Merge with existing dataset
    if all_daily:
        new_df = pd.concat(all_daily, ignore_index=True)
        existing = storage.load_parquet("processed/daily_dataset.parquet")
        if existing is not None and not existing.empty:
            combined = pd.concat([existing, new_df], ignore_index=True)
            combined["date"] = pd.to_datetime(combined["date"], errors="coerce")
            combined = combined.drop_duplicates(subset=["city", "date"], keep="last")
            combined = combined.sort_values(["city", "date"]).reset_index(drop=True)
        else:
            combined = new_df
        storage.save_parquet("processed/daily_dataset.parquet", combined)
        logger.info("Saved daily_dataset.parquet with %d rows", len(combined))

    # Save run summary
    storage.save_json(f"metrics/collection/{today_str}.json", results)
    logger.info(
        "Collection done. Success: %d, Failed: %d",
        len(results["cities_success"]),
        len(results["cities_failed"]),
    )
    return results


if __name__ == "__main__":
    run_collection()
