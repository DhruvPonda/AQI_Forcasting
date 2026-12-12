"""Feature engineering for multi-horizon daily AQI forecasting.

Every training row is an (anchor day *d*, horizon *h*) pair: features describe what was known at
the end of day *d* (recent AQI, pollutants, weather) plus the weather expected on the target day
*d + h*. The target is the mean US AQI on day *d + h*.

At prediction time the target-day weather comes from the weather forecast; during training we use
the observed (reanalysis) weather for that day, which is the usual "perfect-prognosis" setup.
"""

from typing import List

import numpy as np
import pandas as pd

from src.utils import POLLUTANT_LABELS

TARGET = "us_aqi_mean"
AQI_LAGS = [0, 1, 2, 3, 6, 13]
ROLL_WINDOWS = [3, 7, 14, 30]
WEATHER_COLS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "precipitation_sum",
    "surface_pressure_mean",
    "cloud_cover_mean",
]


def _prepare_daily(aq: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """One row per city per calendar day, with AQ history and weather side by side."""
    aq = aq.copy()
    aq["date"] = pd.to_datetime(aq["date"])
    weather = weather.copy()
    weather["date"] = pd.to_datetime(weather["date"])

    # Build a complete calendar per city so that shift() means "n days ago" even with gaps
    frames = []
    for city, wx in weather.groupby("city"):
        city_aq = aq[aq["city"] == city]
        start = min(city_aq["date"].min(), wx["date"].min()) if not city_aq.empty else wx["date"].min()
        end = max(city_aq["date"].max(), wx["date"].max()) if not city_aq.empty else wx["date"].max()
        cal = pd.DataFrame({"city": city, "date": pd.date_range(start, end, freq="D")})
        frames.append(cal)
    df = pd.concat(frames, ignore_index=True)
    df = df.merge(aq, on=["city", "date"], how="left").merge(weather, on=["city", "date"], how="left")
    return df.sort_values(["city", "date"]).reset_index(drop=True)


def _anchor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features known at the end of each anchor day."""
    g = df.groupby("city", group_keys=False)
    out = df[["city", "date"]].copy()
    aqi = df[TARGET]

    for lag in AQI_LAGS:
        out[f"aqi_lag_{lag}"] = g[TARGET].shift(lag)
    for w in ROLL_WINDOWS:
        roll = g[TARGET].rolling(w, min_periods=max(2, w // 2))
        out[f"aqi_roll_mean_{w}"] = roll.mean().reset_index(level=0, drop=True)
    out["aqi_roll_std_7"] = g[TARGET].rolling(7, min_periods=4).std().reset_index(level=0, drop=True)
    out["aqi_roll_max_7"] = g[TARGET].rolling(7, min_periods=4).max().reset_index(level=0, drop=True)
    out["aqi_trend_3"] = aqi - g[TARGET].shift(3)
    if "us_aqi_max" in df:
        out["aqi_max_lag_0"] = df["us_aqi_max"]

    for p in POLLUTANT_LABELS:
        if p in df:
            out[f"{p}_lag_0"] = df[p]
    for c in ("temperature_2m_mean", "wind_speed_10m_mean", "relative_humidity_2m_mean", "precipitation_sum"):
        if c in df:
            out[f"anchor_{c}"] = df[c]
    return out


def _target_weather(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["city", "date"] + [c for c in WEATHER_COLS if c in df]
    wx = df[cols].copy()
    if "wind_direction_10m_dominant" in df:
        rad = np.deg2rad(df["wind_direction_10m_dominant"])
        wx["wind_dir_sin"] = np.sin(rad)
        wx["wind_dir_cos"] = np.cos(rad)
    rename = {c: f"target_{c}" for c in wx.columns if c not in ("city", "date")}
    return wx.rename(columns=rename)


def _calendar(dates: pd.Series) -> pd.DataFrame:
    doy = dates.dt.dayofyear
    return pd.DataFrame({
        "target_doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "target_doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "target_month": dates.dt.month,
        "target_dow": dates.dt.dayofweek,
    }, index=dates.index)


def build_dataset(aq: pd.DataFrame, weather: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    """Long (anchor, horizon) table with features, ``target_date`` and ``target`` columns.

    Rows whose target lies in the future have ``target`` = NaN — those are the rows to predict.
    """
    daily = _prepare_daily(aq, weather)
    anchors = _anchor_features(daily)
    anchors = anchors.dropna(subset=["aqi_lag_0"])  # need today's AQI to forecast from
    tw = _target_weather(daily)
    actual = daily[["city", "date", TARGET]].rename(columns={"date": "target_date", TARGET: "target"})

    parts = []
    for h in horizons:
        part = anchors.copy()
        part["horizon"] = h
        part["target_date"] = part["date"] + pd.Timedelta(days=h)
        part = part.merge(
            tw.rename(columns={"date": "target_date"}), on=["city", "target_date"], how="left"
        )
        part = part.merge(actual, on=["city", "target_date"], how="left")
        parts.append(part)
    data = pd.concat(parts, ignore_index=True)
    data = pd.concat([data, _calendar(data["target_date"])], axis=1)
    data = data.rename(columns={"date": "anchor_date"})
    data["city"] = data["city"].astype("category")
    return data


def feature_columns(data: pd.DataFrame) -> List[str]:
    exclude = {"anchor_date", "target_date", "target"}
    return [c for c in data.columns if c not in exclude]
