"""Utility helpers: logging, timestamps, and AQI categorization."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Tuple

import pytz

from src.config import BASE_DIR, TIMEZONE

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

logger = logging.getLogger("aqi_pipeline")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(LOG_DIR / "pipeline.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)


def get_current_ist_time() -> datetime:
    """Current datetime in the configured timezone."""
    return datetime.now(pytz.timezone(TIMEZONE))


def get_ist_today_str() -> str:
    """Today's date as YYYY-MM-DD in configured timezone."""
    return get_current_ist_time().strftime("%Y-%m-%d")


def get_aqi_category_and_color(aqi: float) -> Tuple[str, str]:
    """EPA US AQI category label and color for a given AQI value."""
    if aqi is None or aqi < 0:
        return "Unknown", "#808080"
    if aqi <= 50:
        return "Good", "#00E400"
    if aqi <= 100:
        return "Moderate", "#FFFF00"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups", "#FF7E00"
    if aqi <= 200:
        return "Unhealthy", "#FF0000"
    if aqi <= 300:
        return "Very Unhealthy", "#8F3F97"
    return "Hazardous", "#7E0023"
