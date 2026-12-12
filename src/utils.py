"""Utility helpers: logging, timestamps, and AQI categorization."""

import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple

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


# ── US EPA AQI bands ─────────────────────────────────────────────────
# (upper bound, label, short label, colour, health advice)
AQI_BANDS: List[Tuple[float, str, str, str, str]] = [
    (50, "Good", "Good", "#00E400",
     "Air quality is satisfactory. Enjoy outdoor activities."),
    (100, "Moderate", "Moderate", "#FFFF00",
     "Acceptable. Unusually sensitive people should consider limiting prolonged outdoor exertion."),
    (150, "Unhealthy for Sensitive Groups", "USG", "#FF7E00",
     "Children, older adults and people with heart or lung disease should reduce prolonged outdoor exertion."),
    (200, "Unhealthy", "Unhealthy", "#FF0000",
     "Everyone may begin to feel effects. Sensitive groups should avoid outdoor exertion; wear an N95 mask outdoors."),
    (300, "Very Unhealthy", "Very Unhealthy", "#8F3F97",
     "Health alert: everyone should avoid prolonged outdoor exertion. Keep windows closed and use an air purifier."),
    (float("inf"), "Hazardous", "Hazardous", "#7E0023",
     "Emergency conditions. Everyone should stay indoors and avoid all outdoor activity."),
]

POLLUTANT_LABELS: Dict[str, str] = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "nitrogen_dioxide": "NO₂",
    "sulphur_dioxide": "SO₂",
    "ozone": "O₃",
    "carbon_monoxide": "CO",
}


def _band(aqi: Optional[float]):
    if aqi is None or aqi != aqi or aqi < 0:  # None or NaN
        return None
    for band in AQI_BANDS:
        if aqi <= band[0]:
            return band
    return AQI_BANDS[-1]


def get_aqi_category_and_color(aqi: Optional[float]) -> Tuple[str, str]:
    """EPA US AQI category label and color for a given AQI value."""
    band = _band(aqi)
    if band is None:
        return "Unknown", "#808080"
    return band[1], band[3]


def get_aqi_short_label(aqi: Optional[float]) -> str:
    band = _band(aqi)
    return band[2] if band else "Unknown"


def get_health_advice(aqi: Optional[float]) -> str:
    band = _band(aqi)
    return band[4] if band else "No data available."


def text_color_for(bg_hex: str) -> str:
    """Black or white text, whichever reads better on the given background."""
    h = bg_hex.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#000000" if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else "#FFFFFF"
