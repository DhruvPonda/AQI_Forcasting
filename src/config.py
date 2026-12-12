"""Configuration loader for AQI Dashboard."""

import os
from pathlib import Path
from typing import Any, Dict, List
import yaml
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load configuration from YAML and apply environment / Streamlit secret overrides."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Try reading Streamlit secrets (available on Streamlit Community Cloud)
    secrets: Dict[str, Any] = {}
    try:
        import streamlit as st
        raw_secrets = getattr(st, "secrets", {})
        for key in ("STORAGE_MODE", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_BUCKET"):
            if key in raw_secrets:
                secrets[key] = raw_secrets[key]
    except Exception:
        pass

    def _env(name: str, default: str = "") -> str:
        return os.environ.get(name, secrets.get(name, default))

    storage = config.setdefault("storage", {})
    storage["mode"] = str(_env("STORAGE_MODE", storage.get("mode", "local"))).lower()
    storage["local_dir"] = str(storage.get("local_dir", "data"))
    storage["supabase_url"] = str(_env("SUPABASE_URL", ""))
    storage["supabase_service_role_key"] = str(_env("SUPABASE_SERVICE_ROLE_KEY", ""))
    storage["supabase_bucket"] = str(_env("SUPABASE_BUCKET", storage.get("supabase_bucket", "aqi-data")))

    return config


CONFIG = load_config()

CITIES: List[Dict[str, Any]] = CONFIG.get("cities", [])
TIMEZONE: str = CONFIG.get("timezone", "Asia/Kolkata")
STORAGE_CONFIG: Dict[str, Any] = CONFIG.get("storage", {"mode": "local", "local_dir": "data"})
APIS_CONFIG: Dict[str, Any] = CONFIG.get("apis", {})
HISTORY_START: str = str(CONFIG.get("history_start", "2023-01-01"))
REFRESH_MINUTES: int = int(CONFIG.get("refresh_minutes", 60))
MODEL_CONFIG: Dict[str, Any] = {
    "horizons": 7,
    "test_days": 120,
    "retrain_days": 7,
    "interval": 0.8,
    **(CONFIG.get("model") or {}),
}
