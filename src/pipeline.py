"""End-to-end pipeline: refresh data → (re)train when stale → forecast.

CLI::

    python -m src.pipeline              # incremental update + forecast (retrain if model is stale)
    python -m src.pipeline --backfill   # re-download full history first
    python -m src.pipeline --retrain    # force a retrain
"""

import argparse
from datetime import datetime, timedelta
from typing import Any, Dict

from src.collect import load_status, update_data
from src.config import MODEL_CONFIG, REFRESH_MINUTES
from src.model import load_model, predict_latest, train_and_evaluate
from src.utils import get_current_ist_time, logger


def _age(iso_ts: str) -> timedelta:
    try:
        return get_current_ist_time() - datetime.fromisoformat(iso_ts)
    except (TypeError, ValueError):
        return timedelta.max


def data_is_stale(max_age_minutes: int = REFRESH_MINUTES) -> bool:
    status = load_status()
    return _age(status.get("last_update_ist", "")) > timedelta(minutes=max_age_minutes)


def run_pipeline(backfill: bool = False, retrain: bool = False, refresh: bool = True) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    if refresh or backfill:
        result["update"] = update_data(full_backfill=backfill)

    artifact = None if (retrain or backfill) else load_model()
    stale = artifact is not None and _age(artifact.get("trained_at", "")) > timedelta(
        days=int(MODEL_CONFIG["retrain_days"])
    )
    if artifact is None or stale:
        logger.info("Training model (%s)", "stale" if stale else "missing or forced")
        result["metrics"] = train_and_evaluate()
        artifact = load_model()

    forecast = predict_latest(artifact)
    result["forecast_rows"] = len(forecast)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="AQI forecasting pipeline")
    parser.add_argument("--backfill", action="store_true", help="re-download the full history")
    parser.add_argument("--retrain", action="store_true", help="force a model retrain")
    args = parser.parse_args()
    res = run_pipeline(backfill=args.backfill, retrain=args.retrain)
    if "metrics" in res:
        o = res["metrics"]["overall"]
        print(f"Backtest MAE {o['mae']} vs persistence {o['mae_persistence']} "
              f"(skill {o['skill_vs_persistence']:.0%})")
    print(f"Forecast rows written: {res['forecast_rows']}")


if __name__ == "__main__":
    main()
