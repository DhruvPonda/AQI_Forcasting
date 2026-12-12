"""Train, evaluate and run the AQI forecasting model.

One gradient-boosted model covers every horizon (horizon is a feature). It predicts the *change*
in daily mean AQI relative to the anchor day, which keeps it honest when AQI moves outside the
range seen in training.

Evaluation is a chronological backtest: the last ``test_days`` of anchors are held out and the
model is trained only on rows whose *target* day is before that window, so no future information
leaks in. The same backtest supplies the residuals used for forecast intervals.
"""

import io
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from src.collect import AQ_DAILY_KEY, WEATHER_KEY
from src.config import MODEL_CONFIG
from src.features import build_dataset, feature_columns
from src.storage import storage
from src.utils import get_aqi_category_and_color, get_current_ist_time, logger

MODEL_KEY = "models/forecaster.joblib"
METRICS_KEY = "models/metrics.json"
BACKTEST_KEY = "models/backtest.parquet"
FORECAST_KEY = "predictions/latest_forecast.parquet"

HORIZONS: List[int] = list(range(1, int(MODEL_CONFIG["horizons"]) + 1))


def _new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=600,
        learning_rate=0.04,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features="from_dtype",
        random_state=42,
    )


def _fit(train: pd.DataFrame, cols: List[str]) -> HistGradientBoostingRegressor:
    model = _new_model()
    model.fit(train[cols], train["target"] - train["aqi_lag_0"])
    return model


def _predict(model, frame: pd.DataFrame, cols: List[str]) -> np.ndarray:
    return np.clip(model.predict(frame[cols]) + frame["aqi_lag_0"].to_numpy(), 0, 500)


def _category(values) -> List[str]:
    return [get_aqi_category_and_color(v)[0] for v in values]


def load_inputs():
    aq = storage.load_parquet(AQ_DAILY_KEY)
    wx = storage.load_parquet(WEATHER_KEY)
    if aq is None or aq.empty or wx is None or wx.empty:
        raise RuntimeError("No stored data — run the data update first.")
    return aq, wx


def train_and_evaluate() -> Dict[str, Any]:
    """Backtest, then refit on all data and save model + metrics."""
    aq, wx = load_inputs()
    data = build_dataset(aq, wx, HORIZONS)
    labelled = data.dropna(subset=["target"])
    cols = feature_columns(data)

    test_days = int(MODEL_CONFIG["test_days"])
    cutoff = labelled["anchor_date"].max() - pd.Timedelta(days=test_days)
    train = labelled[labelled["target_date"] <= cutoff]
    test = labelled[labelled["anchor_date"] > cutoff].copy()
    logger.info("Backtest: %d train rows, %d test rows (anchors after %s)", len(train), len(test), cutoff.date())

    bt_model = _fit(train, cols)
    test["predicted"] = _predict(bt_model, test, cols)
    test["persistence"] = test["aqi_lag_0"]
    test["mean_7d"] = test["aqi_roll_mean_7"]
    test["error"] = test["predicted"] - test["target"]

    alpha = (1 - float(MODEL_CONFIG["interval"])) / 2
    per_h = []
    residual_q: Dict[int, List[float]] = {}
    for h, grp in test.groupby("horizon"):
        resid = grp["target"] - grp["predicted"]
        lo, hi = resid.quantile([alpha, 1 - alpha]).tolist()
        residual_q[int(h)] = [float(lo), float(hi)]
        mae = (grp["predicted"] - grp["target"]).abs().mean()
        mae_p = (grp["persistence"] - grp["target"]).abs().mean()
        mae_m = (grp["mean_7d"] - grp["target"]).abs().mean()
        cat_hit = np.mean(np.array(_category(grp["predicted"])) == np.array(_category(grp["target"])))
        cat_hit_p = np.mean(np.array(_category(grp["persistence"])) == np.array(_category(grp["target"])))
        per_h.append({
            "horizon": int(h),
            "mae": round(float(mae), 2),
            "rmse": round(float(np.sqrt((resid ** 2).mean())), 2),
            "mae_persistence": round(float(mae_p), 2),
            "mae_mean_7d": round(float(mae_m), 2),
            "skill_vs_persistence": round(float(1 - mae / mae_p), 3),
            "category_accuracy": round(float(cat_hit), 3),
            "category_accuracy_persistence": round(float(cat_hit_p), 3),
            "samples": int(len(grp)),
        })

    per_city = (
        test.assign(abs_err=test["error"].abs(), abs_err_p=(test["persistence"] - test["target"]).abs())
        .groupby("city", observed=True)[["abs_err", "abs_err_p"]].mean().round(2)
        .rename(columns={"abs_err": "mae", "abs_err_p": "mae_persistence"})
        .reset_index()
    )
    per_city["city"] = per_city["city"].astype(str)

    # Feature importance on a sample of the backtest (permutation = model-agnostic, honest)
    sample = test.sample(min(3000, len(test)), random_state=0)
    imp = permutation_importance(
        bt_model, sample[cols], sample["target"] - sample["aqi_lag_0"],
        n_repeats=3, random_state=0, scoring="neg_mean_absolute_error",
    )
    importance = (
        pd.DataFrame({"feature": cols, "importance": imp.importances_mean})
        .sort_values("importance", ascending=False).head(15)
    )

    # Final model on everything we have
    final_model = _fit(labelled, cols)
    trained_at = get_current_ist_time().isoformat()
    artifact = {
        "model": final_model,
        "feature_cols": cols,
        "residual_quantiles": residual_q,
        "trained_at": trained_at,
        "data_end": str(labelled["target_date"].max().date()),
    }
    buf = io.BytesIO()
    joblib.dump(artifact, buf)
    storage.save_bytes(MODEL_KEY, buf.getvalue())

    bt_out = test[["city", "anchor_date", "target_date", "horizon", "target", "predicted", "persistence"]].copy()
    bt_out["city"] = bt_out["city"].astype(str)
    storage.save_parquet(BACKTEST_KEY, bt_out)

    metrics = {
        "trained_at": trained_at,
        "model": "HistGradientBoostingRegressor (predicts change vs. anchor-day AQI)",
        "train_rows": int(len(labelled)),
        "data_start": str(labelled["anchor_date"].min().date()),
        "data_end": str(labelled["target_date"].max().date()),
        "backtest_start": str((cutoff + pd.Timedelta(days=1)).date()),
        "backtest_days": test_days,
        "interval": float(MODEL_CONFIG["interval"]),
        "overall": {
            "mae": round(float(test["error"].abs().mean()), 2),
            "mae_persistence": round(float((test["persistence"] - test["target"]).abs().mean()), 2),
            "mae_mean_7d": round(float((test["mean_7d"] - test["target"]).abs().mean()), 2),
        },
        "per_horizon": per_h,
        "per_city": per_city.to_dict(orient="records"),
        "feature_importance": importance.round(4).to_dict(orient="records"),
    }
    metrics["overall"]["skill_vs_persistence"] = round(
        1 - metrics["overall"]["mae"] / metrics["overall"]["mae_persistence"], 3
    )
    storage.save_json(METRICS_KEY, metrics)
    logger.info("Model trained. Backtest MAE %.2f (persistence %.2f)",
                metrics["overall"]["mae"], metrics["overall"]["mae_persistence"])
    return metrics


def load_model() -> Optional[Dict[str, Any]]:
    raw = storage.load_bytes(MODEL_KEY)
    if raw is None:
        return None
    try:
        return joblib.load(io.BytesIO(raw))
    except Exception as exc:  # e.g. saved with an incompatible sklearn version
        logger.warning("Could not load model (%s); it will be retrained.", exc)
        return None


def predict_latest(artifact: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Forecast the next ``horizons`` days for every city from its latest complete day."""
    artifact = artifact or load_model()
    if artifact is None:
        raise RuntimeError("No trained model found.")
    aq, wx = load_inputs()
    data = build_dataset(aq, wx, HORIZONS)
    cols = artifact["feature_cols"]

    latest_anchor = data.groupby("city", observed=True)["anchor_date"].transform("max")
    rows = data[data["anchor_date"] == latest_anchor].copy()
    rows = rows.dropna(subset=[c for c in cols if c.startswith("target_temperature")])  # need weather
    if rows.empty:
        return pd.DataFrame()

    rows["predicted_aqi"] = _predict(artifact["model"], rows, cols)
    q = artifact["residual_quantiles"]
    rows["lower_bound"] = np.clip(rows["predicted_aqi"] + rows["horizon"].map(lambda h: q[int(h)][0]), 0, 500)
    rows["upper_bound"] = np.clip(rows["predicted_aqi"] + rows["horizon"].map(lambda h: q[int(h)][1]), 0, 500)
    rows["category"] = _category(rows["predicted_aqi"])

    keep = {
        "city": "city", "anchor_date": "anchor_date", "horizon": "horizon",
        "target_date": "forecast_date", "predicted_aqi": "predicted_aqi",
        "lower_bound": "lower_bound", "upper_bound": "upper_bound", "category": "category",
        "target_temperature_2m_mean": "temperature", "target_wind_speed_10m_mean": "wind_speed",
        "target_precipitation_sum": "precipitation", "target_relative_humidity_2m_mean": "humidity",
    }
    out = rows[[c for c in keep if c in rows]].rename(columns=keep)
    out["city"] = out["city"].astype(str)
    out["generated_at"] = get_current_ist_time().isoformat()
    out["model_trained_at"] = artifact["trained_at"]
    out = out.sort_values(["city", "horizon"]).reset_index(drop=True)
    storage.save_parquet(FORECAST_KEY, out)
    return out
