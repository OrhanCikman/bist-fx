"""GET /api/forecast/horizons and /api/forecast/{asset} endpoints."""

import json

# pyrefly: ignore [missing-import]
from fastapi import APIRouter, HTTPException

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.config import DATA_DIR

router = APIRouter()

HORIZON_DAYS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}

# Forecaster modelleri: 1-günlük peşpeşe tahmin üreten modeller.
# Her birinin series JSON çıktısı aynı formatta (dates, actual_price, predicted_price, ...).
FORECAST_MODELS = {
    "lstm":    "forecast_predictions.json",    # Çok-adımlı LSTM forecaster (direct + AR)
    "prophet": "prophet_predictions.json",     # Facebook Prophet
    "arima":   "arima_predictions.json",       # ARIMA(1,0,1) via sktime
}
SUPPORTED_FORECAST_MODELS = list(FORECAST_MODELS.keys())


@router.get("/forecast/horizons")
async def get_forecast_horizons():
    results_path = DATA_DIR / "processed" / "multistep_results.json"
    if not results_path.exists():
        raise HTTPException(status_code=404, detail="Run forecast_multistep.py first")
    with open(results_path) as f:
        return json.load(f)


@router.get("/forecast/models")
async def list_forecast_models():
    """UI için: hangi forecast modelleri seçilebilir, hangileri hazır?"""
    return {
        "models": [
            {
                "key":       m,
                "file":      f,
                "available": (DATA_DIR / "processed" / f).exists(),
            }
            for m, f in FORECAST_MODELS.items()
        ]
    }


@router.get("/forecast/{asset}")
async def get_forecast_series(asset: str, horizon: str = "1Y", model: str = "lstm"):
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail=f"Asset '{asset}' not found")
    if horizon not in HORIZON_DAYS:
        raise HTTPException(status_code=400, detail=f"horizon must be one of {list(HORIZON_DAYS)}")
    if model not in FORECAST_MODELS:
        raise HTTPException(status_code=400,
                            detail=f"model must be one of {SUPPORTED_FORECAST_MODELS}")

    series_path = DATA_DIR / "processed" / FORECAST_MODELS[model]
    if not series_path.exists():
        raise HTTPException(status_code=404,
                            detail=f"Series file not found for model '{model}' ({series_path.name})")

    with open(series_path) as f:
        all_series = json.load(f)

    if asset not in all_series:
        raise HTTPException(status_code=404, detail=f"No forecast data for '{asset}'")

    s    = all_series[asset]
    days = HORIZON_DAYS[horizon]
    n    = min(days, len(s["dates"]))
    start_idx = len(s["dates"]) - n

    metrics = {}
    results_path = DATA_DIR / "processed" / "multistep_results.json"
    if results_path.exists():
        with open(results_path) as f:
            summary = json.load(f)
        metrics = summary.get(horizon, {}).get(asset, {})

    return {
        "asset":   asset,
        "label":   ASSET_LABELS[asset],
        "horizon": horizon,
        "model":   model,
        "n_days":  n,
        "metrics": metrics,
        "series": [
            {
                "date":                 s["dates"][i],
                "actual_price":         s["actual_price"][i],
                "predicted_price":      s["predicted_price"][i],
                "autoregressive_price": s.get("autoregressive_price", s["predicted_price"])[i],
                "actual_dir":           s["actual_dir"][i],
                "predicted_dir":        s["predicted_dir"][i],
                "ar_predicted_dir":     s.get("ar_predicted_dir", s["predicted_dir"])[i],
            }
            for i in range(start_idx, len(s["dates"]))
        ],
    }
