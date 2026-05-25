"""GET /api/metrics endpoint."""

import json

from fastapi import APIRouter
import pandas as pd

from bist_fx.core.assets import ASSET_LABELS
from bist_fx.core.config import PROC_DIR, BASELINE_CSV

router = APIRouter()

_DEEP_MODELS = ["lstm", "gru", "rnn"]


def _load_perasset_metrics(model: str) -> dict:
    """Load perasset_{model}_results.json and normalize to {asset: {price, direction}}."""
    path = PROC_DIR / f"perasset_{model}_results.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    out = {}
    for asset, data in raw.items():
        h5d = data.get("5d", {})
        out[asset] = {
            "price": {
                "MAE":  h5d.get("MAE")  or h5d.get("mae")  or 0.0,
                "RMSE": h5d.get("RMSE") or h5d.get("rmse") or 0.0,
            },
            "direction": {
                "Accuracy": data.get("direction", {}).get("Accuracy", 0.0),
                "F1":       data.get("direction", {}).get("F1",       0.0),
            },
        }
    return out


@router.get("/metrics")
async def get_metrics():
    model_metrics = {m: _load_perasset_metrics(m) for m in _DEEP_MODELS}

    baseline_metrics: dict = {}
    if BASELINE_CSV.exists():
        baseline_df = pd.read_csv(BASELINE_CSV)
        for _, row in baseline_df.iterrows():
            asset      = row.get("asset", "")
            model_name = row.get("model", "")
            asset_key  = next((k for k, v in ASSET_LABELS.items() if v == asset), None)
            if asset_key and model_name:
                baseline_metrics.setdefault(asset_key, {})[model_name] = {
                    "MAE":      float(row.get("price_MAE",    0)),
                    "RMSE":     float(row.get("price_RMSE",   0)),
                    "Accuracy": float(row.get("dir_Accuracy", 0)),
                    "F1":       float(row.get("dir_F1",       0)),
                }

    return {
        "lstm":      model_metrics["lstm"],
        "gru":       model_metrics["gru"],
        "rnn":       model_metrics["rnn"],
        "baselines": baseline_metrics,
    }
