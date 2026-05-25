"""GET /api/training-history and /api/summary endpoints."""

import json

import pandas as pd
from fastapi import APIRouter, HTTPException

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.features import FEATURE_COLS
from bist_fx.core.config import HISTORY_CSV, SEQ_LEN

router = APIRouter()


@router.get("/training-history")
async def get_training_history():
    if not HISTORY_CSV.exists():
        raise HTTPException(status_code=404, detail="Training history not found")
    history_df = pd.read_csv(HISTORY_CSV)
    return {
        "epochs": history_df.to_dict(orient="records"),
        "total_epochs": len(history_df),
    }


@router.get("/summary")
async def get_summary():
    return {
        "project": "BIST-FX Direction Prediction",
        "total_assets": len(ASSETS),
        "macro_assets": len([a for a in ASSETS if a in ["xu100", "usdtry", "eurtry", "gold"]]),
        "stock_assets": len([a for a in ASSETS if a not in ["xu100", "usdtry", "eurtry", "gold"]]),
        "features": len(FEATURE_COLS),
        "model": "Multi-Task LSTM + Attention",
        "seq_len": SEQ_LEN,
        "architecture": {
            "hidden_size": 128,
            "num_layers": 2,
            "dropout": 0.2,
            "output_heads": len(ASSETS) * 2,
        },
        "assets": [{"id": a, "label": ASSET_LABELS[a]} for a in ASSETS],
    }
