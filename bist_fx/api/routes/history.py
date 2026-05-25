"""GET /api/history/{asset} endpoint."""

import numpy as np
from fastapi import APIRouter, HTTPException

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.api.server import server

router = APIRouter()


@router.get("/history/{asset}")
async def get_price_history(asset: str, days: int = 99999):
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail=f"Asset '{asset}' not found")

    close_col = f"{asset}_close"
    if close_col not in server.merged_df.columns:
        raise HTTPException(status_code=500, detail=f"Column '{close_col}' not in dataset")

    df_slice = server.merged_df[["date", close_col]].tail(days).copy()
    df_slice.columns = ["date", "close"]
    df_slice["return"] = np.log(df_slice["close"] / df_slice["close"].shift(1))
    df_slice = df_slice.dropna()

    return {
        "asset": asset,
        "label": ASSET_LABELS[asset],
        "data": df_slice.to_dict(orient="records"),
        "total_days": len(df_slice),
    }
