"""GET /api/assets endpoint."""

from fastapi import APIRouter
from bist_fx.core.assets import ASSETS, ASSET_LABELS, ASSETS_WITH_VOLUME

router = APIRouter()


@router.get("/assets")
async def get_assets():
    assets_info = []
    for asset in ASSETS:
        category = "macro" if asset in ["xu100", "usdtry", "eurtry", "gold"] else "stock"
        assets_info.append({
            "id": asset,
            "label": ASSET_LABELS[asset],
            "category": category,
            "has_volume": asset in ASSETS_WITH_VOLUME,
        })
    return {"assets": assets_info, "total": len(ASSETS)}
