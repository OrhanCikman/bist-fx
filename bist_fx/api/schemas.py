"""Pydantic response models for the API."""

from __future__ import annotations
from pydantic import BaseModel, Field


class AssetInfo(BaseModel):
    id: str
    label: str
    category: str
    has_volume: bool


class PredictionItem(BaseModel):
    asset: str
    label: str
    current_price: float | None
    predicted_price: float | None
    predicted_return: float
    predicted_return_pct: float
    direction: str
    direction_confidence: float
    date: str | None


class PredictResponse(BaseModel):
    predictions: list[PredictionItem]
    date: str | None
    model: str


class HistoryPoint(BaseModel):
    date: str
    close: float
    return_val: float = Field(alias="return")

    model_config = {"populate_by_name": True}


class PriceHistoryResponse(BaseModel):
    asset: str
    label: str
    data: list[HistoryPoint]
    total_days: int
