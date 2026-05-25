"""Pytest configuration: çoklu model kaynaklarını yükler ve testleri
(model, asset) çifti üzerinden parametrize eder.

Desteklenen kaynaklar:
  - perasset_lstm  : data/processed/perasset_lstm_series.json
                     (multi-horizon: 5d, 1m, 3m, 1y)
  - forecaster_direct, forecaster_ar : data/processed/forecast_predictions.json
                     (tek-adım — '1d' olarak işaretlenir)
  - perasset_rnn   : eğer data/processed/perasset_rnn_series.json varsa
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


# ---------------------------------------------------------------------------
# Model adapter'ları:  her biri DataFrame + horizons listesi döner
#   DataFrame kolonları: date, current, pred_<h>, actual_<h>
# ---------------------------------------------------------------------------

def _adapter_perasset(json_path: Path):
    """perasset_*_series.json: multi-horizon."""
    HORIZONS = ["5d", "1m", "3m", "1y"]
    data = json.load(open(json_path))
    frames: dict[str, pd.DataFrame] = {}
    for asset, p in data.items():
        df = pd.DataFrame({
            "date": pd.to_datetime(p["dates"]),
            "current": p["current_price"],
        })
        for h in HORIZONS:
            df[f"pred_{h}"] = p[f"pred_{h}"]
            df[f"actual_{h}"] = p[f"actual_{h}"]
        frames[asset] = df.reset_index(drop=True)
    return frames, HORIZONS


def _adapter_forecaster(json_path: Path, mode: str):
    """forecast_predictions.json: tek-adım.
    mode='direct' -> predicted_price; mode='ar' -> autoregressive_price.
    current = actual_price.shift(1)  (önceki günün fiyatı)
    """
    HORIZONS = ["1d"]
    data = json.load(open(json_path))
    pred_key = "predicted_price" if mode == "direct" else "autoregressive_price"
    frames: dict[str, pd.DataFrame] = {}
    for asset, p in data.items():
        actual = pd.Series(p["actual_price"])
        df = pd.DataFrame({
            "date": pd.to_datetime(p["dates"]),
            "current": actual.shift(1),
            "pred_1d": p[pred_key],
            "actual_1d": p["actual_price"],
        })
        frames[asset] = df.reset_index(drop=True)
    return frames, HORIZONS


# ---------------------------------------------------------------------------
# Mevcut model kaynakları
# ---------------------------------------------------------------------------

def _discover_models() -> dict[str, Callable]:
    models: dict[str, Callable] = {}

    # Discover all perasset_*_series.json files dynamically (includes gru, prophet, arima, etc.)
    for f in PROC.glob("perasset_*_series.json"):
        model_name = f.name.replace("_series.json", "")
        models[model_name] = lambda f=f: _adapter_perasset(f)

    for mt in ("lstm", "rnn", "gru"):
        f = PROC / f"multihorizon_{mt}_series.json"
        if f.exists():
            models[f"multihorizon_{mt}"] = lambda f=f: _adapter_perasset(f)

    f = PROC / "forecast_predictions.json"
    if f.exists():
        models["forecaster_direct"] = lambda f=f: _adapter_forecaster(f, "direct")
        models["forecaster_ar"]     = lambda f=f: _adapter_forecaster(f, "ar")

    return models


MODELS = _discover_models()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def model_cache() -> dict[str, tuple[dict, list[str]]]:
    """Her model için (frames_dict, horizons) cache'le."""
    cache: dict[str, tuple[dict, list[str]]] = {}
    for name, loader in MODELS.items():
        try:
            cache[name] = loader()
        except Exception as exc:
            pytest.fail(f"{name} yüklenemedi: {exc}")
    return cache


@pytest.fixture
def asset_frame(model_cache, model, asset) -> tuple[pd.DataFrame, list[str]]:
    frames, horizons = model_cache[model]
    if asset not in frames:
        pytest.skip(f"{model}: '{asset}' yok")
    return frames[asset], horizons


# ---------------------------------------------------------------------------
# Parametrize: (model, asset) çiftleri
# ---------------------------------------------------------------------------

def pytest_addoption(parser):
    parser.addoption("--asset", action="store", default=None,
                     help="Sadece tek bir asset (örn. xu100)")
    parser.addoption("--model", action="store", default=None,
                     help="Sadece tek bir model (örn. perasset_lstm)")


def pytest_generate_tests(metafunc):
    if "model" in metafunc.fixturenames and "asset" in metafunc.fixturenames:
        sel_model = metafunc.config.getoption("--model")
        sel_asset = metafunc.config.getoption("--asset")
        params: list[tuple[str, str]] = []
        ids: list[str] = []
        for model_name, loader in MODELS.items():
            if sel_model and model_name != sel_model:
                continue
            try:
                frames, _ = loader()
            except Exception:
                continue
            for asset_key in frames.keys():
                if sel_asset and asset_key != sel_asset:
                    continue
                params.append((model_name, asset_key))
                ids.append(f"{model_name}-{asset_key}")
        metafunc.parametrize(("model", "asset"), params, ids=ids)
