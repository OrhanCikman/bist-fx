"""GET /api/multihorizon, /api/multihorizon/{asset}, /api/multihorizon/live endpoints."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from fastapi import APIRouter, HTTPException

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.config import DATA_DIR, SEQ_LEN
from bist_fx.core.features import FEATURE_COLS, FORECAST_HORIZONS, HORIZON_LABELS
from bist_fx.models.multihorizon import MultiHorizonDataPipeline
from bist_fx.training.multihorizon_trainer import build_model
from bist_fx.api.server import server

router = APIRouter()

SUPPORTED_MODELS   = ["lstm", "gru", "rnn", "sklearn", "prophet", "arima"]
DEEP_MODELS        = ["lstm", "gru", "rnn"]
_H_LABELS          = [HORIZON_LABELS[h] for h in FORECAST_HORIZONS]   # ['5d','1m','3m','1y']

# ---------------------------------------------------------------------------
# In-memory caches so models are loaded only once per API lifetime
# ---------------------------------------------------------------------------
_model_cache: dict = {}   # (model_type, asset) -> nn.Module
_meta_cache:  dict = {}   # model_type -> {ret_mean, ret_std, scaler_mean, scaler_std}


def _perasset_args(model_type: str):
    """Minimal namespace matching perasset_trainer CLI defaults."""
    return SimpleNamespace(hidden_size=64, num_layers=2, dropout=0.3)


_KEY_MAP = {
    "attention.": "attn.",
    "layer_norm.": "norm.",
}


def _remap_state_dict(sd: dict) -> dict:
    """Translate old checkpoint key names to current model names."""
    new_sd = {}
    for k, v in sd.items():
        new_k = k
        for old, new in _KEY_MAP.items():
            new_k = new_k.replace(old, new)
        new_sd[new_k] = v
    return new_sd


def _load_asset_model(model_type: str, asset: str):
    """Load (or return cached) a single per-asset model."""
    key = (model_type, asset)
    if key not in _model_cache:
        ckpt = DATA_DIR / "models" / f"perasset_{model_type}_{asset}.pt"
        if not ckpt.exists():
            return None
        args = _perasset_args(model_type)
        m    = build_model(model_type, args, n_assets=1)
        sd   = torch.load(ckpt, weights_only=True, map_location="cpu")
        m.load_state_dict(_remap_state_dict(sd))
        m.eval()
        _model_cache[key] = m
    return _model_cache[key]


def _get_meta(model_type: str) -> dict:
    """Compute (or return cached) ret_mean / ret_std from training data."""
    if model_type not in _meta_cache:
        train_csv = DATA_DIR / "processed" / "bist_fx_train.csv"
        if not train_csv.exists():
            raise HTTPException(status_code=500, detail="bist_fx_train.csv not found")
        train_df = MultiHorizonDataPipeline._add_horizon_returns(
            pd.read_csv(train_csv)
        )
        ret_mean = np.stack(
            [train_df[[f"{a}_target_return_{h}d" for a in ASSETS]].mean().values
             for h in FORECAST_HORIZONS], axis=1
        )   # (n_assets, N_HORIZONS)
        ret_std  = np.stack(
            [train_df[[f"{a}_target_return_{h}d" for a in ASSETS]].std().values
             for h in FORECAST_HORIZONS], axis=1
        )
        ret_std[ret_std == 0] = 1.0

        feats        = train_df[FEATURE_COLS].values
        scaler_mean  = feats.mean(axis=0)
        scaler_std   = feats.std(axis=0)
        scaler_std[scaler_std == 0] = 1.0

        _meta_cache[model_type] = {
            "ret_mean":    ret_mean,
            "ret_std":     ret_std,
            "scaler_mean": scaler_mean,
            "scaler_std":  scaler_std,
        }
    return _meta_cache[model_type]


def _load_series(model: str) -> dict:
    path = DATA_DIR / "processed" / f"perasset_{model}_series.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Series not found for model '{model}'. Run perasset_trainer first.",
        )
    with open(path) as f:
        return json.load(f)


def _load_results(model: str) -> dict:
    path = DATA_DIR / "processed" / f"perasset_{model}_results.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Results not found for model '{model}'. Run perasset_trainer first.",
        )
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# GET /api/multihorizon?model=lstm
# Returns latest horizon predictions (last test date) for all assets.
# ---------------------------------------------------------------------------

def _live_predictions(model: str) -> list[dict]:
    """Run per-asset models on the latest available data row.
    Used when perasset_{model}_series.json has not been generated yet.
    """
    if server.merged_df is None or len(server.merged_df) < SEQ_LEN + 1:
        return []

    meta      = _get_meta(model)
    feats     = server.merged_df[FEATURE_COLS].values
    X_scaled  = (feats - meta["scaler_mean"]) / meta["scaler_std"]
    seq       = torch.tensor(X_scaled[-SEQ_LEN:], dtype=torch.float32).unsqueeze(0)
    last_row  = server.merged_df.iloc[-1]
    last_date = str(last_row.get("date", ""))

    results_json = {}
    rj_path = DATA_DIR / "processed" / f"perasset_{model}_results.json"
    if rj_path.exists():
        with open(rj_path) as f:
            results_json = json.load(f)

    predictions = []
    for ai, asset in enumerate(ASSETS):
        m = _load_asset_model(model, asset)
        if m is None:
            continue
        close_col = f"{asset}_close"
        cur = float(last_row[close_col]) if close_col in last_row.index else None
        if cur is None or np.isnan(cur):
            continue

        with torch.no_grad():
            price_out, dir_logits = m(seq)   # (1, 1, N_HORIZONS)

        # price_out is normalized return — denormalize per-asset
        norm_ret  = price_out[0, 0].numpy()           # (N_HORIZONS,)
        ret_mean  = meta["ret_mean"][ai]              # (N_HORIZONS,)
        ret_std   = meta["ret_std"][ai]               # (N_HORIZONS,)
        pred_rets = norm_ret * ret_std + ret_mean     # actual log-returns
        dir_conf = float(torch.sigmoid(dir_logits[0, 0]).item())

        horizons = {}
        for hi, lbl in enumerate(_H_LABELS):
            pp      = float(cur) * float(np.exp(pred_rets[hi]))
            ret_pct = round((pp / cur - 1) * 100, 2)
            horizons[lbl] = {
                "predicted_price":     round(pp, 4),
                "actual_price":        None,
                "predicted_return_pct": ret_pct,
                "direction": "UP" if pp > cur else "DOWN",
            }

        metrics = results_json.get(asset, {})
        predictions.append({
            "asset":    asset,
            "label":    ASSET_LABELS[asset],
            "category": "macro" if asset in ("xu100", "usdtry", "eurtry", "gold") else "stock",
            "current_price": round(cur, 4),
            "date":          last_date,
            "horizons":      horizons,
            "direction_5d":  horizons["5d"]["direction"],
            "direction_confidence": dir_conf,
            "metrics":       metrics,
            "model":         model,
        })
    return predictions


@router.get("/multihorizon")
async def get_multihorizon_predictions(model: str = "lstm"):
    if model not in SUPPORTED_MODELS:
        raise HTTPException(status_code=400,
                            detail=f"model must be one of {SUPPORTED_MODELS}")

    # Try pre-computed series first; fall back to live inference
    series_path = DATA_DIR / "processed" / f"perasset_{model}_series.json"
    if not series_path.exists():
        preds = _live_predictions(model)
        if not preds:
            raise HTTPException(status_code=404,
                detail=f"No model files found for '{model}'. Train first.")
        return {"predictions": preds, "model": model, "source": "live"}

    series  = _load_series(model)
    results = _load_results(model)

    predictions = []
    for asset in ASSETS:
        if asset not in series:
            continue
        s = series[asset]
        n = len(s.get("dates", []))
        if n == 0:
            continue

        idx = n - 1
        cur = s["current_price"][idx] if s["current_price"] else None

        horizons = {}
        for lbl in _H_LABELS:
            pred_p   = s.get(f"pred_{lbl}",   [None] * n)[idx]
            actual_p = s.get(f"actual_{lbl}", [None] * n)[idx]
            ret_pct  = round((pred_p / cur - 1) * 100, 2) if (cur and pred_p) else None
            horizons[lbl] = {
                "predicted_price":      pred_p,
                "actual_price":         actual_p,
                "predicted_return_pct": ret_pct,
                "direction": "UP" if (pred_p and cur and pred_p > cur) else "DOWN",
            }

        dir_pred_list = s.get("dir_pred", [])
        dir_prob = int(dir_pred_list[idx]) if idx < len(dir_pred_list) else None
        metrics  = results.get(asset, {})

        predictions.append({
            "asset":    asset,
            "label":    ASSET_LABELS[asset],
            "category": "macro" if asset in ("xu100", "usdtry", "eurtry", "gold") else "stock",
            "current_price": cur,
            "date":          s["dates"][idx] if s.get("dates") else None,
            "horizons":      horizons,
            "direction_5d":  horizons["5d"]["direction"],
            "direction_confidence": 0.6 if dir_prob == 1 else 0.4,
            "metrics":       metrics,
            "model":         model,
        })

    return {"predictions": predictions, "model": model, "source": "cached"}


# ---------------------------------------------------------------------------
# GET /api/multihorizon/test/{asset}?model=lstm
# Run per-asset model day-by-day on the last ~300 rows.
# Returns actual vs predicted for all 4 horizons + per-horizon metrics.
# ---------------------------------------------------------------------------

_HORIZON_DAYS = dict(zip(_H_LABELS, [5, 21, 63, 252]))


@router.get("/multihorizon/test/{asset}")
async def get_test_series(asset: str, model: str = "lstm"):
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail=f"Asset '{asset}' not found")
    if model not in SUPPORTED_MODELS:
        raise HTTPException(status_code=400,
                            detail=f"model must be one of {SUPPORTED_MODELS}")

    # Try loading precomputed series first (instant)
    try:
        series_data = _load_series(model)
        results_data = _load_results(model)
        s = series_data.get(asset, {})
        n = len(s.get("dates", []))
        if n > 0:
            metrics = results_data.get(asset, {})
            formatted_metrics = {}
            for lbl in _H_LABELS:
                h_metrics = metrics.get(lbl, {})
                formatted_metrics[lbl] = {
                    "mae": h_metrics.get("mae") if "mae" in h_metrics else h_metrics.get("MAE"),
                    "rmse": h_metrics.get("rmse") if "rmse" in h_metrics else h_metrics.get("RMSE"),
                    "dir_acc": h_metrics.get("dir_acc") if "dir_acc" in h_metrics else metrics.get("direction", {}).get("Accuracy"),
                    "n": n,
                }
            
            if "direction" in metrics:
                formatted_metrics["direction"] = {
                    "accuracy": metrics["direction"].get("Accuracy"),
                    "f1": metrics["direction"].get("F1")
                }
            else:
                formatted_metrics["direction"] = {
                    "accuracy": metrics.get("5d", {}).get("dir_acc"),
                    "f1": 0.0
                }

            points = []
            for i in range(n):
                pt = {
                    "date":          s["dates"][i] if s.get("dates") else str(i),
                    "current_price": s["current_price"][i] if s.get("current_price") else None,
                    "direction_conf": 0.6 if i < len(s.get("dir_pred", [])) and s["dir_pred"][i] == 1 else 0.4,
                }
                for lbl in _H_LABELS:
                    pt[f"pred_{lbl}"] = s.get(f"pred_{lbl}", [None]*n)[i]
                    pt[f"actual_{lbl}"] = s.get(f"actual_{lbl}", [None]*n)[i]
                points.append(pt)

            return {
                "asset":   asset,
                "label":   ASSET_LABELS[asset],
                "model":   model,
                "n_days":  n,
                "metrics": formatted_metrics,
                "series":  points,
            }
    except Exception as e:
        pass

    if model not in DEEP_MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"No precomputed series data found for model '{model}'",
        )

    m = _load_asset_model(model, asset)
    if m is None:
        raise HTTPException(status_code=404,
                            detail=f"Model file not found for {model}/{asset}. Train first.")

    if server.merged_df is None or len(server.merged_df) < SEQ_LEN + max(_HORIZON_DAYS.values()) + 1:
        raise HTTPException(status_code=500, detail="Not enough data in merged_df")

    meta      = _get_meta(model)
    df        = server.merged_df
    feats     = df[FEATURE_COLS].values
    X_scaled  = (feats - meta["scaler_mean"]) / meta["scaler_std"]

    ai        = ASSETS.index(asset)
    close_col = f"{asset}_close"
    closes    = df[close_col].values.astype(float)
    dates     = df["date"].astype(str).values if "date" in df.columns else None

    n     = len(X_scaled)
    start = max(SEQ_LEN, n - 750)   # ~last 750 trading days (~3 yrs); gives ~500 rows with 1y actuals

    series: list[dict] = []
    err_lists = {lbl: [] for lbl in _H_LABELS}
    dir_lists = {lbl: [] for lbl in _H_LABELS}

    for i in range(start, n):
        cur = closes[i]
        if np.isnan(cur):
            continue

        seq = torch.tensor(X_scaled[i - SEQ_LEN:i], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            price_out, dir_logits = m(seq)

        norm_ret  = price_out[0, 0].numpy()
        pred_rets = norm_ret * meta["ret_std"][ai] + meta["ret_mean"][ai]
        dir_conf  = float(torch.sigmoid(dir_logits[0, 0]).item())

        pt: dict = {
            "date":          dates[i] if dates is not None else str(i),
            "current_price": round(float(cur), 4),
            "direction_conf": round(dir_conf, 4),
        }

        for hi, lbl in enumerate(_H_LABELS):
            days     = _HORIZON_DAYS[lbl]
            pp       = float(cur) * float(np.exp(pred_rets[hi]))
            pt[f"pred_{lbl}"] = round(pp, 4)

            fi = i + days
            if fi < n and not np.isnan(closes[fi]):
                ap = float(closes[fi])
                pt[f"actual_{lbl}"] = round(ap, 4)
                err_lists[lbl].append(abs(pp - ap))
                dir_lists[lbl].append(int((pp > cur) == (ap > cur)))
            else:
                pt[f"actual_{lbl}"] = None

        series.append(pt)

    metrics: dict = {}
    for lbl in _H_LABELS:
        errs = err_lists[lbl]
        dirs = dir_lists[lbl]
        if errs:
            metrics[lbl] = {
                "mae":     round(sum(errs) / len(errs), 4),
                "rmse":    round(math.sqrt(sum(e * e for e in errs) / len(errs)), 4),
                "dir_acc": round(sum(dirs) / len(dirs), 4) if dirs else None,
                "n":       len(errs),
            }
        else:
            metrics[lbl] = {"mae": None, "rmse": None, "dir_acc": None, "n": 0}

    if "5d" in metrics:
        metrics["direction"] = {
            "accuracy": metrics["5d"].get("dir_acc"),
            "f1": 0.0
        }

    return {
        "asset":   asset,
        "label":   ASSET_LABELS[asset],
        "model":   model,
        "n_days":  len(series),
        "metrics": metrics,
        "series":  series,
    }


# ---------------------------------------------------------------------------
# GET /api/multihorizon/{asset}?model=lstm
# Returns full test-period series for the chart.
# ---------------------------------------------------------------------------

@router.get("/multihorizon/{asset}")
async def get_multihorizon_series(asset: str, model: str = "lstm"):
    if asset not in ASSETS:
        raise HTTPException(status_code=404, detail=f"Asset '{asset}' not found")
    if model not in SUPPORTED_MODELS:
        raise HTTPException(status_code=400,
                            detail=f"model must be one of {SUPPORTED_MODELS}")

    series  = _load_series(model)
    results = _load_results(model)

    if asset not in series:
        raise HTTPException(status_code=404,
                            detail=f"No series data for '{asset}'")

    s = series[asset]
    n = len(s.get("dates", []))
    metrics = results.get(asset, {})

    points = []
    for i in range(n):
        pt = {
            "date":          s["dates"][i] if s.get("dates") else str(i),
            "current_price": s["current_price"][i] if s.get("current_price") else None,
            "dir_pred":      s["dir_pred"][i]   if i < len(s.get("dir_pred",   [])) else None,
            "dir_actual":    s["dir_actual"][i] if i < len(s.get("dir_actual", [])) else None,
        }
        for lbl in _H_LABELS:
            pt[f"pred_{lbl}"]   = s.get(f"pred_{lbl}",   [None]*n)[i]
            pt[f"actual_{lbl}"] = s.get(f"actual_{lbl}", [None]*n)[i]
        points.append(pt)

    return {
        "asset":   asset,
        "label":   ASSET_LABELS[asset],
        "model":   model,
        "horizons": _H_LABELS,
        "metrics": metrics,
        "series":  points,
    }
