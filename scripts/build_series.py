"""Mevcut checkpoint'lerden tüm modellerin 'series' JSON çıktılarını üretir.

Bu script eğitim YAPMAZ — sadece data/models/ altındaki kayıtlı checkpoint'leri
yükler ve test seti üzerinde inference koşturur.

Üretilen dosyalar (data/processed/ altında):
  perasset_lstm_series.json     (mevcut, üzerine yazar)
  perasset_rnn_series.json      (yeni)
  multihorizon_lstm_series.json (yeni)

Çalıştırma:
    python -m scripts.build_series
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.features import FEATURE_COLS, FORECAST_HORIZONS, HORIZON_LABELS
from bist_fx.models.multihorizon import MultiHorizonDataPipeline
from bist_fx.training.multihorizon_trainer import build_model, DEVICE
from bist_fx.training.perasset_trainer import PerAssetTrainer


# ---------------------------------------------------------------------------
# Ortak argümanlar — eğitilmiş modellerin parametreleri ile uyumlu olmalı
# ---------------------------------------------------------------------------

class Args:
    seq_len = 20
    batch_size = 64
    num_layers = 2
    nhead = 4
    # perasset default'ları:
    perasset_hidden = 64
    perasset_dropout = 0.3
    # multihorizon default'ları (mevcut checkpoint hidden=64 ile eğitilmiş):
    multihorizon_hidden = 64
    multihorizon_dropout = 0.2


def _make_args(model_type: str, hidden_size: int, dropout: float):
    a = argparse.Namespace()
    a.model_type = model_type
    a.seq_len = Args.seq_len
    a.hidden_size = hidden_size
    a.num_layers = Args.num_layers
    a.dropout = dropout
    a.nhead = Args.nhead
    return a


# ---------------------------------------------------------------------------
# Per-asset modelleri için series üreticisi
# ---------------------------------------------------------------------------

def build_perasset_series(model_type: str, data_dir: Path, model_dir: Path,
                          test_loader, meta) -> dict:
    args = _make_args(model_type, Args.perasset_hidden, Args.perasset_dropout)
    series_all: dict = {}
    print(f"\n[perasset_{model_type}] series üretiliyor...")
    for i, asset in enumerate(ASSETS):
        ckpt = model_dir / f"perasset_{model_type}_{asset}.pt"
        if not ckpt.exists():
            print(f"  [SKIP] {asset:8s}  ({ckpt.name} yok)")
            continue
        model = build_model(model_type, args, n_assets=1).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        _, series = PerAssetTrainer._eval_asset(test_loader, meta, model, i, DEVICE)
        series_all[asset] = series
        print(f"  [OK]   {asset:8s}  (n={len(series['dates'])})")
    out = data_dir / "processed" / f"perasset_{model_type}_series.json"
    out.write_text(json.dumps(series_all, indent=2))
    print(f"  -> {out}")
    return series_all


# ---------------------------------------------------------------------------
# Multi-horizon (tek-model, tüm asset) için series üreticisi
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_multihorizon_series(model_type: str, data_dir: Path, model_dir: Path,
                              test_loader, meta) -> dict:
    args = _make_args(model_type, Args.multihorizon_hidden, Args.multihorizon_dropout)
    stem = f"best_multihorizon_{model_type}"
    ckpt = model_dir / f"{stem}.pt"
    if not ckpt.exists():
        # Geriye-uyumluluk: eski checkpoint adı 'best_multihorizon_lstm.pt' yerine
        # 'best_multihorizon.pt' olabilir.
        alt = model_dir / "best_multihorizon.pt"
        if alt.exists() and model_type == "lstm":
            ckpt = alt
        else:
            print(f"\n[multihorizon_{model_type}] checkpoint yok, atlandı.")
            return {}

    print(f"\n[multihorizon_{model_type}] series üretiliyor (ckpt={ckpt.name})")
    model = build_model(model_type, args, n_assets=len(ASSETS)).to(DEVICE)
    raw_sd = torch.load(ckpt, map_location=DEVICE, weights_only=True)
    # Eski/yeni anahtar adı farkları için remap (geriye-uyumluluk).
    rename_map = {"attention.": "attn.", "layer_norm.": "norm."}
    fixed_sd = {}
    for k, v in raw_sd.items():
        nk = k
        for old, new in rename_map.items():
            if nk.startswith(old):
                nk = new + nk[len(old):]
        fixed_sd[nk] = v
    missing, unexpected = model.load_state_dict(fixed_sd, strict=False)
    if missing or unexpected:
        print(f"  [WARN] missing={len(missing)} unexpected={len(unexpected)} "
              f"(yine de inference deneniyor)")
    model.eval()

    ret_mean = meta["ret_mean"]
    ret_std = meta["ret_std"]
    cur_close = meta["test_current_close"]
    future_close = meta["test_future_close"]
    dates = meta.get("test_dates", [])

    all_price, all_dp, all_dt = [], [], []
    for xb, yp, yd in test_loader:
        po, dl = model(xb.to(DEVICE))
        all_price.append(po.cpu().numpy())
        all_dp.append((torch.sigmoid(dl) >= 0.5).int().cpu().numpy())
        all_dt.append(yd.int().numpy())

    price_pred = np.concatenate(all_price)  # (N, n_assets, 4)
    dir_pred = np.concatenate(all_dp)        # (N, n_assets)
    dir_true = np.concatenate(all_dt)

    n_pts = min(len(price_pred), len(cur_close))
    series_all: dict = {}
    for i, asset in enumerate(ASSETS):
        s = {
            "dates": dates[:n_pts] if dates else [str(k) for k in range(n_pts)],
            "current_price": [round(float(v), 4) if not np.isnan(v) else None
                              for v in cur_close[:n_pts, i]],
            "dir_pred": dir_pred[:n_pts, i].tolist(),
            "dir_actual": dir_true[:n_pts, i].tolist(),
        }
        for j, h in enumerate(FORECAST_HORIZONS):
            lbl = HORIZON_LABELS[h]
            ret = price_pred[:n_pts, i, j] * ret_std[i, j] + ret_mean[i, j]
            pred_p = cur_close[:n_pts, i] * np.exp(ret)
            true_p = future_close[h][:n_pts, i]
            s[f"pred_{lbl}"] = [round(float(v), 4) if not np.isnan(v) else None
                                for v in pred_p]
            s[f"actual_{lbl}"] = [round(float(v), 4) if not np.isnan(v) else None
                                  for v in true_p]
        series_all[asset] = s
        print(f"  [OK]   {asset:8s}")

    out = data_dir / "processed" / f"multihorizon_{model_type}_series.json"
    out.write_text(json.dumps(series_all, indent=2))
    print(f"  -> {out}")
    return series_all


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Mevcut checkpoint'lerden series üret.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--skip-perasset", action="store_true")
    parser.add_argument("--skip-multihorizon", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = data_dir / "models"

    pipeline = MultiHorizonDataPipeline(data_dir, Args.seq_len, Args.batch_size)
    _, _, test_loader, meta = pipeline.prepare()
    print(f"Test loader hazır: {len(test_loader.dataset)} örnek")

    if not args.skip_perasset:
        for mt in ("lstm", "rnn"):
            build_perasset_series(mt, data_dir, model_dir, test_loader, meta)

    if not args.skip_multihorizon:
        build_multihorizon_series("lstm", data_dir, model_dir, test_loader, meta)


if __name__ == "__main__":
    main()
