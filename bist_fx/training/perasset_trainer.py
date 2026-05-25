"""PerAssetTrainer — trains one independent multi-horizon model per asset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.features import FEATURE_COLS, FORECAST_HORIZONS, HORIZON_LABELS
from bist_fx.models.multihorizon import MultiHorizonDataPipeline, N_HORIZONS
from bist_fx.models.losses import DirectionalLoss, FocalLoss
from bist_fx.training.multihorizon_trainer import (
    horizon_price_loss, build_model, MODEL_TYPES, _add_common_args, DEVICE,
)

import pandas as pd


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class PerAssetTrainer:
    """Trains one MultiHorizon model per asset using all 277 features as input.

    Each model has n_assets=1; only the target asset's labels are used.
    Saves 14 checkpoints: ``perasset_{model_type}_{asset}.pt``.
    """

    @staticmethod
    def _step(model, loader, price_crit, dir_crit, asset_idx, device, optimizer=None):
        """One full pass over a loader.  Pass optimizer=None for eval mode."""
        training = optimizer is not None
        model.train(training)
        total = p_t = d_t = 0.0
        n = 0
        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for xb, yp, yd in loader:
                xb   = xb.to(device)
                yp_i = yp[:, asset_idx:asset_idx + 1, :].to(device)  # (B, 1, 4)
                yd_i = yd[:, asset_idx:asset_idx + 1].to(device)      # (B, 1)
                po, dl = model(xb)
                lp   = horizon_price_loss(price_crit, po, yp_i)
                ld   = dir_crit(dl, yd_i)
                loss = lp + 0.5 * ld
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                total += loss.item(); p_t += lp.item(); d_t += ld.item()
                n += 1
        return total / max(n, 1), p_t / max(n, 1), d_t / max(n, 1)

    @staticmethod
    def _eval_asset(loader, meta, model, asset_idx, device, split="test") -> tuple[dict, dict]:
        """Returns (metrics_dict, series_dict) for one asset."""
        model.eval()
        ret_mean, ret_std = meta["ret_mean"], meta["ret_std"]
        cur_close    = meta[f"{split}_current_close"]
        future_close = meta[f"{split}_future_close"]
        dates        = meta.get(f"{split}_dates", [])

        all_price, all_dp, all_dt = [], [], []
        with torch.no_grad():
            for xb, yp, yd in loader:
                po, dl = model(xb.to(device))
                all_price.append(po[:, 0, :].cpu().numpy())
                all_dp.append((torch.sigmoid(dl[:, 0]) >= 0.5).int().cpu().numpy())
                all_dt.append(yd[:, asset_idx].int().numpy())

        price_pred = np.concatenate(all_price)
        dir_pred   = np.concatenate(all_dp)
        dir_true   = np.concatenate(all_dt)

        i, res = asset_idx, {}
        series = {"dates": [], "current_price": [],
                  "dir_pred": dir_pred.tolist(), "dir_actual": dir_true.tolist()}
        for j, h in enumerate(FORECAST_HORIZONS):
            lbl    = HORIZON_LABELS[h]
            ret    = price_pred[:, j] * ret_std[i, j] + ret_mean[i, j]
            n      = min(len(ret), len(cur_close))
            pred_p = cur_close[:n, i] * np.exp(ret[:n])
            true_p = future_close[h][:n, i]
            valid  = ~(np.isnan(true_p) | np.isnan(pred_p))
            if valid.sum() < 2:
                res[lbl] = {"MAE": None, "RMSE": None}
            else:
                res[lbl] = {
                    "MAE":  round(float(mean_absolute_error(true_p[valid], pred_p[valid])), 4),
                    "RMSE": round(float(np.sqrt(mean_squared_error(true_p[valid], pred_p[valid]))), 4),
                }
            series[f"pred_{lbl}"]   = [round(float(v), 4) if not np.isnan(v) else None for v in pred_p]
            series[f"actual_{lbl}"] = [round(float(v), 4) if not np.isnan(v) else None for v in true_p]

        n_pts = min(len(price_pred), len(cur_close))
        series["current_price"] = [round(float(v), 4) if not np.isnan(v) else None
                                   for v in cur_close[:n_pts, i]]
        series["dates"] = (dates[:n_pts] if dates else
                           [str(k) for k in range(n_pts)])

        n2 = min(len(dir_pred), len(dir_true))
        res["direction"] = {
            "Accuracy": round(float(accuracy_score(dir_true[:n2], dir_pred[:n2])), 4),
            "F1":       round(float(f1_score(dir_true[:n2], dir_pred[:n2], zero_division=0)), 4),
        }
        return res, series

    def fit_all(self, train_loader, valid_loader, test_loader, meta,
                args, model_dir: Path) -> tuple[dict, dict]:
        price_crit = DirectionalLoss(args.mse_weight, args.dir_weight, args.logit_scale)
        dir_crit   = FocalLoss(alpha=0.25, gamma=2.0)
        results    = {}
        series_all = {}

        for i, asset in enumerate(ASSETS):
            print(f"\n[{i + 1:2d}/{len(ASSETS)}] {ASSET_LABELS[asset]:10s} ...", end="", flush=True)

            model     = build_model(args.model_type, args, n_assets=1).to(DEVICE)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=20, T_mult=2)

            best_val, pat_ctr = float("inf"), 0
            ckpt = model_dir / f"perasset_{args.model_type}_{asset}.pt"

            for epoch in range(1, args.epochs + 1):
                self._step(model, train_loader, price_crit, dir_crit, i, DEVICE, optimizer)
                vl, _, _ = self._step(model, valid_loader, price_crit, dir_crit, i, DEVICE)
                scheduler.step(epoch)
                if vl < best_val:
                    best_val, pat_ctr = vl, 0
                    torch.save(model.state_dict(), ckpt)
                else:
                    pat_ctr += 1
                    if pat_ctr >= args.patience:
                        print(f"  stop@{epoch}(val={best_val:.4f})", end="")
                        break

            model.load_state_dict(torch.load(ckpt, weights_only=True))
            results[asset], series_all[asset] = self._eval_asset(test_loader, meta, model, i, DEVICE)
            r  = results[asset]
            hs = "  ".join(f"{HORIZON_LABELS[h]}:{r[HORIZON_LABELS[h]]['MAE']}"
                           for h in FORECAST_HORIZONS)
            print(f"  {hs}  dir={r['direction']['Accuracy']:.4f}")

        return results, series_all


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def perasset_main():
    """CLI: python -m bist_fx.training.perasset_trainer"""
    parser = argparse.ArgumentParser(description="Per-asset multi-horizon training")
    _add_common_args(parser)
    parser.set_defaults(hidden_size=64, dropout=0.3, lr=5e-4, epochs=120, patience=20)
    args = parser.parse_args()

    data_dir  = Path(args.data_dir)
    model_dir = data_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    n_params = sum(p.numel() for p in build_model(args.model_type, args, n_assets=1).parameters())
    print(f"Device     : {DEVICE}")
    print(f"Model      : PerAsset-{args.model_type.upper()}  ({n_params:,} params × {len(ASSETS)} assets)")
    print(f"Horizons   : {[HORIZON_LABELS[h] for h in FORECAST_HORIZONS]}")

    pipeline = MultiHorizonDataPipeline(data_dir, args.seq_len, args.batch_size)
    train_loader, valid_loader, test_loader, meta = pipeline.prepare()
    print(f"Train: {len(train_loader.dataset)} | Valid: {len(valid_loader.dataset)} | Test: {len(test_loader.dataset)}")

    trainer = PerAssetTrainer()
    results, series_all = trainer.fit_all(train_loader, valid_loader, test_loader, meta, args, model_dir)

    sep = "=" * 80
    print(f"\n{sep}\nTEST RESULTS — PerAsset-{args.model_type.upper()}\n{sep}")
    for asset in ASSETS:
        r  = results[asset]
        hs = "  ".join(f"{HORIZON_LABELS[h]}:MAE={r[HORIZON_LABELS[h]]['MAE']:.2f}"
                       for h in FORECAST_HORIZONS)
        print(f"  {ASSET_LABELS[asset]:10s} | {hs}  | dir={r['direction']['Accuracy']:.4f}")
    print(sep)

    out = data_dir / "processed" / f"perasset_{args.model_type}_results.json"
    out.write_text(json.dumps(results, indent=2))
    series_out = data_dir / "processed" / f"perasset_{args.model_type}_series.json"
    series_out.write_text(json.dumps(series_all, indent=2))
    print(f"\nResults    -> {out}")
    print(f"Series     -> {series_out}")
    print(f"Checkpoints-> {model_dir}/perasset_{args.model_type}_{{asset}}.pt")


if __name__ == "__main__":
    perasset_main()
