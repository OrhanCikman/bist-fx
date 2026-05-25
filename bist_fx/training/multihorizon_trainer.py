"""MultiHorizonTrainer — training loop and CLI for multi-horizon models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.features import FEATURE_COLS, FORECAST_HORIZONS, HORIZON_LABELS
from bist_fx.models.multihorizon import (
    MultiHorizonDataPipeline, MultiHorizonLSTM, MultiHorizonGRU,
    MultiHorizonRNN, N_HORIZONS,
)
from bist_fx.models.losses import DirectionalLoss, FocalLoss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_TYPES = ["lstm", "gru", "rnn"]


# ---------------------------------------------------------------------------
# Shared utility — also imported by perasset_trainer
# ---------------------------------------------------------------------------

def horizon_price_loss(criterion, price_out: torch.Tensor,
                       y_ret: torch.Tensor) -> torch.Tensor:
    """Compute price loss per horizon, skipping horizons whose targets are all NaN.

    Args:
        criterion: Loss function (e.g. DirectionalLoss).
        price_out: Model predictions  (B, n_assets, N_HORIZONS).
        y_ret:     Normalised targets  (B, n_assets, N_HORIZONS).
    """
    total = torch.tensor(0.0, device=price_out.device)
    count = 0
    for j in range(N_HORIZONS):
        pred_h = price_out[:, :, j]
        tgt_h  = y_ret[:, :, j]
        valid  = ~torch.isnan(tgt_h).any(dim=-1)
        if valid.any():
            total = total + criterion(pred_h[valid], tgt_h[valid])
            count += 1
    return total / max(count, 1)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(model_type: str, args, n_assets: int = len(ASSETS)) -> nn.Module:
    common = dict(input_size=len(FEATURE_COLS), n_assets=n_assets,
                  num_layers=args.num_layers, dropout=args.dropout)
    if model_type == "lstm":
        return MultiHorizonLSTM(**common, hidden_size=args.hidden_size)
    if model_type == "gru":
        return MultiHorizonGRU(**common,  hidden_size=args.hidden_size)
    if model_type == "rnn":
        return MultiHorizonRNN(**common,  hidden_size=args.hidden_size)
    raise ValueError(f"Unknown model type '{model_type}'. Choose: {MODEL_TYPES}")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class MultiHorizonTrainer:
    """Training loop with early stopping for MultiHorizonLSTM / GRU / Transformer."""

    def __init__(self, model, optimizer, scheduler, price_criterion,
                 dir_criterion, device, price_weight=1.0, dir_weight=0.5):
        self.model           = model
        self.optimizer       = optimizer
        self.scheduler       = scheduler
        self.price_criterion = price_criterion
        self.dir_criterion   = dir_criterion
        self.device          = device
        self.price_weight    = price_weight
        self.dir_weight      = dir_weight

    def _combined_loss(self, price_out, dir_logits, y_ret, y_dir):
        lp = horizon_price_loss(self.price_criterion, price_out, y_ret)
        ld = self.dir_criterion(dir_logits, y_dir)
        return self.price_weight * lp + self.dir_weight * ld, lp, ld

    def train_one_epoch(self, loader) -> dict:
        self.model.train()
        total = p_t = d_t = 0.0
        n = 0
        for xb, yp, yd in loader:
            xb, yp, yd = xb.to(self.device), yp.to(self.device), yd.to(self.device)
            self.optimizer.zero_grad()
            po, dl = self.model(xb)
            loss, lp, ld = self._combined_loss(po, dl, yp, yd)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total += loss.item(); p_t += lp.item(); d_t += ld.item()
            n += 1
        return {"loss": total / n, "price_loss": p_t / n, "dir_loss": d_t / n}

    @torch.no_grad()
    def _val_loss(self, loader) -> float:
        self.model.eval()
        total, n = 0.0, 0
        for xb, yp, yd in loader:
            xb, yp, yd = xb.to(self.device), yp.to(self.device), yd.to(self.device)
            po, dl = self.model(xb)
            loss, _, _ = self._combined_loss(po, dl, yp, yd)
            total += loss.item(); n += 1
        return total / max(n, 1)

    @torch.no_grad()
    def evaluate(self, loader, meta: dict, split: str = "test") -> dict:
        self.model.eval()
        ret_mean, ret_std = meta["ret_mean"], meta["ret_std"]
        cur_close    = meta[f"{split}_current_close"]
        future_close = meta[f"{split}_future_close"]

        all_price, all_dp, all_dt = [], [], []
        for xb, yp, yd in loader:
            po, dl = self.model(xb.to(self.device))
            all_price.append(po.cpu().numpy())
            all_dp.append((torch.sigmoid(dl) >= 0.5).int().cpu().numpy())
            all_dt.append(yd.int().numpy())

        price_pred = np.concatenate(all_price)   # (N, n_a, 4)
        dir_pred   = np.concatenate(all_dp)      # (N, n_a)
        dir_true   = np.concatenate(all_dt)

        results = {}
        for i, asset in enumerate(ASSETS):
            res = {}
            for j, h in enumerate(FORECAST_HORIZONS):
                lbl    = HORIZON_LABELS[h]
                ret    = price_pred[:, i, j] * ret_std[i, j] + ret_mean[i, j]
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
            n2  = min(len(dir_pred), len(dir_true))
            res["direction"] = {
                "Accuracy": round(float(accuracy_score(dir_true[:n2, i], dir_pred[:n2, i])), 4),
                "F1":       round(float(f1_score(dir_true[:n2, i], dir_pred[:n2, i], zero_division=0)), 4),
            }
            results[asset] = res
        return results

    def fit(self, train_loader, valid_loader, meta, epochs, patience,
            model_dir: Path, stem: str = "best_multihorizon") -> list[dict]:
        best_val, pat_ctr = float("inf"), 0
        ckpt    = model_dir / f"{stem}.pt"
        history = []
        print(f"\nTraining ({len(train_loader)} batches/epoch) ...")
        for epoch in range(1, epochs + 1):
            tr  = self.train_one_epoch(train_loader)
            vl  = self._val_loss(valid_loader)
            self.scheduler.step(epoch)
            history.append({"epoch": epoch, "train_loss": tr["loss"], "val_loss": vl})
            if epoch % 5 == 0 or epoch == 1:
                lr = self.optimizer.param_groups[0]["lr"]
                print(f"  Epoch {epoch:3d} | train={tr['loss']:.4f} | val={vl:.4f} | lr={lr:.1e}")
            if vl < best_val:
                best_val, pat_ctr = vl, 0
                torch.save(self.model.state_dict(), ckpt)
            else:
                pat_ctr += 1
                if pat_ctr >= patience:
                    print(f"  Early stopping at epoch {epoch}"); break
        return history


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_common_args(parser):
    parser.add_argument("--data-dir",    default="data")
    parser.add_argument("--model-type",  choices=MODEL_TYPES, default="lstm")
    parser.add_argument("--seq-len",     type=int,   default=20)
    parser.add_argument("--hidden-size", type=int,   default=128)
    parser.add_argument("--num-layers",  type=int,   default=2)
    parser.add_argument("--dropout",     type=float, default=0.2)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--batch-size",  type=int,   default=64)
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--patience",    type=int,   default=15)
    parser.add_argument("--nhead",       type=int,   default=4)
    # NOT: MSE-tembelliği tespit edildikten sonra default 0.0'a alındı.
    # Hocanın talimatı (windsurf.md G3) ve test_rapor.txt Deney 1 sonucu.
    parser.add_argument("--mse-weight",  type=float, default=0.0)
    parser.add_argument("--dir-weight",  type=float, default=1.0)
    parser.add_argument("--logit-scale", type=float, default=5.0)


def multihorizon_main():
    """CLI: python -m bist_fx.training.multihorizon_trainer"""
    parser = argparse.ArgumentParser(description="Multi-horizon model training")
    _add_common_args(parser)
    args = parser.parse_args()

    data_dir  = Path(args.data_dir)
    model_dir = data_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device     : {DEVICE}")
    print(f"Model      : MultiHorizon-{args.model_type.upper()}")
    print(f"Horizons   : {[HORIZON_LABELS[h] for h in FORECAST_HORIZONS]}")

    pipeline = MultiHorizonDataPipeline(data_dir, args.seq_len, args.batch_size)
    train_loader, valid_loader, test_loader, meta = pipeline.prepare()
    print(f"Train: {len(train_loader.dataset)} | Valid: {len(valid_loader.dataset)} | Test: {len(test_loader.dataset)}")

    model     = build_model(args.model_type, args).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)
    print(f"Params     : {sum(p.numel() for p in model.parameters()):,}")

    stem    = f"best_multihorizon_{args.model_type}"
    trainer = MultiHorizonTrainer(
        model, optimizer, scheduler,
        price_criterion=DirectionalLoss(args.mse_weight, args.dir_weight, args.logit_scale),
        dir_criterion=FocalLoss(alpha=0.25, gamma=2.0),
        device=DEVICE,
    )
    history = trainer.fit(train_loader, valid_loader, meta,
                          args.epochs, args.patience, model_dir, stem)

    pd.DataFrame(history).to_csv(
        data_dir / "processed" / f"history_{stem}.csv", index=False)

    model.load_state_dict(torch.load(model_dir / f"{stem}.pt", weights_only=True))
    results = trainer.evaluate(test_loader, meta, split="test")

    sep = "=" * 80
    print(f"\n{sep}\nTEST RESULTS — MultiHorizon-{args.model_type.upper()}\n{sep}")
    for asset in ASSETS:
        r  = results[asset]
        hs = "  ".join(f"{HORIZON_LABELS[h]}:{r[HORIZON_LABELS[h]]['MAE']:.2f}"
                       for h in FORECAST_HORIZONS)
        print(f"  {ASSET_LABELS[asset]:10s} | {hs}  | dir={r['direction']['Accuracy']:.4f}")
    print(sep)

    out = data_dir / "processed" / f"{stem}_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults -> {out}")


if __name__ == "__main__":
    multihorizon_main()
