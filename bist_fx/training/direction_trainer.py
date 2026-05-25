"""DirectionTrainer — training loop for DirectionLSTM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef,
    precision_score, recall_score,
)

from bist_fx.core.features import DIR_FEATURE_COLS
from bist_fx.models.direction       import DirectionLSTM, DirectionDataPipeline
from bist_fx.models.gru             import GRUClassifier
from bist_fx.models.tcn             import TCNClassifier
from bist_fx.models.transformer_clf import TransformerClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DirectionTrainer:
    """Training loop with threshold search and checkpointing for DirectionLSTM.

    Args:
        model: DirectionLSTM instance.
        optimizer: PyTorch optimizer.
        scheduler: LR scheduler.
        criterion: Loss function.
        device: Torch device.
        log_path: Path for epoch log file.
    """

    def __init__(self, model, optimizer, scheduler, criterion, device, log_path):
        self.model     = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.device    = device
        self.log_path  = log_path

    @torch.no_grad()
    def _compute_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        total, nb = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(self.device), yb.to(self.device)
            total += self.criterion(self.model(xb), yb).item()
            nb += 1
        return total / nb if nb > 0 else 0.0

    def _find_best_threshold(self, loader, lo=0.10, hi=0.90):
        self.model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for xb, yb in loader:
                all_logits.append(self.model(xb.to(self.device)).cpu())
                all_labels.append(yb)
        logits = torch.cat(all_logits).numpy()
        labels = torch.cat(all_labels).int().numpy()
        probs  = 1.0 / (1.0 + np.exp(-logits))

        best_thr, best_f1 = 0.5, 0.0
        for thr in np.arange(lo, hi, 0.01):
            preds = (probs >= thr).astype(int)
            f1    = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1  = f1
                best_thr = thr
        return best_thr, best_f1

    @torch.no_grad()
    def _evaluate(self, loader, threshold=0.5):
        self.model.eval()
        all_preds, all_labels = [], []
        for xb, yb in loader:
            logits = self.model(xb.to(self.device))
            preds  = (torch.sigmoid(logits) >= threshold).int().cpu()
            all_preds.append(preds)
            all_labels.append(yb.int())
        preds  = torch.cat(all_preds).numpy()
        labels = torch.cat(all_labels).numpy()
        return {
            "Accuracy":  round(float(accuracy_score(labels, preds)), 4),
            "Precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
            "Recall":    round(float(recall_score(labels, preds, zero_division=0)), 4),
            "F1":        round(float(f1_score(labels, preds, zero_division=0)), 4),
            "MCC":       round(float(matthews_corrcoef(labels, preds)), 4),
        }

    def fit(self, train_loader, valid_loader, test_loader, y_train,
            epochs, patience, model_dir, args, cuda_info, checkpoint_stem="best_direction"):
        """Full training loop with early stopping and threshold tuning."""
        best_val_mcc     = -1.0
        patience_counter = 0
        best_path        = model_dir / f"{checkpoint_stem}.pt"
        train_ds         = train_loader.dataset

        print(f"\nTraining direction-only LSTM ...")

        with open(self.log_path, "w", encoding="utf-8") as log_f:
            log_f.write("Direction-Only LSTM Training Log\n")
            log_f.write(f"Device : {cuda_info}\n")
            log_f.write(f"Params : seq_len={args.seq_len}, hidden={args.hidden_size}, "
                        f"layers={args.num_layers}, dropout={args.dropout}, "
                        f"lr={args.lr}, batch={args.batch_size}, epochs={args.epochs}, "
                        f"patience={args.patience}, noise_std={args.noise_std}\n")
            log_f.write(f"Train={len(train_ds)} | Valid={len(valid_loader.dataset)} | "
                        f"Test={len(test_loader.dataset)} | up-ratio={y_train.mean():.4f}\n")
            log_f.write("-" * 110 + "\n")
            log_f.write(
                f"{'Epoch':>6}  {'TrainLoss':>10}  {'ValLoss':>10}  "
                f"{'tAcc':>7}  {'tF1':>7}  {'tMCC':>7}  "
                f"{'vAcc':>7}  {'vF1':>7}  {'vPrec':>7}  {'vRec':>7}  {'vMCC':>7}  "
                f"{'Gap':>7}  {'LR':>10}  {'Note'}\n"
            )
            log_f.write("-" * 110 + "\n")
            log_f.flush()

            for epoch in range(1, epochs + 1):
                self.model.train()
                train_ds.training_mode = True
                total_loss, nb = 0.0, 0
                for xb, yb in train_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    self.optimizer.zero_grad()
                    loss = self.criterion(self.model(xb), yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    total_loss += loss.item()
                    nb += 1

                current_lr = self.optimizer.param_groups[0]["lr"]
                train_ds.training_mode = False
                train_result = self._evaluate(train_loader)
                val_result   = self._evaluate(valid_loader)
                val_loss     = self._compute_loss(valid_loader)
                train_ds.training_mode = True

                train_loss = total_loss / nb
                gap        = train_result["Accuracy"] - val_result["Accuracy"]

                note = ""
                if val_result["MCC"] > best_val_mcc:
                    best_val_mcc     = val_result["MCC"]
                    patience_counter = 0
                    torch.save(self.model.state_dict(), best_path)
                    note = "best"
                else:
                    patience_counter += 1
                    note = f"patience={patience_counter}/{patience}"

                log_f.write(
                    f"{epoch:>6}  {train_loss:>10.5f}  {val_loss:>10.5f}  "
                    f"{train_result['Accuracy']:>7.4f}  {train_result['F1']:>7.4f}  {train_result['MCC']:>7.4f}  "
                    f"{val_result['Accuracy']:>7.4f}  {val_result['F1']:>7.4f}  "
                    f"{val_result['Precision']:>7.4f}  {val_result['Recall']:>7.4f}  {val_result['MCC']:>7.4f}  "
                    f"{gap:>7.4f}  {current_lr:>10.6f}  {note}\n"
                )
                self.scheduler.step(val_result["MCC"])
                log_f.flush()

                if patience_counter >= patience:
                    msg = f"  Early stopping at epoch {epoch}"
                    print(msg)
                    log_f.write(msg + "\n")
                    log_f.flush()
                    break

                if gap > 0.15 and epoch > 30:
                    msg = f"  Overfitting detected (gap={gap:.4f}), stopping."
                    print(msg)
                    log_f.write(msg + "\n")
                    log_f.flush()
                    break

        self.model.load_state_dict(torch.load(best_path, weights_only=True))
        best_thr, best_thr_f1 = self._find_best_threshold(valid_loader, lo=0.10, hi=0.90)
        return (self._evaluate(test_loader, threshold=0.5),
                self._evaluate(test_loader, threshold=best_thr),
                best_thr, best_thr_f1)



MODEL_TYPES = ["lstm", "gru", "tcn", "transformer"]


def _build_model(model_type: str, input_size: int, args) -> nn.Module:
    """Instantiate the requested model architecture."""
    if model_type == "lstm":
        return DirectionLSTM(input_size, args.hidden_size, args.num_layers, args.dropout)
    if model_type == "gru":
        return GRUClassifier(input_size, args.hidden_size, args.num_layers, args.dropout)
    if model_type == "tcn":
        return TCNClassifier(
            input_size,
            num_channels=args.hidden_size,
            kernel_size=args.kernel_size,
            num_blocks=args.num_layers,
            dropout=args.dropout,
        )
    if model_type == "transformer":
        return TransformerClassifier(
            input_size,
            d_model=args.hidden_size,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    raise ValueError(f"Unknown model type '{model_type}'. Choose from {MODEL_TYPES}.")


def main():
    """CLI entry point for direction training."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",    default="data")
    parser.add_argument("--model-type",  choices=MODEL_TYPES, default="lstm",
                        help="Model architecture to train")
    parser.add_argument("--seq-len",     type=int,   default=20)
    parser.add_argument("--hidden-size", type=int,   default=64,
                        help="LSTM/GRU hidden dim | TCN channels | Transformer d_model")
    parser.add_argument("--num-layers",  type=int,   default=1,
                        help="LSTM/GRU/Transformer layers | TCN blocks")
    parser.add_argument("--dropout",     type=float, default=0.4)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--batch-size",  type=int,   default=64)
    parser.add_argument("--epochs",      type=int,   default=150)
    parser.add_argument("--patience",    type=int,   default=15)
    parser.add_argument("--noise-std",   type=float, default=0.05)
    parser.add_argument("--nhead",       type=int,   default=4,
                        help="Transformer only: number of attention heads")
    parser.add_argument("--kernel-size", type=int,   default=3,
                        help="TCN only: convolution kernel size")
    args = parser.parse_args()

    data_dir  = Path(args.data_dir)
    model_dir = data_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    pipeline = DirectionDataPipeline(data_dir, args.seq_len, args.batch_size, noise_std=args.noise_std)
    train_loader, valid_loader, test_loader, y_train = pipeline.prepare()

    cuda_info = f"cuda ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else "cpu"
    print(f"Device      : {cuda_info}")
    print(f"Model type  : {args.model_type}")
    print(f"Train: {len(train_loader.dataset)} | Valid: {len(valid_loader.dataset)} | Test: {len(test_loader.dataset)}")
    print(f"Train up-ratio: {y_train.mean():.4f}")
    print(f"Epoch logs -> {data_dir / 'direction_training_log.txt'}")

    model = _build_model(args.model_type, len(DIR_FEATURE_COLS), args).to(DEVICE)

    nn.init.zeros_(model.classifier[-1].bias)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=8, min_lr=1e-6
    )
    criterion = nn.BCEWithLogitsLoss()

    checkpoint_stem = f"best_direction_{args.model_type}"
    log_path        = data_dir / f"direction_training_log_{args.model_type}.txt"
    print(f"Checkpoint  -> {model_dir / checkpoint_stem}.pt")
    print(f"Log         -> {log_path}")

    trainer = DirectionTrainer(
        model, optimizer, scheduler, criterion, DEVICE,
        log_path=log_path,
    )
    test_default, test_tuned, best_thr, best_thr_f1 = trainer.fit(
        train_loader, valid_loader, test_loader, y_train,
        args.epochs, args.patience, model_dir, args, cuda_info,
        checkpoint_stem=checkpoint_stem,
    )

    print(f"\n  Best threshold: {best_thr:.2f} (val F1={best_thr_f1:.4f})")
    sep = "=" * 70
    print(f"\n{sep}")
    print("DIRECTION-ONLY LSTM TEST RESULTS")
    print(sep)
    print(f"  Default (0.50) -> Acc={test_default['Accuracy']:.4f}  "
          f"Prec={test_default['Precision']:.4f}  "
          f"Rec={test_default['Recall']:.4f}  F1={test_default['F1']:.4f}")
    print(f"  Tuned   ({best_thr:.2f}) -> Acc={test_tuned['Accuracy']:.4f}  "
          f"Prec={test_tuned['Precision']:.4f}  "
          f"Rec={test_tuned['Recall']:.4f}  F1={test_tuned['F1']:.4f}")
    print(sep)

    log_path = data_dir / "direction_training_log.txt"
    with open(log_path, "a", encoding="utf-8") as log_f:
        log_f.write("\n" + sep + "\n")
        log_f.write("TEST RESULTS\n")
        log_f.write(sep + "\n")
        log_f.write(f"  Best threshold : {best_thr:.2f} (val F1={best_thr_f1:.4f})\n")
        log_f.write(f"  Default (0.50) -> Acc={test_default['Accuracy']:.4f}  "
                    f"Prec={test_default['Precision']:.4f}  "
                    f"Rec={test_default['Recall']:.4f}  F1={test_default['F1']:.4f}\n")
        log_f.write(f"  Tuned   ({best_thr:.2f}) -> Acc={test_tuned['Accuracy']:.4f}  "
                    f"Prec={test_tuned['Precision']:.4f}  "
                    f"Rec={test_tuned['Recall']:.4f}  F1={test_tuned['F1']:.4f}\n")
        log_f.write(sep + "\n")

    results = {
        "model_type":        args.model_type,
        "direction_default": test_default,
        "direction_tuned":   test_tuned,
        "threshold":         best_thr,
    }
    results_path = data_dir / "processed" / f"direction_results_{args.model_type}.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved -> {results_path}")
    print(f"Model saved   -> {model_dir / checkpoint_stem}.pt")
