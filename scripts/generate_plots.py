"""Mevcut perasset model serilerinden güncel plotlar üretir.

Çıktılar (data/plots/ altında):
  price_comparison.png      — Actual vs LSTM vs GRU per asset (5d horizon)
  metrics_bar.png           — LSTM / GRU / RNN / Naive / MA-5 MAE & Direction Acc
  training_history.png      — MultiHorizon LSTM eğitim eğrisi

Çalıştırma:
    python -m scripts.generate_plots
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.config import PROC_DIR, PLOT_DIR

PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_series(model: str) -> dict | None:
    p = PROC_DIR / f"perasset_{model}_series.json"
    if not p.exists():
        print(f"  [SKIP] {p.name} bulunamadı")
        return None
    return json.loads(p.read_text())


def _load_results(model: str) -> dict | None:
    p = PROC_DIR / f"perasset_{model}_results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


# ---------------------------------------------------------------------------
# 1) Price comparison: Actual vs LSTM vs GRU  (5d horizon)
# ---------------------------------------------------------------------------

def plot_price_comparison() -> None:
    lstm_s = _load_series("lstm")
    gru_s  = _load_series("gru")
    rnn_s  = _load_series("rnn")

    if lstm_s is None:
        print("[price_comparison] perasset_lstm_series.json yok, atlandı.")
        return

    ncols = 4
    nrows = (len(ASSETS) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(22, 4 * nrows))
    axes = axes.flatten()

    for idx, asset in enumerate(ASSETS):
        ax = axes[idx]
        s  = lstm_s.get(asset, {})
        if not s or not s.get("dates"):
            ax.set_visible(False)
            continue

        dates   = pd.to_datetime(s["dates"])
        actual  = np.array(s["actual_5d"], dtype=float)
        pred_l  = np.array(s["pred_5d"],   dtype=float)

        ax.plot(dates, actual, label="Actual", color="#1A237E", linewidth=1.2)
        ax.plot(dates, pred_l, label="LSTM",   color="#E53935", linewidth=0.9,
                linestyle="--", alpha=0.85)

        if gru_s and asset in gru_s:
            pred_g = np.array(gru_s[asset]["pred_5d"], dtype=float)
            n = min(len(dates), len(pred_g))
            ax.plot(dates[:n], pred_g[:n], label="GRU", color="#FF6F00",
                    linewidth=0.9, linestyle=":", alpha=0.80)

        ax.set_title(ASSET_LABELS[asset], fontsize=10, fontweight="bold")
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))

    for idx in range(len(ASSETS), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Price Prediction (5d) — Actual vs LSTM vs GRU  [Test Set]",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = PLOT_DIR / "price_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Kaydedildi -> {out}")


# ---------------------------------------------------------------------------
# 2) Metrics bar: MAE ve Direction Accuracy karşılaştırması
# ---------------------------------------------------------------------------

def _extract_metrics(results: dict | None, horizon: str = "5d") -> dict[str, dict]:
    if results is None:
        return {}
    out = {}
    for asset in ASSETS:
        r = results.get(asset, {})
        h = r.get(horizon, {})
        out[asset] = {
            "mae": h.get("MAE") or h.get("mae") or 0.0,
            "dir": (r.get("direction", {}).get("Accuracy")
                    or h.get("dir_acc") or 0.0),
        }
    return out


def _extract_baseline(csv_path: Path, model_name: str) -> dict[str, dict]:
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    sub = df[df["model"] == model_name]
    out = {}
    for _, row in sub.iterrows():
        label = row.get("asset", "")
        asset = next((k for k, v in ASSET_LABELS.items() if v == label), None)
        if asset:
            out[asset] = {
                "mae": float(row.get("price_MAE", 0)),
                "dir": float(row.get("dir_Accuracy", 0)),
            }
    return out


def plot_metrics_bar() -> None:
    baseline_csv = PROC_DIR / "baseline_results.csv"

    model_data = {
        "LSTM": _extract_metrics(_load_results("lstm")),
        "GRU":  _extract_metrics(_load_results("gru")),
        "RNN":  _extract_metrics(_load_results("rnn")),
        "Naive": _extract_baseline(baseline_csv, "Naive"),
        "MA-5":  _extract_baseline(baseline_csv, "MA-5"),
    }
    model_data = {k: v for k, v in model_data.items() if v}

    labels   = [ASSET_LABELS[a] for a in ASSETS]
    x        = np.arange(len(ASSETS))
    n_models = len(model_data)
    width    = 0.8 / n_models
    offsets  = np.linspace(-(n_models - 1) / 2, (n_models - 1) / 2, n_models) * width

    fig, axes = plt.subplots(2, 1, figsize=(20, 10))
    colors = ["#1565C0", "#E53935", "#43A047", "#757575", "#FF8F00"]

    for ci, (mname, mdata) in enumerate(model_data.items()):
        mae_vals = [mdata.get(a, {}).get("mae", 0) for a in ASSETS]
        dir_vals = [mdata.get(a, {}).get("dir", 0) for a in ASSETS]
        axes[0].bar(x + offsets[ci], mae_vals, width, label=mname, color=colors[ci], alpha=0.85)
        axes[1].bar(x + offsets[ci], dir_vals, width, label=mname, color=colors[ci], alpha=0.85)

    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Random (50%)")

    for ax, title in zip(axes, ["Price MAE — 5d Horizon (lower=better)",
                                  "Direction Accuracy — 5d Horizon (higher=better)"]):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    out = PLOT_DIR / "metrics_bar.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Kaydedildi -> {out}")


# ---------------------------------------------------------------------------
# 3) Training history
# ---------------------------------------------------------------------------

def plot_training_history() -> None:
    hist_path = PROC_DIR / "training_history_lstm_multihorizon.csv"
    if not hist_path.exists():
        hist_path = PROC_DIR / "training_history.csv"
    if not hist_path.exists():
        print("[training_history] CSV bulunamadı, atlandı.")
        return

    hist = pd.read_csv(hist_path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(hist["epoch"], hist["train_loss"], label="Train Loss", color="#2196F3", linewidth=2)
    axes[0].plot(hist["epoch"], hist["val_loss"],   label="Val Loss",   color="#E91E63", linewidth=2)
    axes[0].set_title("Train vs Validation Loss — MultiHorizon LSTM")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if "gap" in hist.columns:
        axes[1].plot(hist["epoch"], hist["gap"], color="#FF9800", linewidth=2)
        axes[1].axhline(y=5.0, color="red", linestyle="--", alpha=0.5, label="Overfit threshold")
        axes[1].set_title("Overfitting Gap (val_loss / train_loss)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Gap")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        fig.delaxes(axes[1])

    fig.tight_layout()
    out = PLOT_DIR / "training_history.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Kaydedildi -> {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Plot üretimi başlıyor ===\n")
    print("[1/3] price_comparison.png ...")
    plot_price_comparison()
    print("[2/3] metrics_bar.png ...")
    plot_metrics_bar()
    print("[3/3] training_history.png ...")
    plot_training_history()
    print("\nTamamlandı.")


if __name__ == "__main__":
    main()
