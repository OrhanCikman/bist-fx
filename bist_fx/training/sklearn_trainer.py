"""SklearnPerAssetTrainer — fits one SklearnHorizonModel per asset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader

from bist_fx.core.assets import ASSETS, ASSET_LABELS
from bist_fx.core.features import FORECAST_HORIZONS, HORIZON_LABELS
from bist_fx.models.multihorizon import MultiHorizonDataPipeline
from bist_fx.models.sklearn_horizon import SklearnHorizonModel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_arrays(loader: DataLoader):
    """Collect all batches from a loader into numpy arrays.

    Returns:
        X_seq  (N, T, F),  y_ret  (N, n_assets, N_HORIZONS),  y_dir  (N, n_assets)
    """
    xs, yrs, yds = [], [], []
    for xb, yp, yd in loader:
        xs.append(xb.numpy())
        yrs.append(yp.numpy())
        yds.append(yd.numpy())
    return np.concatenate(xs), np.concatenate(yrs), np.concatenate(yds)


def _eval_asset(ret_pred: np.ndarray, dir_prob: np.ndarray,
                dir_true: np.ndarray, meta: dict,
                asset_idx: int, split: str = "test") -> dict:
    """Compute per-horizon MAE/RMSE and direction accuracy for one asset."""
    ret_mean     = meta["ret_mean"]
    ret_std      = meta["ret_std"]
    cur_close    = meta[f"{split}_current_close"]
    future_close = meta[f"{split}_future_close"]
    i            = asset_idx

    res = {}
    for j, h in enumerate(FORECAST_HORIZONS):
        lbl    = HORIZON_LABELS[h]
        ret    = ret_pred[:, j] * ret_std[i, j] + ret_mean[i, j]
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

    dir_pred = (dir_prob >= 0.5).astype(int)
    n2 = min(len(dir_pred), len(dir_true))
    res["direction"] = {
        "Accuracy": round(float(accuracy_score(dir_true[:n2], dir_pred[:n2])), 4),
        "F1":       round(float(f1_score(dir_true[:n2], dir_pred[:n2], zero_division=0)), 4),
    }
    return res


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class SklearnPerAssetTrainer:
    """Trains one SklearnHorizonModel per asset using time-series features.

    All 277 features are used; sequence (T, F) is converted to a flat
    feature vector via statistical transforms before fitting.
    """

    def fit_all(
        self,
        train_loader: DataLoader,
        test_loader: DataLoader,
        meta: dict,
    ) -> dict:
        """Train one model per asset; evaluate on test set.

        Returns:
            dict mapping asset → per-horizon results.
        """
        print("\nCollecting training data ...")
        X_tr, yr_tr, yd_tr = _collect_arrays(train_loader)
        X_te, yr_te, yd_te = _collect_arrays(test_loader)
        print(f"  Train sequences : {X_tr.shape}  ->  features: {X_tr.shape[1]*X_tr.shape[2]*5}")

        results = {}
        for i, asset in enumerate(ASSETS):
            label = ASSET_LABELS[asset]
            print(f"[{i + 1:2d}/{len(ASSETS)}] {label:10s} ...", end="", flush=True)

            model = SklearnHorizonModel()
            model.fit(X_tr, yr_tr[:, i, :], yd_tr[:, i])

            ret_pred, dir_prob = model.predict(X_te)
            results[asset] = _eval_asset(
                ret_pred, dir_prob, yd_te[:, i].astype(int), meta, i)

            r  = results[asset]
            hs = "  ".join(f"{HORIZON_LABELS[h]}:{r[HORIZON_LABELS[h]]['MAE']}"
                           for h in FORECAST_HORIZONS)
            print(f"  {hs}  dir={r['direction']['Accuracy']:.4f}")

        return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def sklearn_main():
    """CLI: python -m bist_fx.training.sklearn_trainer"""
    parser = argparse.ArgumentParser(description="Per-asset sklearn multi-horizon training")
    parser.add_argument("--data-dir",   default="data")
    parser.add_argument("--seq-len",    type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    data_dir  = Path(args.data_dir)
    model_dir = data_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model      : SklearnHorizonModel (Ridge + LogisticRegression)")
    print(f"Horizons   : {[HORIZON_LABELS[h] for h in FORECAST_HORIZONS]}")

    pipeline = MultiHorizonDataPipeline(data_dir, args.seq_len, args.batch_size)
    train_loader, _, test_loader, meta = pipeline.prepare()
    print(f"Train: {len(train_loader.dataset)} | Test: {len(test_loader.dataset)}")

    trainer = SklearnPerAssetTrainer()
    results = trainer.fit_all(train_loader, test_loader, meta)

    sep = "=" * 80
    print(f"\n{sep}\nTEST RESULTS — SklearnHorizonModel (HGB PerAsset)\n{sep}")
    for asset in ASSETS:
        r  = results[asset]
        hs = "  ".join(f"{HORIZON_LABELS[h]}:MAE={r[HORIZON_LABELS[h]]['MAE']:.2f}"
                       for h in FORECAST_HORIZONS)
        print(f"  {ASSET_LABELS[asset]:10s} | {hs}  | dir={r['direction']['Accuracy']:.4f}")
    print(sep)

    out = data_dir / "processed" / "sklearn_horizon_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults -> {out}")


if __name__ == "__main__":
    sklearn_main()
