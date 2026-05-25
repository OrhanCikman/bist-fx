"""Shared metric calculation utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, recall_score,
)


class Metrics:
    """Static helpers for price and direction evaluation metrics."""

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    @staticmethod
    def price(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "MAE":  round(mean_absolute_error(y_true, y_pred), 4),
            "MSE":  round(mean_squared_error(y_true, y_pred), 4),
            "RMSE": round(Metrics.rmse(y_true, y_pred), 4),
        }

    @staticmethod
    def direction(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
            "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
            "F1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        }

    @staticmethod
    def asset_cols(asset: str) -> dict:
        return {
            "close":        f"{asset}_close",
            "ma5":          f"{asset}_ma_5",
            "price_target": f"{asset}_target_next_close",
            "dir_target":   f"{asset}_target_next_direction",
        }
