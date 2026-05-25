"""Feature column definitions for LSTM and Direction models."""

from __future__ import annotations

from bist_fx.core.assets import ASSETS, ASSETS_WITH_VOLUME

FORECAST_HORIZONS: list[int] = [5, 21, 63, 252]
HORIZON_LABELS: dict[int, str] = {5: "5d", 21: "1m", 63: "3m", 252: "1y"}


def _build_feature_cols() -> list[str]:
    """Build ordered feature column list. Order must match scaler fitting."""
    cols = []
    for asset in ASSETS:
        cols += [f"{asset}_open", f"{asset}_high", f"{asset}_low", f"{asset}_close"]
        if asset in ASSETS_WITH_VOLUME:
            cols.append(f"{asset}_volume")
        cols += [f"{asset}_return_1d"]
        cols += [f"{asset}_ma_5", f"{asset}_ma_10", f"{asset}_ma_20"]
        cols += [f"{asset}_volatility_5", f"{asset}_volatility_10"]
        cols += [f"{asset}_rsi_14", f"{asset}_macd", f"{asset}_macd_signal"]
        cols += [f"{asset}_close_lag_1", f"{asset}_return_lag_1"]
        cols += [f"{asset}_close_lag_2", f"{asset}_return_lag_2"]
        cols += [f"{asset}_close_lag_3", f"{asset}_return_lag_3"]
    return cols


FEATURE_COLS = _build_feature_cols()


def _target_cols(asset: str) -> dict[str, str]:
    """Return target column names for a given asset."""
    cols = {
        "return":     f"{asset}_target_next_return",
        "direction":  f"{asset}_target_next_direction",
        "close":      f"{asset}_close",
        "next_close": f"{asset}_target_next_close",
    }
    for h in FORECAST_HORIZONS:
        cols[f"return_{h}d"]    = f"{asset}_target_return_{h}d"
        cols[f"close_{h}d"]     = f"{asset}_target_close_{h}d"
        cols[f"direction_{h}d"] = f"{asset}_target_direction_{h}d"
    return cols


DIR_FEATURE_COLS: list[str] = [
    "xu100_return_1d",
    "xu100_return_lag_1", "xu100_return_lag_2", "xu100_return_lag_3",
    "xu100_volatility_5", "xu100_volatility_10",
    "xu100_rsi_14",
    "xu100_ma_ratio_5", "xu100_ma_ratio_10", "xu100_ma_ratio_20",
    "xu100_macd_ratio", "xu100_macd_signal_ratio",
    "usdtry_return_1d",
    "eurtry_return_1d",
    "gold_return_1d",
]

DIR_TARGET = "xu100_target_next_direction"
