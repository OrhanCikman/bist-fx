"""Technical indicator and target computation for each asset."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bist_fx.core.assets import ASSETS


def _asset_indicator_cols(df: pd.DataFrame, prefix: str) -> dict:
    """Compute all technical indicators and targets for one asset; return as dict."""
    close_col = f"{prefix}_close"
    cols: dict = {}

    ret = np.log(df[close_col] / df[close_col].shift(1))
    cols[f"{prefix}_return_1d"] = ret

    for window in (5, 10, 20):
        cols[f"{prefix}_ma_{window}"] = df[close_col].rolling(window=window).mean()

    for window in (5, 10):
        cols[f"{prefix}_volatility_{window}"] = ret.rolling(window=window).std()

    delta    = df[close_col].diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    cols[f"{prefix}_rsi_14"] = 100 - (100 / (1 + rs))

    ema_12 = df[close_col].ewm(span=12, adjust=False).mean()
    ema_26 = df[close_col].ewm(span=26, adjust=False).mean()
    macd   = ema_12 - ema_26
    cols[f"{prefix}_macd"]        = macd
    cols[f"{prefix}_macd_signal"] = macd.ewm(span=9, adjust=False).mean()

    for lag in (1, 2, 3):
        cols[f"{prefix}_close_lag_{lag}"]  = df[close_col].shift(lag)
        cols[f"{prefix}_return_lag_{lag}"] = ret.shift(lag)

    next_close = df[close_col].shift(-1)
    cols[f"{prefix}_target_next_close"]     = next_close
    cols[f"{prefix}_target_next_direction"] = (next_close > df[close_col]).astype("int64")
    cols[f"{prefix}_target_next_return"]    = np.log(next_close / df[close_col])

    for h in (5, 21, 63, 252):
        future_close = df[close_col].shift(-h)
        cols[f"{prefix}_target_return_{h}d"]    = np.log(future_close / df[close_col])
        cols[f"{prefix}_target_close_{h}d"]     = future_close
        cols[f"{prefix}_target_direction_{h}d"] = (future_close > df[close_col]).astype("int64")

    return cols


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply technical indicators to all assets."""
    base = df.copy()
    all_new: dict = {}
    for asset in ASSETS:
        all_new.update(_asset_indicator_cols(base, asset))
    return pd.concat([base, pd.DataFrame(all_new, index=base.index)], axis=1)
