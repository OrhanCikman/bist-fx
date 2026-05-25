"""Multi-horizon dataset, data pipeline, and model architectures.

Horizons: 5d · 1m (21d) · 3m (63d) · 1y (252d)
Forward signature for all models:
    (B, T, F) → price_out (B, n_assets, N_HORIZONS),  dir_logits (B, n_assets)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from bist_fx.core.assets import ASSETS
from bist_fx.core.features import FEATURE_COLS, FORECAST_HORIZONS, HORIZON_LABELS, _target_cols
from bist_fx.models.attention import Attention

N_HORIZONS: int = len(FORECAST_HORIZONS)  # 4


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MultiHorizonDataset(Dataset):
    """Sliding-window dataset yielding (x, y_ret, y_dir) per step.

    Args:
        X:       Scaled feature matrix  (N, n_features).
        y_ret:   Normalised returns      (N, n_assets, N_HORIZONS).
        y_dir:   Direction labels        (N, n_assets).
        seq_len: Window length.
    """

    def __init__(self, X: np.ndarray, y_ret: np.ndarray,
                 y_dir: np.ndarray, seq_len: int):
        self.X       = torch.tensor(X,     dtype=torch.float32)
        self.y_ret   = torch.tensor(y_ret, dtype=torch.float32)
        self.y_dir   = torch.tensor(y_dir, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.X) - self.seq_len

    def __getitem__(self, idx: int):
        return (
            self.X[idx : idx + self.seq_len],
            self.y_ret[idx + self.seq_len],
            self.y_dir[idx + self.seq_len],
        )


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------

class MultiHorizonDataPipeline:
    """Loads processed CSVs, computes multi-horizon targets, scales features,
    and returns (train_loader, valid_loader, test_loader, meta).

    Only the 5-day horizon is required to be non-NaN; longer horizons may be
    missing at the tail of short validation/test splits and are masked in loss.

    Args:
        data_dir:   Root data directory containing ``processed/`` sub-folder.
        seq_len:    Sequence window length.
        batch_size: DataLoader batch size.
    """

    def __init__(self, data_dir: Path, seq_len: int, batch_size: int):
        self.data_dir   = Path(data_dir)
        self.seq_len    = seq_len
        self.batch_size = batch_size

    @staticmethod
    def _add_horizon_returns(df: pd.DataFrame) -> pd.DataFrame:
        new_cols: dict = {}
        for asset in ASSETS:
            close = df[f"{asset}_close"]
            for h in FORECAST_HORIZONS:
                future = close.shift(-h)
                new_cols[f"{asset}_target_return_{h}d"] = np.log(future / close)
                new_cols[f"{asset}_target_close_{h}d"]  = future
        return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    @staticmethod
    def _min_required_cols() -> list[str]:
        return [f"{a}_target_return_5d" for a in ASSETS]

    def _build_arrays(self, df: pd.DataFrame, scaler: StandardScaler,
                      ret_mean: np.ndarray, ret_std: np.ndarray):
        """Return (X, y_ret, y_dir, current_closes, future_closes)."""
        X     = scaler.transform(df[FEATURE_COLS])
        N     = len(df)
        y_ret = np.zeros((N, len(ASSETS), N_HORIZONS), dtype=np.float64)

        for j, h in enumerate(FORECAST_HORIZONS):
            cols = [f"{a}_target_return_{h}d" for a in ASSETS]
            raw  = df[cols].values
            y_ret[:, :, j] = (raw - ret_mean[:, j]) / ret_std[:, j]

        dir_cols = [_target_cols(a)["direction"] for a in ASSETS]
        y_dir    = df[dir_cols].values.astype(np.float64)

        cur_close = df[[f"{a}_close" for a in ASSETS]].values
        fut_close = {h: df[[f"{a}_target_close_{h}d" for a in ASSETS]].values
                     for h in FORECAST_HORIZONS}
        return X, y_ret, y_dir, cur_close, fut_close

    def prepare(self):
        proc     = self.data_dir / "processed"
        train_df = self._add_horizon_returns(pd.read_csv(proc / "bist_fx_train.csv"))
        valid_df = self._add_horizon_returns(pd.read_csv(proc / "bist_fx_valid.csv"))
        test_df  = self._add_horizon_returns(pd.read_csv(proc / "bist_fx_test.csv"))

        req = self._min_required_cols()
        train_df = train_df.dropna(subset=req).reset_index(drop=True)
        valid_df = valid_df.dropna(subset=req).reset_index(drop=True)
        test_df  = test_df.dropna(subset=req).reset_index(drop=True)

        scaler = StandardScaler()
        scaler.fit(train_df[FEATURE_COLS])

        ret_mean = np.stack([train_df[[f"{a}_target_return_{h}d" for a in ASSETS]].mean().values
                             for h in FORECAST_HORIZONS], axis=1)
        ret_std  = np.stack([train_df[[f"{a}_target_return_{h}d" for a in ASSETS]].std().values
                             for h in FORECAST_HORIZONS], axis=1)
        ret_std[ret_std == 0] = 1.0

        sl, bs = self.seq_len, self.batch_size
        Xtr, yr_tr, yd_tr, _, _                   = self._build_arrays(train_df, scaler, ret_mean, ret_std)
        Xva, yr_va, yd_va, va_cur, va_fut          = self._build_arrays(valid_df, scaler, ret_mean, ret_std)
        Xte, yr_te, yd_te, te_cur, te_fut          = self._build_arrays(test_df,  scaler, ret_mean, ret_std)

        mk = lambda X, yr, yd: DataLoader(
            MultiHorizonDataset(X, yr, yd, sl), batch_size=bs, shuffle=False)
        train_loader = mk(Xtr, yr_tr, yd_tr)
        valid_loader = mk(Xva, yr_va, yd_va)
        test_loader  = mk(Xte, yr_te, yd_te)

        meta = {
            "ret_mean":            ret_mean,
            "ret_std":             ret_std,
            "valid_current_close": va_cur[sl:],
            "test_current_close":  te_cur[sl:],
            "valid_future_close":  {h: va_fut[h][sl:] for h in FORECAST_HORIZONS},
            "test_future_close":   {h: te_fut[h][sl:] for h in FORECAST_HORIZONS},
            "test_dates":          test_df["date"].tolist()[sl:] if "date" in test_df.columns else [],
        }
        return train_loader, valid_loader, test_loader, meta


# ---------------------------------------------------------------------------
# Shared head builders
# ---------------------------------------------------------------------------

def _price_head(hidden: int, dropout: float) -> nn.Sequential:
    """MLP that outputs N_HORIZONS return predictions for one asset."""
    return nn.Sequential(
        nn.Linear(hidden, 128), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(128, N_HORIZONS),
    )


def _dir_head(hidden: int, dropout: float) -> nn.Sequential:
    """MLP that outputs a single direction logit for one asset."""
    return nn.Sequential(
        nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1),
    )


def _stack_heads(heads, context):
    """Stack per-asset head outputs along dim=1  →  (B, n_assets, ...)."""
    return torch.stack([h(context) for h in heads], dim=1)


def _cat_heads(heads, context):
    """Concatenate scalar per-asset outputs  →  (B, n_assets)."""
    return torch.cat([h(context) for h in heads], dim=-1)


# ---------------------------------------------------------------------------
# Multi-horizon models
# ---------------------------------------------------------------------------

class MultiHorizonLSTM(nn.Module):
    """LSTM encoder → per-asset multi-horizon price + direction heads.

    Args:
        input_size:  Number of input features.
        n_assets:    Number of assets to predict (use 1 for per-asset training).
        hidden_size: LSTM hidden dimension.
        num_layers:  Stacked LSTM layers.
        dropout:     Dropout rate.
    """

    def __init__(self, input_size: int, n_assets: int = 14,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.attn = Attention(hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.price_heads = nn.ModuleList([_price_head(hidden_size, dropout) for _ in range(n_assets)])
        self.dir_heads   = nn.ModuleList([_dir_head(hidden_size, dropout)   for _ in range(n_assets)])

    def forward(self, x):
        out, _ = self.lstm(x)
        ctx    = self.drop(self.norm(self.attn(out)))
        return _stack_heads(self.price_heads, ctx), _cat_heads(self.dir_heads, ctx)


class MultiHorizonGRU(nn.Module):
    """GRU encoder → per-asset multi-horizon price + direction heads.

    Same forward signature as MultiHorizonLSTM.
    """

    def __init__(self, input_size: int, n_assets: int = 14,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru  = nn.GRU(input_size, hidden_size, num_layers,
                           batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.attn = Attention(hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.price_heads = nn.ModuleList([_price_head(hidden_size, dropout) for _ in range(n_assets)])
        self.dir_heads   = nn.ModuleList([_dir_head(hidden_size, dropout)   for _ in range(n_assets)])

    def forward(self, x):
        out, _ = self.gru(x)
        ctx    = self.drop(self.norm(self.attn(out)))
        return _stack_heads(self.price_heads, ctx), _cat_heads(self.dir_heads, ctx)


class MultiHorizonRNN(nn.Module):
    """Vanilla RNN encoder → per-asset multi-horizon price + direction heads.

    Lighter than LSTM/GRU (no gating), useful as a fast baseline.
    Same forward signature as MultiHorizonLSTM.

    Args:
        input_size:  Number of input features.
        n_assets:    Number of assets (use 1 for per-asset training).
        hidden_size: RNN hidden dimension.
        num_layers:  Stacked RNN layers.
        dropout:     Dropout rate.
    """

    def __init__(self, input_size: int, n_assets: int = 14,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.rnn  = nn.RNN(input_size, hidden_size, num_layers,
                           batch_first=True, nonlinearity="tanh",
                           dropout=dropout if num_layers > 1 else 0.0)
        self.attn = Attention(hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.price_heads = nn.ModuleList([_price_head(hidden_size, dropout) for _ in range(n_assets)])
        self.dir_heads   = nn.ModuleList([_dir_head(hidden_size, dropout)   for _ in range(n_assets)])

    def forward(self, x):
        out, _ = self.rnn(x)
        ctx    = self.drop(self.norm(self.attn(out)))
        return _stack_heads(self.price_heads, ctx), _cat_heads(self.dir_heads, ctx)
