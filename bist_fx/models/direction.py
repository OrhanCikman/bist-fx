"""Direction-only LSTM classifier with noise augmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler

from bist_fx.core.features import DIR_FEATURE_COLS, DIR_TARGET


class DirectionDataset(Dataset):
    """Sliding-window dataset with optional Gaussian noise augmentation.

    Args:
        X: Feature matrix (N, n_features).
        y: Direction labels (N,).
        seq_len: Sequence window length.
        noise_std: Standard deviation of Gaussian noise (0 = disabled).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int, noise_std: float = 0.0):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq_len = seq_len
        self.noise_std = noise_std

    training_mode = True

    def __len__(self):
        return len(self.X) - self.seq_len

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.seq_len].clone()
        if self.noise_std > 0 and self.training_mode:
            x_seq = x_seq + torch.randn_like(x_seq) * self.noise_std
        label = self.y[idx + self.seq_len]
        return x_seq, label


class DirectionLSTM(nn.Module):
    """Direction-only LSTM with inline attention for BIST-100 direction prediction.

    Args:
        input_size: Number of input features.
        hidden_size: LSTM hidden dimension.
        num_layers: Number of LSTM layers.
        dropout: Dropout rate.
    """

    def __init__(self, input_size: int, hidden_size: int = 96, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden_size, 1, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        scores = self.attn(lstm_out).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)
        context = self.norm(context)
        return self.classifier(context).squeeze(-1)


class DirectionDataPipeline:
    """Loads CSV splits, adds stationary features, fits scaler, returns DataLoaders.

    Args:
        data_dir: Root data directory.
        seq_len: Sequence window length.
        batch_size: DataLoader batch size.
        noise_std: Gaussian noise std for training augmentation.
    """

    def __init__(self, data_dir: Path, seq_len: int, batch_size: int, noise_std: float = 0.05):
        self.data_dir   = Path(data_dir)
        self.seq_len    = seq_len
        self.batch_size = batch_size
        self.noise_std  = noise_std
        self.scaler     = StandardScaler()

    @staticmethod
    def _add_stationary_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add MA ratios and MACD ratios as stationary features."""
        for w in (5, 10, 20):
            df[f"xu100_ma_ratio_{w}"] = df["xu100_close"] / df[f"xu100_ma_{w}"] - 1
        df["xu100_macd_ratio"]        = df["xu100_macd"]        / df["xu100_close"]
        df["xu100_macd_signal_ratio"] = df["xu100_macd_signal"] / df["xu100_close"]
        return df

    def prepare(self):
        """Load, transform, and return (train_loader, valid_loader, test_loader, y_train)."""
        proc     = self.data_dir / "processed"
        train_df = self._add_stationary_features(pd.read_csv(proc / "bist_fx_train.csv"))
        valid_df = self._add_stationary_features(pd.read_csv(proc / "bist_fx_valid.csv"))
        test_df  = self._add_stationary_features(pd.read_csv(proc / "bist_fx_test.csv"))

        self.scaler.fit(train_df[DIR_FEATURE_COLS])
        X_train = self.scaler.transform(train_df[DIR_FEATURE_COLS])
        X_valid = self.scaler.transform(valid_df[DIR_FEATURE_COLS])
        X_test  = self.scaler.transform(test_df[DIR_FEATURE_COLS])

        y_train = train_df[DIR_TARGET].values.astype(np.float64)
        y_valid = valid_df[DIR_TARGET].values.astype(np.float64)
        y_test  = test_df[DIR_TARGET].values.astype(np.float64)

        train_ds = DirectionDataset(X_train, y_train, self.seq_len, noise_std=self.noise_std)
        valid_ds = DirectionDataset(X_valid, y_valid, self.seq_len, noise_std=0.0)
        test_ds  = DirectionDataset(X_test,  y_test,  self.seq_len, noise_std=0.0)
        valid_ds.training_mode = False
        test_ds.training_mode  = False

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(valid_ds, batch_size=self.batch_size, shuffle=False)
        test_loader  = DataLoader(test_ds,  batch_size=self.batch_size, shuffle=False)

        return train_loader, valid_loader, test_loader, y_train
