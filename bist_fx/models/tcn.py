"""Temporal Convolutional Network (TCN) direction classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalBlock(nn.Module):
    """Dilated causal residual block.

    Uses left-only padding (causal): pads (kernel_size-1)*dilation on the left
    and trims the right so the sequence length stays constant.

    Args:
        in_ch: Input channels.
        out_ch: Output channels.
        kernel_size: Convolution kernel size.
        dilation: Dilation factor.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        self._pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch,  out_ch, kernel_size, dilation=dilation, padding=self._pad)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation, padding=self._pad)
        self.norm1 = nn.GroupNorm(1, out_ch)
        self.norm2 = nn.GroupNorm(1, out_ch)
        self.drop  = nn.Dropout(dropout)
        self.skip  = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(2)
        h = self.conv1(x)[:, :, :T]    # causal trim → keep original length
        h = self.norm1(h)
        h = F.gelu(h)
        h = self.drop(h)
        h = self.conv2(h)[:, :, :T]
        h = self.norm2(h)
        h = F.gelu(h)
        return self.drop(h) + self.skip(x)


class TCNClassifier(nn.Module):
    """Direction classifier using a TCN with exponentially growing dilations.

    Input/output contract identical to DirectionLSTM:
    input (B, T, F) → output (B,) logits.

    Args:
        input_size: Number of input features.
        num_channels: Hidden channels in every TCN block.
        kernel_size: Convolution kernel size (odd recommended).
        num_blocks: Number of dilated residual blocks.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        input_size: int,
        num_channels: int = 64,
        kernel_size: int = 3,
        num_blocks: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            in_ch = input_size if i == 0 else num_channels
            blocks.append(
                _CausalBlock(in_ch, num_channels, kernel_size, dilation=2 ** i, dropout=dropout)
            )
        self.network = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Linear(num_channels, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.network(x.transpose(1, 2))  # (B, F, T) → (B, C, T)
        h = h[:, :, -1]                      # last (most recent) timestep
        return self.classifier(h).squeeze(-1)  # (B,)
