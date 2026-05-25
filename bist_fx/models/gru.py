"""GRU-based direction classifier."""

from __future__ import annotations

import torch
import torch.nn as nn


class GRUClassifier(nn.Module):
    """Direction classifier using a GRU encoder with attention pooling.

    Drop-in replacement for DirectionLSTM. Same input/output contract:
    input  (B, T, F) → output (B,) logits.

    Args:
        input_size: Number of input features.
        hidden_size: GRU hidden dimension.
        num_layers: Number of stacked GRU layers.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 96,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gru = nn.GRU(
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)                                   # (B, T, H)
        scores  = self.attn(out).squeeze(-1)                   # (B, T)
        weights = torch.softmax(scores, dim=-1)                # (B, T)
        context = torch.bmm(weights.unsqueeze(1), out).squeeze(1)  # (B, H)
        context = self.norm(context)
        return self.classifier(context).squeeze(-1)            # (B,)
