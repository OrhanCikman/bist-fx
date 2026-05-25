"""Transformer encoder-based direction classifier."""

from __future__ import annotations

import torch
import torch.nn as nn


class TransformerClassifier(nn.Module):
    """Direction classifier using a Transformer encoder with mean pooling.

    Input/output contract identical to DirectionLSTM:
    input (B, T, F) → output (B,) logits.

    Args:
        input_size: Number of input features.
        d_model: Transformer model dimension (must be divisible by nhead).
        nhead: Number of self-attention heads.
        num_layers: Number of TransformerEncoder layers.
        dropout: Dropout rate applied inside the encoder and classifier.
        max_seq_len: Maximum sequence length for learnable positional encoding.
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_seq_len: int = 100,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead}). "
                f"Try --hidden-size {nhead * (d_model // nhead + 1)} or adjust --nhead."
            )
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_emb    = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)  # (B, T)
        h = self.input_proj(x) + self.pos_emb(pos)                          # (B, T, d_model)
        h = self.encoder(h)                                                  # (B, T, d_model)
        h = self.norm(h.mean(dim=1))                                         # (B, d_model) mean pooling
        return self.classifier(h).squeeze(-1)                                # (B,)
