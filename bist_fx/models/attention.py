"""Additive attention over LSTM timesteps."""

import torch
import torch.nn as nn


class Attention(nn.Module):
    """Additive attention that produces a context vector from LSTM output.

    Args:
        hidden_size: LSTM hidden dimension.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        scores = self.attn(lstm_out).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)
        return context
