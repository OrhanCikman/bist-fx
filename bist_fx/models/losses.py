"""Loss functions: FocalLoss for classification, DirectionalLoss for regression."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss that reduces easy-example dominance in binary classification.

    Args:
        alpha: Weighting factor.
        gamma: Focusing parameter.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


class DirectionalLoss(nn.Module):
    """Regression loss that penalises wrong-direction predictions.

    Combines MSE (magnitude) with a BCE direction term so the model
    cannot collapse to predicting zero-return (random-walk trap).

    The predicted normalised return is treated directly as a logit:
      - pred > 0  →  model says "UP"
      - pred < 0  →  model says "DOWN"
    A scale factor amplifies the signal before BCE so small but
    correct-direction predictions are still rewarded.

    Loss = mse_weight  * MSE(pred, target)
         + dir_weight  * BCE_logits(pred * logit_scale, (target > 0))

    Args:
        mse_weight:   Weight for the MSE term (magnitude accuracy).
        dir_weight:   Weight for the BCE direction term.
        logit_scale:  Multiplier applied to pred before BCE; larger
                      values give stronger directional gradients.
    """

    def __init__(
        self,
        mse_weight: float = 0.5,
        dir_weight: float = 0.5,
        logit_scale: float = 5.0,
    ):
        super().__init__()
        self.mse_weight  = mse_weight
        self.dir_weight  = dir_weight
        self.logit_scale = logit_scale

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse_loss   = F.mse_loss(pred, target)
        dir_labels = (target > 0).float()
        dir_loss   = F.binary_cross_entropy_with_logits(
            pred * self.logit_scale, dir_labels
        )
        return self.mse_weight * mse_loss + self.dir_weight * dir_loss
