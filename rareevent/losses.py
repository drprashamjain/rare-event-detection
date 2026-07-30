"""Loss functions suited to extreme class imbalance."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al., 2017), operating on raw logits.

    Down-weights easy negatives so the optimizer focuses on the rare positives.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - p_t) ** self.gamma * ce
        return loss.mean()


def weighted_bce(pos_weight: float) -> nn.Module:
    """BCE-with-logits loss that up-weights the positive class."""
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
