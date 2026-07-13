"""Phase 3 — losses for the class-imbalance ablation.

Three options compared on validation:
  (a) plain cross-entropy               -> ``cross_entropy``
  (b) class-weighted cross-entropy      -> ``weighted_cross_entropy``
  (c) focal loss                        -> ``focal``

Report the delta in RECALL across these — it demonstrates diagnosing and
treating a data problem, not just calling ``.fit()``.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017).

    Down-weights easy examples via ``(1 - p_t)**gamma`` so the optimizer focuses
    on the hard / minority cases. ``alpha`` acts as an optional per-class weight.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Sequence[float]] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.register_buffer(
            "alpha",
            torch.as_tensor(alpha, dtype=torch.float32) if alpha is not None else None,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(logits, dim=-1)
        prob = log_prob.exp()
        target_log_prob = log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        target_prob = prob.gather(1, target.unsqueeze(1)).squeeze(1)

        focal_term = (1.0 - target_prob) ** self.gamma
        loss = -focal_term * target_log_prob

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device).gather(0, target)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(cfg: DictConfig, class_weights: Optional[Sequence[float]] = None) -> nn.Module:
    """Construct the loss described by ``cfg.loss``.

    ``class_weights`` (typically inverse-frequency) is used by the weighted and
    focal variants; ``cfg.loss.class_weights`` overrides it when provided.
    """
    loss_type = cfg.loss.type
    weights = cfg.loss.class_weights if cfg.loss.class_weights is not None else class_weights

    if loss_type == "cross_entropy":
        return nn.CrossEntropyLoss()

    if loss_type == "weighted_cross_entropy":
        w = torch.as_tensor(list(weights), dtype=torch.float32) if weights else None
        return nn.CrossEntropyLoss(weight=w)

    if loss_type == "focal":
        return FocalLoss(gamma=cfg.loss.focal_gamma, alpha=list(weights) if weights else None)

    raise ValueError(f"Unknown loss type: {loss_type!r}")
