"""Model factory — one entry point that maps a config to a model."""
from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from .backbone import TimmClassifier
from .cnn import SmallCNN


def build_model(cfg: DictConfig) -> nn.Module:
    """Construct a model from ``cfg.model``.

    ``arch == "cnn_scratch"`` builds the from-scratch baseline; any other value
    is treated as a timm architecture name.
    """
    m = cfg.model
    if m.arch == "cnn_scratch":
        return SmallCNN(num_classes=m.num_classes, dropout=m.dropout)

    return TimmClassifier(
        arch=m.arch,
        num_classes=m.num_classes,
        pretrained=m.pretrained,
        dropout=m.dropout,
        freeze_backbone=m.freeze_backbone,
        unfreeze_last_n_blocks=m.unfreeze_last_n_blocks,
    )


def gradcam_target_layers(model: nn.Module) -> list[nn.Module]:
    """Return the target layers for Grad-CAM for any model this factory builds."""
    if hasattr(model, "gradcam_target_layers"):
        return model.gradcam_target_layers
    raise AttributeError(f"Model {type(model).__name__} does not expose gradcam_target_layers.")
