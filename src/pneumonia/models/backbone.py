"""Phase 2 — pretrained backbones via ``timm`` (EfficientNet-B0, ResNet-18, ...).

Wraps a timm model with:
  * a fresh classification head sized to ``num_classes``,
  * optional backbone freezing (train the head only),
  * partial unfreezing of the top N blocks,
  * discriminative learning-rate parameter groups (lower LR for early layers).
"""
from __future__ import annotations

import timm
import torch.nn as nn


class TimmClassifier(nn.Module):
    def __init__(
        self,
        arch: str = "efficientnet_b0",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze_backbone: bool = False,
        unfreeze_last_n_blocks: int = -1,
    ):
        super().__init__()
        self.arch = arch
        self.backbone = timm.create_model(
            arch,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout,
        )
        if freeze_backbone:
            self.freeze_backbone()
        elif unfreeze_last_n_blocks >= 0:
            self.freeze_backbone()
            self._unfreeze_top_blocks(unfreeze_last_n_blocks)

    # ------------------------------------------------------------------ freezing
    def _classifier_module(self) -> nn.Module:
        return self.backbone.get_classifier()

    def freeze_backbone(self) -> None:
        """Freeze everything, then re-enable gradients on the classifier head."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self._classifier_module().parameters():
            param.requires_grad = True

    def _feature_blocks(self) -> nn.Module | None:
        # EfficientNet exposes `.blocks`; ResNet uses layer1..layer4.
        if hasattr(self.backbone, "blocks"):
            return self.backbone.blocks
        return None

    def _unfreeze_top_blocks(self, n: int) -> None:
        blocks = self._feature_blocks()
        if blocks is None or n <= 0:
            return
        for block in list(blocks)[-n:]:
            for param in block.parameters():
                param.requires_grad = True

    # ------------------------------------------------------- optimizer support
    def param_groups(self, head_lr: float, backbone_lr: float) -> list[dict]:
        """Discriminative learning rates: head at ``head_lr``, everything else lower.

        Frozen (requires_grad=False) params are excluded automatically.
        """
        head_params, backbone_params = [], []
        head_ids = {id(p) for p in self._classifier_module().parameters()}
        for param in self.parameters():
            if not param.requires_grad:
                continue
            (head_params if id(param) in head_ids else backbone_params).append(param)

        groups = [{"params": head_params, "lr": head_lr}]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        return groups

    def forward(self, x):
        return self.backbone(x)

    # ----------------------------------------------------------------- grad-cam
    @property
    def gradcam_target_layers(self) -> list[nn.Module]:
        """Last spatial layer before global pooling, per architecture family."""
        b = self.backbone
        if hasattr(b, "conv_head"):          # EfficientNet / MobileNet
            return [b.conv_head]
        if hasattr(b, "layer4"):             # ResNet family
            return [b.layer4[-1]]
        if hasattr(b, "blocks"):             # generic timm fallback
            return [b.blocks[-1]]
        raise AttributeError(f"Don't know the Grad-CAM target layer for arch '{self.arch}'.")
