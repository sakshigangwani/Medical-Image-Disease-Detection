"""Phase 4 — Grad-CAM as an *audit* tool, not decoration.

The point of these heatmaps is to answer a question: is the model attending to
lung fields (where consolidation/opacity appear) or to non-pathological cues —
corner laterality markers ('R'/'L'), scanner borders, medical hardware? If it's
the latter, that is a finding to report and mitigate (Phase 4 augmentation).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .models import gradcam_target_layers


def _denormalize(tensor: torch.Tensor, mean, std) -> np.ndarray:
    """Undo ImageNet normalization -> float RGB image in [0, 1], shape (H, W, 3)."""
    mean = torch.as_tensor(mean).view(3, 1, 1)
    std = torch.as_tensor(std).view(3, 1, 1)
    img = tensor.detach().cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img


class GradCAMExplainer:
    """Thin wrapper around pytorch-grad-cam bound to a model's target layers."""

    def __init__(self, model: nn.Module, mean, std):
        self.model = model.eval()
        self.mean = mean
        self.std = std
        self.target_layers = gradcam_target_layers(model)

    def overlay(
        self,
        input_tensor: torch.Tensor,
        target_class: int = 1,
        device: torch.device | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (original_rgb, heatmap_rgb, overlay_rgb), each uint8 (H, W, 3).

        ``input_tensor`` is a single normalized image tensor of shape (3, H, W).
        ``target_class`` = 1 explains the PNEUMONIA logit.
        """
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        if device is not None:
            input_tensor = input_tensor.to(device)

        rgb = _denormalize(input_tensor[0], self.mean, self.std)

        with GradCAM(model=self.model, target_layers=self.target_layers) as cam:
            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(target_class)],
            )[0]

        overlay = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
        heatmap = cv2.applyColorMap(np.uint8(255 * grayscale_cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        original = np.uint8(255 * rgb)
        return original, heatmap, overlay


def save_side_by_side(
    original: np.ndarray,
    overlay: np.ndarray,
    out_path: str | Path,
    caption: str = "",
) -> None:
    """Save an [original | Grad-CAM overlay] panel with an optional caption."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    axes[0].imshow(original)
    axes[0].set_title("Chest X-ray")
    axes[1].imshow(overlay)
    axes[1].set_title("Grad-CAM (pneumonia)")
    for ax in axes:
        ax.axis("off")
    if caption:
        fig.suptitle(caption, fontsize=9)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
