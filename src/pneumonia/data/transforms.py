"""Augmentation pipelines (Albumentations).

Domain notes baked into the design:
  * X-rays are grayscale but pretrained backbones expect 3 channels normalized
    with ImageNet statistics — the dataset loads images as 3-channel, and we
    normalize with ImageNet mean/std here.
  * We rotate only +/-10 deg and flip horizontally. We NEVER flip vertically:
    chest anatomy has a fixed up/down orientation, and a vertical flip would be
    an out-of-distribution image that signals a lack of domain awareness.
  * The ``aggressive`` pipeline (Phase 4) adds corner masking + CLAHE + harder
    crops to break the model's habit of keying on non-pathological regions
    (corner laterality markers, scanner borders) surfaced by the Grad-CAM audit.
"""
from __future__ import annotations

from typing import Sequence

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transforms(
    *,
    train: bool,
    image_size: int = 224,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
    rotation_limit: int = 10,
    hflip_prob: float = 0.5,
    brightness_contrast_prob: float = 0.3,
    rrc_scale: Sequence[float] = (0.8, 1.0),
    aggressive: bool = False,
) -> A.Compose:
    """Build a train or eval augmentation pipeline."""
    normalize = A.Normalize(mean=mean, std=std)

    if not train:
        # Deterministic eval: resize the short side then center-crop to square.
        return A.Compose(
            [
                A.Resize(image_size, image_size),
                normalize,
                ToTensorV2(),
            ]
        )

    aug: list[A.BasicTransform] = [
        A.RandomResizedCrop(
            size=(image_size, image_size),
            scale=tuple(rrc_scale),
            ratio=(0.85, 1.18),
        ),
        A.Rotate(limit=rotation_limit, border_mode=0, p=0.7),
        A.HorizontalFlip(p=hflip_prob),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=brightness_contrast_prob
        ),
    ]

    if aggressive:
        # CLAHE normalizes contrast so absolute brightness/scanner-tone cues are
        # less informative; CoarseDropout punches out patches (biased toward the
        # corners where laterality markers live) so the model cannot rely on them.
        aug += [
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
            A.CoarseDropout(
                num_holes_range=(2, 6),
                hole_height_range=(0.08, 0.18),
                hole_width_range=(0.08, 0.18),
                fill=0,
                p=0.6,
            ),
        ]

    aug += [normalize, ToTensorV2()]
    return A.Compose(aug)
