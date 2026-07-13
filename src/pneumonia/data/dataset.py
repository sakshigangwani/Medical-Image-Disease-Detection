"""Dataset + dataloader construction."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .splits import load_split
from .transforms import build_transforms


class ChestXrayDataset(Dataset):
    """Reads (image, label) pairs from a split manifest dataframe.

    Images are loaded as single-channel grayscale and expanded to 3 identical
    channels so pretrained (ImageNet) backbones can consume them.
    """

    def __init__(self, manifest: pd.DataFrame, transform: A.Compose):
        self.manifest = manifest.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.manifest)

    def _load_image(self, path: str) -> np.ndarray:
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        # Grayscale -> 3-channel (H, W, 3).
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    def __getitem__(self, idx: int) -> dict:
        row = self.manifest.iloc[idx]
        image = self._load_image(row["path"])
        image = self.transform(image=image)["image"]
        return {
            "image": image,
            "label": int(row["label"]),
            "path": row["path"],
        }


def _make_transform(cfg: DictConfig, train: bool) -> A.Compose:
    t = cfg.transforms
    return build_transforms(
        train=train,
        image_size=cfg.data.image_size,
        mean=list(t.mean),
        std=list(t.std),
        rotation_limit=t.rotation_limit,
        hflip_prob=t.hflip_prob,
        brightness_contrast_prob=t.brightness_contrast_prob,
        rrc_scale=list(t.rrc_scale),
        aggressive=bool(t.aggressive),
    )


def build_dataset(cfg: DictConfig, split: str) -> ChestXrayDataset:
    manifest = load_split(cfg.data.splits_dir, split)
    transform = _make_transform(cfg, train=(split == "train"))
    return ChestXrayDataset(manifest, transform)


def _weighted_sampler(manifest: pd.DataFrame) -> WeightedRandomSampler:
    """Balance classes at the batch level (an alternative to loss weighting)."""
    counts = manifest["label"].value_counts().to_dict()
    weights = manifest["label"].map(lambda c: 1.0 / counts[c]).to_numpy(dtype="float64")
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


def build_dataloader(
    cfg: DictConfig,
    split: str,
    *,
    balanced_sampler: bool = False,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    dataset = build_dataset(cfg, split)
    is_train = split == "train"
    if shuffle is None:
        shuffle = is_train

    sampler = None
    if is_train and balanced_sampler:
        sampler = _weighted_sampler(dataset.manifest)
        shuffle = False  # mutually exclusive with a sampler

    return DataLoader(
        dataset,
        batch_size=cfg.data.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train,
    )
