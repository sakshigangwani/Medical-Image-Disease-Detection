"""Phase 0 — honest, stratified data splits.

The shipped Kaggle dataset has a *16-image* validation set, which is
statistically meaningless (a single image moves accuracy by ~6%). We discard
it and carve a proper stratified validation set out of the training pool
ourselves, holding the 624-image test set out completely.

Manifests are written as CSVs (``path,label,label_name,split``) so that every
downstream run reads exactly the same split — reproducibility by construction.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils import get_logger

logger = get_logger()

CLASS_TO_LABEL = {"NORMAL": 0, "PNEUMONIA": 1}
IMG_EXTENSIONS = {".jpeg", ".jpg", ".png"}


def _scan_split(split_dir: Path) -> pd.DataFrame:
    """Scan a ``{NORMAL,PNEUMONIA}`` directory into a dataframe."""
    rows = []
    for class_name, label in CLASS_TO_LABEL.items():
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            continue
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() in IMG_EXTENSIONS:
                rows.append(
                    {"path": str(img_path.resolve()), "label": label, "label_name": class_name}
                )
    return pd.DataFrame(rows)


def build_splits(
    data_root: str | Path,
    out_dir: str | Path,
    *,
    val_fraction: float = 0.15,
    fold_original_val_into_train: bool = True,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Build stratified train/val/test manifests and write them to ``out_dir``.

    Returns a dict of dataframes keyed by split name.
    """
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_root.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_root}'. Download the Kaggle 'Chest X-Ray "
            f"Images (Pneumonia)' dataset and extract it there. See scripts/download_data.py."
        )

    train_pool = _scan_split(data_root / "train")
    test_df = _scan_split(data_root / "test")

    if train_pool.empty:
        raise RuntimeError(f"No training images found under {data_root / 'train'}.")

    # The 16 shipped validation images are, in practice, just more labelled
    # training data — fold them back into the pool before our own split.
    if fold_original_val_into_train:
        original_val = _scan_split(data_root / "val")
        if not original_val.empty:
            train_pool = pd.concat([train_pool, original_val], ignore_index=True)
            logger.info("Folded %d shipped val images into the training pool.", len(original_val))

    train_df, val_df = train_test_split(
        train_pool,
        test_size=val_fraction,
        stratify=train_pool["label"],
        random_state=seed,
        shuffle=True,
    )

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, df in splits.items():
        df = df.reset_index(drop=True)
        df["split"] = name
        df.to_csv(out_dir / f"{name}.csv", index=False)
        splits[name] = df

    _log_summary(splits)
    return splits


def _log_summary(splits: dict[str, pd.DataFrame]) -> None:
    logger.info("Split summary (label 1 = PNEUMONIA):")
    for name, df in splits.items():
        n = len(df)
        n_pos = int((df["label"] == 1).sum())
        pct = 100.0 * n_pos / n if n else 0.0
        logger.info("  %-5s  n=%-5d  pneumonia=%-5d (%.1f%%)", name, n, n_pos, pct)


def load_split(splits_dir: str | Path, split: str) -> pd.DataFrame:
    """Load a previously written split manifest."""
    path = Path(splits_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest '{path}' not found. Run `python scripts/prepare_splits.py` first."
        )
    return pd.read_csv(path)


def class_weights_from_split(df: pd.DataFrame, num_classes: int = 2) -> list[float]:
    """Inverse-frequency class weights, normalized to mean 1.0.

    Used for weighted cross-entropy and the alpha term in focal loss.
    """
    counts = df["label"].value_counts().sort_index()
    total = len(df)
    weights = [total / (num_classes * counts.get(c, 1)) for c in range(num_classes)]
    mean_w = sum(weights) / len(weights)
    return [w / mean_w for w in weights]
