import cv2
import numpy as np

from pneumonia.data import build_splits, class_weights_from_split, load_split


def _make_dataset(root, n_normal=40, n_pneumonia=120):
    """Create a tiny synthetic Kaggle-style dataset on disk."""
    for split, counts in {
        "train": (n_normal, n_pneumonia),
        "val": (2, 2),
        "test": (10, 20),
    }.items():
        for class_name, n in zip(["NORMAL", "PNEUMONIA"], counts):
            d = root / split / class_name
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                img = (np.random.rand(32, 32) * 255).astype("uint8")
                cv2.imwrite(str(d / f"{class_name}_{i}.jpeg"), img)


def test_build_splits_is_stratified_and_holds_out_test(tmp_path):
    root = tmp_path / "chest_xray"
    _make_dataset(root)
    out_dir = tmp_path / "splits"

    splits = build_splits(root, out_dir, val_fraction=0.2, seed=0)

    # Test set is untouched (10 + 20 = 30) regardless of the train/val re-split.
    assert len(splits["test"]) == 30

    # Val fraction ~20% of the (train+shipped-val) pool.
    pool = len(splits["train"]) + len(splits["val"])
    assert abs(len(splits["val"]) / pool - 0.2) < 0.05

    # Stratification preserves the ~3:1 class ratio in the validation split.
    val = load_split(out_dir, "val")
    frac_pos = (val["label"] == 1).mean()
    assert 0.6 < frac_pos < 0.85


def test_class_weights_upweight_minority(tmp_path):
    root = tmp_path / "chest_xray"
    _make_dataset(root)
    out_dir = tmp_path / "splits"
    build_splits(root, out_dir, val_fraction=0.2, seed=0)

    weights = class_weights_from_split(load_split(out_dir, "train"))
    # NORMAL (minority) should get a larger weight than PNEUMONIA (majority).
    assert weights[0] > weights[1]
