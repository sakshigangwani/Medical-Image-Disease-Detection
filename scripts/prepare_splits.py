"""Phase 0 — build honest, stratified train/val/test manifests.

    python scripts/prepare_splits.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse

from pneumonia.config import load_config
from pneumonia.data import build_splits
from pneumonia.utils import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    set_seed(cfg.seed)

    build_splits(
        data_root=cfg.data.root,
        out_dir=cfg.data.splits_dir,
        val_fraction=cfg.data.val_fraction,
        fold_original_val_into_train=cfg.data.fold_original_val_into_train,
        seed=cfg.seed,
    )
    print(f"Manifests written to {cfg.data.splits_dir}/")


if __name__ == "__main__":
    main()
