"""Train a model (Phases 1-4, selected by --config).

    python scripts/train.py --config configs/effnet_finetune.yaml
    python scripts/train.py --config configs/cnn_scratch.yaml optim.epochs=3   # override

Validation numbers are what you tune on. The held-out TEST set is deliberately
NOT touched here — use scripts/evaluate.py once, at the very end.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pneumonia.config import load_config, to_container
from pneumonia.data import build_dataloader, class_weights_from_split, load_split
from pneumonia.engine import fit
from pneumonia.losses import build_loss
from pneumonia.models import build_model
from pneumonia.utils import count_trainable_params, get_device, get_logger, set_seed

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--balanced-sampler", action="store_true",
                        help="Use a class-balanced batch sampler (alternative to loss weighting)")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    set_seed(cfg.seed)
    device = get_device()
    logger.info("Experiment: %s | device: %s", cfg.experiment_name, device)

    # Data
    train_loader = build_dataloader(cfg, "train", balanced_sampler=args.balanced_sampler)
    val_loader = build_dataloader(cfg, "val")
    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    # Model
    model = build_model(cfg)
    trainable, total = count_trainable_params(model)
    logger.info("Model %s | trainable params: %s / %s", cfg.model.arch, f"{trainable:,}", f"{total:,}")

    # Loss (auto class weights for weighted/focal variants)
    class_weights = class_weights_from_split(load_split(cfg.data.splits_dir, "train"), cfg.model.num_classes)
    criterion = build_loss(cfg, class_weights=class_weights)
    logger.info("Loss: %s | class weights (auto): %s", cfg.loss.type, [round(w, 3) for w in class_weights])

    # Optional Weights & Biases tracking
    wandb_run = None
    if cfg.tracking.wandb:
        import wandb

        wandb_run = wandb.init(
            project=cfg.tracking.project,
            entity=cfg.tracking.entity,
            name=cfg.experiment_name,
            config=to_container(cfg),
        )

    ckpt_path = Path(cfg.paths.checkpoints) / f"{cfg.experiment_name}.pth"
    state = fit(model, train_loader, val_loader, criterion, cfg, device, ckpt_path, wandb_run)

    logger.info("Best validation metrics: %s", state.best_metrics.summary())
    logger.info("Checkpoint: %s", ckpt_path)
    logger.info("Next: tune the threshold on val, then evaluate ONCE on test:")
    logger.info("  python scripts/tune_threshold.py --config %s --checkpoint %s", args.config, ckpt_path)
    logger.info("  python scripts/evaluate.py --config %s --checkpoint %s --split test", args.config, ckpt_path)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
