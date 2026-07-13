"""Phase 3 — tune the decision threshold explicitly (on validation only).

The default 0.5 is arbitrary. We plot the precision-recall tradeoff and pick a
threshold reflecting the clinical cost asymmetry (a missed pneumonia is far
worse than a false alarm), then persist it into the checkpoint.

    python scripts/tune_threshold.py --config configs/effnet_finetune.yaml \
        --checkpoint checkpoints/effnet_b0_finetune.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pneumonia.config import load_config
from pneumonia.data import build_dataloader
from pneumonia.engine import predict
from pneumonia.metrics import (
    compute_metrics,
    plot_pr_curve,
    select_threshold_by_cost,
    select_threshold_by_target_recall,
)
from pneumonia.models import build_model
from pneumonia.utils import get_device, get_logger, load_checkpoint, save_checkpoint

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    device = get_device()

    model = build_model(cfg)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    # Tune ONLY on validation — never on test.
    val_loader = build_dataloader(cfg, "val")
    y_true, y_prob = predict(model, val_loader, device)

    if cfg.threshold.strategy == "cost":
        thr = select_threshold_by_cost(y_true, y_prob, cfg.threshold.fn_cost, cfg.threshold.fp_cost)
        rationale = f"cost strategy (FN={cfg.threshold.fn_cost}x, FP={cfg.threshold.fp_cost}x)"
    else:
        thr = select_threshold_by_target_recall(y_true, y_prob, cfg.threshold.target_recall)
        rationale = f"target recall >= {cfg.threshold.target_recall}"

    before = compute_metrics(y_true, y_prob, threshold=0.5)
    after = compute_metrics(y_true, y_prob, threshold=thr)
    logger.info("Chosen threshold = %.3f  (%s)", thr, rationale)
    logger.info("  @0.50 : %s", before.summary())
    logger.info("  @%.2f : %s", thr, after.summary())

    fig_path = Path(cfg.paths.reports) / "figures" / f"{cfg.experiment_name}_pr_curve.png"
    plot_pr_curve(y_true, y_prob, fig_path, chosen_threshold=thr,
                  title=f"PR curve — {cfg.experiment_name}")
    logger.info("PR curve saved to %s", fig_path)

    # Persist the tuned threshold back into the checkpoint for downstream use.
    save_checkpoint(
        args.checkpoint,
        model,
        config=ckpt.get("config"),
        metrics=ckpt.get("metrics"),
        threshold=float(thr),
        epoch=ckpt.get("epoch"),
    )
    logger.info("Tuned threshold written into %s", args.checkpoint)


if __name__ == "__main__":
    main()
