"""Evaluate a checkpoint and record its row in the results table.

Touch the TEST set exactly once, at the very end — after training and threshold
tuning are frozen. Reporting numbers you tuned on is the fastest way to lose an
interviewer's confidence.

    python scripts/evaluate.py --config configs/effnet_finetune.yaml \
        --checkpoint checkpoints/effnet_b0_finetune.pth --split test \
        --name "EfficientNet-B0 (fine-tuned)"
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pneumonia.config import load_config
from pneumonia.data import build_dataloader
from pneumonia.engine import predict
from pneumonia.metrics import compute_metrics, plot_confusion_matrix, plot_roc_curve
from pneumonia.models import build_model
from pneumonia.results import render_markdown, update_results
from pneumonia.utils import get_device, get_logger, load_checkpoint

logger = get_logger()

# Maps experiment_name -> the results-table row label from the spec.
DEFAULT_ROW_NAMES = {
    "cnn_scratch": "CNN from scratch",
    "effnet_b0_frozen": "EfficientNet-B0 (frozen)",
    "effnet_b0_finetune": "EfficientNet-B0 (fine-tuned)",
    "effnet_b0_focal": "+ focal loss",
    "effnet_b0_gradcam_aug": "+ Grad-CAM-guided augmentation",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--name", default=None, help="Row label for the results table")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override the checkpoint's tuned threshold")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    device = get_device()

    model = build_model(cfg)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    threshold = args.threshold if args.threshold is not None else ckpt.get("threshold") or cfg.threshold.value
    if args.split == "test":
        logger.warning("Evaluating on the HELD-OUT TEST set — this should happen once, at the end.")

    loader = build_dataloader(cfg, args.split)
    y_true, y_prob = predict(model, loader, device)
    metrics = compute_metrics(y_true, y_prob, threshold=threshold)
    logger.info("[%s / %s] %s", cfg.experiment_name, args.split, metrics.summary())
    logger.info("  Confusion: TN=%d FP=%d FN=%d TP=%d | specificity=%.3f",
                metrics.tn, metrics.fp, metrics.fn, metrics.tp, metrics.specificity)

    # Figures
    figdir = Path(cfg.paths.reports) / "figures"
    plot_confusion_matrix(metrics, list(cfg.data.class_names),
                          figdir / f"{cfg.experiment_name}_confusion.png",
                          title=f"{cfg.experiment_name} ({args.split})")
    plot_roc_curve(y_true, y_prob, figdir / f"{cfg.experiment_name}_roc.png",
                   title=f"ROC — {cfg.experiment_name} ({args.split})")

    # Record the row (test split only feeds the headline table).
    if args.split == "test":
        row_name = args.name or DEFAULT_ROW_NAMES.get(cfg.experiment_name, cfg.experiment_name)
        update_results(cfg.paths.results_table, row_name, metrics.as_dict())
        logger.info("Recorded row '%s'. Current results table:\n%s",
                    row_name, render_markdown(cfg.paths.results_table))


if __name__ == "__main__":
    main()
