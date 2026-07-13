"""Phase 4 — Grad-CAM audit over correctly-classified test images.

Generates before/after-style overlay panels so you can *look* at what the model
attends to. Sample true-positive pneumonia cases (and optionally true negatives)
and inspect whether the heat lands on lung fields or on corners / text markers /
scanner borders. Put 3-4 of these pairs in the README.

    python scripts/gradcam_audit.py --config configs/effnet_finetune.yaml \
        --checkpoint checkpoints/effnet_b0_finetune.pth --num 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from pneumonia.config import load_config
from pneumonia.data import build_dataset
from pneumonia.gradcam import GradCAMExplainer, save_side_by_side
from pneumonia.models import build_model
from pneumonia.utils import get_device, get_logger, load_checkpoint, set_seed

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--num", type=int, default=8, help="Number of correctly-classified images")
    parser.add_argument("--only-correct", action="store_true", default=True,
                        help="Restrict to correctly-classified images (audit signal, not noise)")
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    set_seed(cfg.seed)
    device = get_device()

    model = build_model(cfg)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    threshold = ckpt.get("threshold") or cfg.threshold.value

    dataset = build_dataset(cfg, args.split)
    explainer = GradCAMExplainer(model, mean=list(cfg.transforms.mean), std=list(cfg.transforms.std))

    out_dir = Path(cfg.paths.reports) / "gradcam" / cfg.experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    order = np.random.permutation(len(dataset))
    for idx in order:
        if saved >= args.num:
            break
        sample = dataset[int(idx)]
        image = sample["image"].unsqueeze(0).to(device)
        label = sample["label"]

        with torch.no_grad():
            prob = torch.softmax(model(image), dim=1)[0, 1].item()
        pred = int(prob >= threshold)
        if args.only_correct and pred != label:
            continue

        original, _heatmap, overlay = explainer.overlay(sample["image"], target_class=1, device=device)
        true_name = cfg.data.class_names[label]
        caption = f"true={true_name}  pred=PNEUMONIA p={prob:.2f}" if pred == 1 else \
                  f"true={true_name}  pred=NORMAL p={prob:.2f}"
        out_path = out_dir / f"{saved:02d}_{true_name.lower()}_p{prob:.2f}.png"
        save_side_by_side(original, overlay, out_path, caption=caption)
        saved += 1

    logger.info("Saved %d Grad-CAM panels to %s", saved, out_dir)
    logger.info("Now LOOK: is the heat on lung fields, or on corners / text markers / borders?")
    logger.info("If it's the latter, retrain with configs/effnet_gradcam_aug.yaml and re-audit.")


if __name__ == "__main__":
    main()
