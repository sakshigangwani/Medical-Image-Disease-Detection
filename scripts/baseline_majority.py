"""Phase 1, Baseline A — the majority-class baseline.

Predict PNEUMONIA for every image. This scores ~74% accuracy for free (the
classes are ~3:1), with recall 1.00 and precision = prevalence — which is
exactly why accuracy is a dishonest headline metric here. Being able to explain
this row is worth more than any single number in the table.

    python scripts/baseline_majority.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse

import numpy as np

from pneumonia.config import load_config
from pneumonia.data import load_split
from pneumonia.metrics import compute_metrics
from pneumonia.results import update_results
from pneumonia.utils import get_logger

logger = get_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("overrides", nargs="*", help="OmegaConf dotlist overrides")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    df = load_split(cfg.data.splits_dir, args.split)
    y_true = df["label"].to_numpy()

    # "Always predict pneumonia" == constant probability 1.0 for the positive class.
    y_prob = np.ones_like(y_true, dtype=float)
    metrics = compute_metrics(y_true, y_prob, threshold=0.5)

    logger.info("Majority-class baseline on %s split (n=%d):", args.split, len(df))
    logger.info("  %s", metrics.summary())
    logger.info("  Note: AUC=0.50 because a constant score cannot rank cases — the point of the row.")

    table = update_results(cfg.paths.results_table, "Majority class", metrics.as_dict())
    logger.info("Results table now has %d row(s): %s", len(table), ", ".join(table))


if __name__ == "__main__":
    main()
