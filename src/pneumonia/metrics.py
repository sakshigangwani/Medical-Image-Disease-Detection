"""Metrics & threshold tuning — the section that makes or breaks the project.

We report recall (sensitivity) and AUC-ROC as PRIMARY, with precision, F1 and
accuracy as secondary, plus a confusion matrix. Positive class = PNEUMONIA:
a false negative is a missed pneumonia — a patient sent home sick — so recall
is the metric that matters clinically.

All functions take ``y_prob`` = P(pneumonia) so the decision threshold is an
explicit, tunable choice rather than a hidden argmax at 0.5.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ClassificationMetrics:
    accuracy: float
    recall: float          # sensitivity for PNEUMONIA (primary)
    precision: float
    f1: float
    auc: float             # threshold-independent (primary)
    threshold: float
    tn: int
    fp: int
    fn: int
    tp: int
    specificity: float     # recall for NORMAL — useful context

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"AUC={self.auc:.3f}  Recall={self.recall:.3f}  Prec={self.precision:.3f}  "
            f"F1={self.f1:.3f}  Acc={self.accuracy:.3f}  (thr={self.threshold:.2f})"
        )


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    """Compute the full metric suite at a given decision threshold."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    # AUC needs both classes present; guard the degenerate case.
    auc_val = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        auc=float(auc_val),
        threshold=float(threshold),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        specificity=float(specificity),
    )


# --------------------------------------------------------------------- threshold
def select_threshold_by_target_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.95,
) -> float:
    """Lowest-precision-cost threshold that still achieves ``target_recall``.

    Clinical screening prefers high sensitivity: among all thresholds meeting the
    recall floor, pick the one with the highest precision (fewest false alarms).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds)+1 points; align them.
    precision, recall = precision[:-1], recall[:-1]
    ok = recall >= target_recall
    if not ok.any():
        # Cannot reach the target — fall back to the max-recall threshold.
        return float(thresholds[int(np.argmax(recall))])
    best = np.argmax(np.where(ok, precision, -1.0))
    return float(thresholds[best])


def select_threshold_by_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> float:
    """Threshold minimizing expected cost given a FN/FP cost asymmetry."""
    y_true = np.asarray(y_true).astype(int)
    candidates = np.unique(y_prob)
    best_thr, best_cost = 0.5, float("inf")
    for thr in candidates:
        y_pred = (y_prob >= thr).astype(int)
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        cost = fn_cost * fn + fp_cost * fp
        if cost < best_cost:
            best_cost, best_thr = cost, float(thr)
    return best_thr


# ------------------------------------------------------------------------- plots
def plot_confusion_matrix(
    metrics: ClassificationMetrics,
    class_names: list[str],
    out_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = np.array([[metrics.tn, metrics.fp], [metrics.fn, metrics.tp]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title}\n{metrics.summary()}", fontsize=9)
    fig.tight_layout()
    _save(fig, out_path)


def plot_roc_curve(y_true, y_prob, out_path: str | Path, title: str = "ROC Curve") -> None:
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    _save(fig, out_path)


def plot_pr_curve(
    y_true, y_prob, out_path: str | Path, chosen_threshold: Optional[float] = None,
    title: str = "Precision-Recall Curve",
) -> None:
    import matplotlib.pyplot as plt

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(recall, precision, label="PR curve")
    if chosen_threshold is not None and len(thresholds):
        idx = int(np.searchsorted(thresholds, chosen_threshold))
        idx = min(idx, len(recall) - 1)
        ax.scatter(
            recall[idx], precision[idx], color="red", zorder=5,
            label=f"chosen thr = {chosen_threshold:.2f}",
        )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save(fig, out_path)


def _save(fig, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
