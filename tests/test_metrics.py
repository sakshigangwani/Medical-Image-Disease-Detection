import numpy as np

from pneumonia.metrics import (
    compute_metrics,
    select_threshold_by_cost,
    select_threshold_by_target_recall,
)


def test_majority_baseline_row():
    """Always-pneumonia: recall 1.0, precision = prevalence, AUC undefined-but-0.5."""
    y_true = np.array([0, 0, 1, 1, 1, 1])  # 4/6 = 0.667 prevalence
    y_prob = np.ones_like(y_true, dtype=float)
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m.recall == 1.0
    assert np.isclose(m.precision, 4 / 6)
    assert m.auc == 0.5  # constant score cannot rank -> 0.5


def test_perfect_classifier():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m.recall == 1.0 and m.precision == 1.0 and m.auc == 1.0
    assert (m.tn, m.fp, m.fn, m.tp) == (2, 0, 0, 2)


def test_target_recall_threshold_achieves_floor():
    rng = np.random.default_rng(0)
    y_true = np.array([0] * 50 + [1] * 50)
    y_prob = np.concatenate([rng.uniform(0, 0.6, 50), rng.uniform(0.4, 1.0, 50)])
    thr = select_threshold_by_target_recall(y_true, y_prob, target_recall=0.9)
    m = compute_metrics(y_true, y_prob, threshold=thr)
    assert m.recall >= 0.9


def test_cost_threshold_prefers_recall_when_fn_expensive():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.3, 0.45, 0.55, 0.7])
    thr_cheap_fn = select_threshold_by_cost(y_true, y_prob, fn_cost=1, fp_cost=1)
    thr_costly_fn = select_threshold_by_cost(y_true, y_prob, fn_cost=100, fp_cost=1)
    # A very expensive FN pushes the threshold no higher than the cheap-FN case.
    assert thr_costly_fn <= thr_cheap_fn
