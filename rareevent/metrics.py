"""Evaluation metrics for imbalanced classification."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Precision among the ``k`` highest-scoring samples."""
    if k <= 0:
        return 0.0
    idx = np.argsort(scores)[::-1][:k]
    return float(y_true[idx].mean())


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return the (threshold, F1) that maximises F1 on the precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    if len(thresholds) == 0:
        return 0.5, 0.0
    best = int(np.argmax(f1[:-1]))
    return float(thresholds[best]), float(f1[best])


def compute_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    n_pos = int(y_true.sum())
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision_at_n_pos": precision_at_k(y_true, scores, max(n_pos, 1)),
        "n_positive": n_pos,
        "n_total": int(len(y_true)),
    }
