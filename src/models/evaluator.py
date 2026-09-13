"""
Threshold selection and model evaluation.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

from src.core import logger


def find_optimal_threshold(model, X_val: np.ndarray, y_val: np.ndarray) -> float:
    """
    Find the F1-optimal decision threshold on the VALIDATION set.

    This must never run on the test set: searching for the threshold that
    maximizes F1 and then reporting precision/recall/F1 at that same
    threshold on the same data is leakage — the reported numbers would be
    optimistically biased by having tuned a hyperparameter (the decision
    threshold) against the exact data used to evaluate it. The validation
    split (already used for early stopping) is the right place for this
    search; the test split stays untouched until evaluate_model() reports
    metrics at whatever threshold this function returns.

    Args:
        model: Trained classifier
        X_val: Validation features
        y_val: Validation labels

    Returns:
        The F1-optimal decision threshold, found on validation data only.
    """
    y_proba = model.predict_proba(X_val)[:, 1]

    # precision_recall_curve returns one fewer threshold than precision/recall
    # (the last point has no corresponding threshold) — drop it before argmax
    # to avoid indexing past the end of `thresholds`.
    precision, recall, thresholds = precision_recall_curve(y_val, y_proba)
    precision, recall = precision[:-1], recall[:-1]

    f1_scores = np.where(
        (precision + recall) > 0,
        2 * (precision * recall) / (precision + recall + 1e-12),
        0.0,
    )
    optimal_idx = int(np.argmax(f1_scores))
    threshold = float(thresholds[optimal_idx])
    logger.info(f"Optimal threshold (from validation set): {threshold:.4f}")
    return threshold


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold: float,
    metrics_path: Path,
    pr_curve_path: Path,
) -> dict:
    """
    Evaluate the trained model on the held-out test set, at a threshold
    chosen beforehand on validation data (see find_optimal_threshold) —
    never searched on the test set itself.

    ROC-AUC and PR-AUC (average precision) are threshold-independent and
    computed directly on the test set. PR-AUC is the metric to actually
    trust here, not ROC-AUC: with ~0.17% fraud, ROC-AUC can look excellent
    even for a mediocre model, since the overwhelming number of true
    negatives dominates its false-positive-rate axis — the same reason
    training itself optimizes eval_metric="aucpr" (see training_config.py).
    ROC-AUC is still reported, since it's a standard, widely-understood
    number, but PR-AUC is the one that actually reflects how well the
    model separates the minority class.

    Args:
        model: Trained classifier
        X_test: Test features
        y_test: Test labels
        threshold: Decision threshold, from find_optimal_threshold()
        metrics_path: Where to save the metrics JSON
        pr_curve_path: Where to save the precision-recall curve plot

    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("Evaluating model")

    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    logger.info(f"ROC-AUC: {roc_auc:.4f}  PR-AUC: {pr_auc:.4f}")

    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    metrics = {
        "threshold": threshold,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": {
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        },
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    baseline = float(y_test.mean())
    plt.figure(figsize=(8, 6))
    plt.plot(recall_curve, precision_curve, label=f"PR curve (AP = {pr_auc:.3f})")
    plt.axhline(
        baseline, color="k", linestyle="--", label=f"Baseline (fraud rate = {baseline:.4f})"
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - Fraud Detection Model")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(pr_curve_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"PR curve saved to {pr_curve_path}")

    return metrics
