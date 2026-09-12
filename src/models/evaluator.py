"""
Model evaluation and metrics computation.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from src.core import logger


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    metrics_path: Path,
    roc_curve_path: Path,
) -> dict:
    """
    Evaluate the trained model on the held-out test set and save metrics.

    Computes ROC-AUC, an F1-optimal decision threshold, and the confusion
    matrix at that threshold. Also saves an ROC curve plot.

    Args:
        model: Trained XGBoost model
        X_test: Test features
        y_test: Test labels
        metrics_path: Where to save the metrics JSON
        roc_curve_path: Where to save the ROC curve plot

    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("Evaluating model")

    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    logger.info(f"ROC-AUC: {roc_auc:.4f}")

    # precision_recall_curve returns one fewer threshold than precision/recall
    # (the last point has no corresponding threshold) — drop it before argmax
    # to avoid indexing past the end of `thresholds`.
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    precision, recall = precision[:-1], recall[:-1]

    f1_scores = np.where(
        (precision + recall) > 0,
        2 * (precision * recall) / (precision + recall + 1e-12),
        0.0,
    )
    optimal_idx = int(np.argmax(f1_scores))
    optimal_threshold = float(thresholds[optimal_idx])

    y_pred = (y_proba >= optimal_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "threshold": optimal_threshold,
        "precision": float(precision[optimal_idx]),
        "recall": float(recall[optimal_idx]),
        "f1": float(f1_scores[optimal_idx]),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        },
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Fraud Detection Model")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(roc_curve_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"ROC curve saved to {roc_curve_path}")

    return metrics
