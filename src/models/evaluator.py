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

from src.core import logger, settings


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


def bootstrap_confidence_intervals(
    y_test: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    n_bootstrap: int = 1000,
    random_state: int = settings.RANDOM_STATE,
) -> dict:
    """
    Bootstrap 95% confidence intervals for precision, recall, F1, and
    PR-AUC, by resampling the test set (with replacement) n_bootstrap times.

    With only ~100 fraud cases in a test split this size, point estimates
    for these metrics are noisy — a difference like "83.7% vs 72.6%
    precision" between two models needs a confidence interval before it
    can be trusted as a real difference rather than sampling noise.

    Args:
        y_test: True labels
        y_proba: Predicted probabilities for the positive class
        threshold: Fixed decision threshold — held constant across
            resamples, not re-searched per resample
        n_bootstrap: Number of bootstrap resamples
        random_state: Seed for reproducibility

    Returns:
        Dict mapping each metric name to a [2.5th percentile, 97.5th
        percentile] pair, plus "n_bootstrap_effective": how many of the
        n_bootstrap resamples were actually usable (a resample with no
        positives, or all positives, is skipped - see below). A CI built
        from a small fraction of the requested resamples is real
        information about how thin the underlying data is; it stays
        visible in the returned dict instead of being silently absorbed
        into a normal-looking interval.

    Raises:
        ValueError: if every resample was degenerate, which numpy's
            percentile would otherwise fail on with an opaque IndexError
            on an empty array - this means y_test has too few positives
            (or is all positives) for n_bootstrap resamples of this size
            to ever land a mix of both classes.
    """
    y_test = np.asarray(y_test)
    y_proba = np.asarray(y_proba)
    rng = np.random.RandomState(random_state)
    n = len(y_test)

    precisions, recalls, f1s, pr_aucs = [], [], [], []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        yt, yp = y_test[idx], y_proba[idx]
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue  # degenerate resample (no positives, or all positives) — skip

        pred = (yp >= threshold).astype(int)
        tp = int(((pred == 1) & (yt == 1)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        pr_aucs.append(average_precision_score(yt, yp))

    if not precisions:
        raise ValueError(
            f"cannot bootstrap confidence intervals: no resample contained both classes "
            f"(y_test has {int(y_test.sum())} positives out of {n} rows)"
        )

    def percentile_range(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    return {
        "precision_ci95": percentile_range(precisions),
        "recall_ci95": percentile_range(recalls),
        "f1_ci95": percentile_range(f1s),
        "pr_auc_ci95": percentile_range(pr_aucs),
        "n_bootstrap_effective": len(precisions),
    }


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

    confidence_intervals = bootstrap_confidence_intervals(y_test, y_proba, threshold)
    logger.info(f"95% CI (bootstrap): {confidence_intervals}")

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
        "confidence_intervals": confidence_intervals,
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {metrics_path}")

    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    baseline = float(y_test.mean())
    plt.figure(figsize=(8, 6))
    plt.plot(recall_curve, precision_curve, label=f"PR curve (AP = {pr_auc:.3f})")
    # The curve's sharp precision collapse (recall ~0.72 to ~0.95) is real
    # model behavior at this class imbalance, not something to hide with a
    # zoom — but a reader has no way to tell where production actually
    # operates on it without this marker.
    plt.scatter(
        [recall], [precision], color="red", zorder=5,
        label=f"Production threshold ({threshold:.3f})",
    )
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
