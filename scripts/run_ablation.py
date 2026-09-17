#!/usr/bin/env python3
"""
One-off ablation: SMOTE vs scale_pos_weight vs a plain logistic regression
baseline, plus calibration diagnostics (reliability diagram, Brier score)
for the two XGBoost variants.

Not part of the production training pipeline (scripts/train_pipeline.py)
— this is an analysis whose conclusions get written into the README, kept
here so the numbers are reproducible rather than just asserted.

Usage:
    poetry run python scripts/run_ablation.py --data artifacts/creditcard.csv
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import settings
from src.models.calibration import reliability_diagram_data
from src.models.evaluator import bootstrap_confidence_intervals, find_optimal_threshold
from src.models.features import create_features_pipeline
from src.models.preprocessor import load_and_split_data
from src.models.training_config import PRODUCTION_MODEL_PARAMS

# Imported, not duplicated: this ablation is about the imbalance-handling
# strategy, not re-tuning tree hyperparameters for each variant separately,
# and importing (rather than copying) the production values means this
# script can't silently claim "production defaults" after they've actually
# changed.
XGB_PARAMS = PRODUCTION_MODEL_PARAMS


def evaluate_variant(name, y_test, y_proba, threshold):
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        roc_auc_score,
    )

    y_pred = (y_proba >= threshold).astype(int)
    _tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    ci = bootstrap_confidence_intervals(y_test, y_proba, threshold)

    return {
        "name": name,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "brier_score": brier_score_loss(y_test, y_proba),
        "confidence_intervals": ci,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SMOTE vs scale_pos_weight vs baseline ablation")
    parser.add_argument("--data", type=str, default="artifacts/creditcard.csv")
    parser.add_argument("--output", type=str, default="artifacts")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(args.data)

    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    y_train_arr = y_train.to_numpy()
    y_val_arr = y_val.to_numpy()
    y_test_arr = y_test.to_numpy()

    results = []

    # --- Variant 1: SMOTE (the production approach) ---
    X_res, y_res = SMOTE(random_state=settings.RANDOM_STATE).fit_resample(X_train_s, y_train_arr)
    smote_model = xgb.XGBClassifier(**XGB_PARAMS)
    smote_model.fit(X_res, y_res, eval_set=[(X_val_s, y_val_arr)], verbose=False)
    smote_threshold = find_optimal_threshold(smote_model, X_val_s, y_val_arr)
    smote_proba = smote_model.predict_proba(X_test_s)[:, 1]
    results.append(evaluate_variant("SMOTE", y_test_arr, smote_proba, smote_threshold))

    # --- Variant 2: scale_pos_weight, no resampling ---
    n_pos = int(y_train_arr.sum())
    n_neg = len(y_train_arr) - n_pos
    scale_pos_weight = n_neg / n_pos
    spw_model = xgb.XGBClassifier(**XGB_PARAMS, scale_pos_weight=scale_pos_weight)
    spw_model.fit(X_train_s, y_train_arr, eval_set=[(X_val_s, y_val_arr)], verbose=False)
    spw_threshold = find_optimal_threshold(spw_model, X_val_s, y_val_arr)
    spw_proba = spw_model.predict_proba(X_test_s)[:, 1]
    spw_result = evaluate_variant("scale_pos_weight", y_test_arr, spw_proba, spw_threshold)
    spw_result["scale_pos_weight"] = scale_pos_weight
    results.append(spw_result)

    # --- Variant 3: plain logistic regression baseline ---
    baseline_model = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=settings.RANDOM_STATE
    )
    baseline_model.fit(X_train_s, y_train_arr)
    baseline_threshold = find_optimal_threshold(baseline_model, X_val_s, y_val_arr)
    baseline_proba = baseline_model.predict_proba(X_test_s)[:, 1]
    baseline_result = evaluate_variant(
        "logistic_regression_baseline", y_test_arr, baseline_proba, baseline_threshold
    )
    results.append(baseline_result)

    # --- Reliability diagram: SMOTE vs scale_pos_weight vs baseline ---
    plt.figure(figsize=(7, 7))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration", alpha=0.5)
    variants = [
        ("SMOTE", smote_proba),
        ("scale_pos_weight", spw_proba),
        ("Logistic regression", baseline_proba),
    ]
    for name, proba in variants:
        mean_pred, observed, bin_counts = reliability_diagram_data(y_test_arr, proba, n_bins=10)
        # No connecting line: with few non-empty bins (logistic regression's
        # predicted probabilities barely spread above the bin floor on this
        # data), a line trailing off near the origin reads as a rendering
        # glitch rather than the real finding it is. Marker size scaled by
        # bin_counts, plus an explicit n= label, shows directly how much
        # data actually supports each point instead.
        sizes = 30 + 400 * (bin_counts / bin_counts.max())
        scatter = plt.scatter(
            mean_pred, observed, s=sizes, alpha=0.85, edgecolor="white", linewidth=0.5,
            label=name, zorder=5,
        )
        color = scatter.get_facecolor()[0]
        for x, y, n in zip(mean_pred, observed, bin_counts, strict=True):
            plt.annotate(
                f"n={n}", (x, y), textcoords="offset points", xytext=(6, 4),
                fontsize=6, color=color,
            )
    plt.xlabel("Mean predicted probability (per log-spaced bin)")
    plt.ylabel("Observed fraud rate")
    plt.title("Reliability Diagram: Imbalance-Handling Strategy vs Calibration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    reliability_path = output_dir / "reliability_diagram.png"
    plt.savefig(reliability_path, dpi=300, bbox_inches="tight")
    plt.close()

    results_path = output_dir / "ablation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\nAblation results (held-out test split):\n")
    header = (
        f"{'Variant':<30} {'Thresh':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} "
        f"{'PR-AUC':>8} {'Brier':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<30} {r['threshold']:>8.4f} {r['precision']:>8.3f} "
            f"{r['recall']:>8.3f} {r['f1']:>8.3f} {r['pr_auc']:>8.3f} {r['brier_score']:>8.5f}"
        )
    print(f"\nscale_pos_weight used: {scale_pos_weight:.1f}")
    print(f"Reliability diagram saved to {reliability_path}")
    print(f"Full results saved to {results_path}")


if __name__ == "__main__":
    main()
