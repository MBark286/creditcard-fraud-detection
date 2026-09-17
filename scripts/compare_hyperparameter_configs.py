#!/usr/bin/env python3
"""
One-off analysis: does the tuned hyperparameter configuration
(learning_rate=0.2, max_depth=6 - see training_config.py) actually beat
the hand-picked defaults it replaced (learning_rate=0.05, max_depth=5),
or is the apparent improvement just resampling noise?

Both configurations are trained identically to production (SMOTE on
train, early stopping against validation) and compared with bootstrap
confidence intervals computed on the VALIDATION split, not the held-out
test split. This comparison is what decides which configuration
training_config.py ships as the default - using the test split for that
decision would be the same leakage this project's README documents
having removed from the F1 threshold: it would bias the final held-out
report by tuning a choice (which configuration) against the exact data
used to report its performance. The test split is touched exactly once,
by scripts/train_pipeline.py, to report the winning configuration's
numbers - not here, to pick a winner.

Not part of the production training pipeline - this is an analysis
whose conclusion gets written into the README, kept here so the numbers
are reproducible rather than just asserted.

Usage:
    poetry run python scripts/compare_hyperparameter_configs.py --data artifacts/creditcard.csv
"""
import argparse
import json
import sys
from pathlib import Path

import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import settings
from src.models.evaluator import bootstrap_confidence_intervals, find_optimal_threshold
from src.models.features import create_features_pipeline
from src.models.preprocessor import load_and_split_data
from src.models.training_config import N_ESTIMATORS_CEILING, PRODUCTION_MODEL_PARAMS

PREVIOUS_DEFAULTS = {
    "n_estimators": N_ESTIMATORS_CEILING,
    "learning_rate": 0.05,
    "max_depth": 5,
    "random_state": settings.RANDOM_STATE,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 20,
    "verbosity": 0,
}

# Imported, not duplicated - see PREVIOUS_DEFAULTS above for why that
# matters here specifically: this script exists to compare against
# whatever production actually ships.
CURRENT_DEFAULTS = PRODUCTION_MODEL_PARAMS

CONFIGS = {
    "previous defaults (lr=0.05, depth=5)": PREVIOUS_DEFAULTS,
    "current defaults (lr=0.2, depth=6)": CURRENT_DEFAULTS,
}


def evaluate_on_validation(model, X_val_s, y_val_arr) -> dict:
    threshold = find_optimal_threshold(model, X_val_s, y_val_arr)
    y_proba = model.predict_proba(X_val_s)[:, 1]

    y_pred = (y_proba >= threshold).astype(int)
    _tn, fp, fn, tp = confusion_matrix(y_val_arr, y_pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    pr_auc = average_precision_score(y_val_arr, y_proba)

    ci = bootstrap_confidence_intervals(y_val_arr, y_proba, threshold)

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "confidence_intervals": ci,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare hyperparameter configurations on the validation split"
    )
    parser.add_argument("--data", type=str, default="artifacts/creditcard.csv")
    parser.add_argument("--output", type=str, default="artifacts")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, _X_test, y_train, y_val, _y_test = load_and_split_data(args.data)

    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    y_train_arr = y_train.to_numpy()
    y_val_arr = y_val.to_numpy()

    X_res, y_res = SMOTE(random_state=settings.RANDOM_STATE).fit_resample(X_train_s, y_train_arr)

    results = {}
    for label, params in CONFIGS.items():
        model = xgb.XGBClassifier(**params)
        model.fit(X_res, y_res, eval_set=[(X_val_s, y_val_arr)], verbose=False)
        results[label] = evaluate_on_validation(model, X_val_s, y_val_arr)

    results_path = output_dir / "hyperparameter_comparison.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\nHyperparameter configuration comparison (validation split, not test):\n")
    header = (
        f"{'Configuration':<38} {'Thresh':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'PR-AUC':>8}"
    )
    print(header)
    print("-" * len(header))
    for label, r in results.items():
        print(
            f"{label:<38} {r['threshold']:>8.4f} {r['precision']:>8.3f} "
            f"{r['recall']:>8.3f} {r['f1']:>8.3f} {r['pr_auc']:>8.3f}"
        )

    print("\nBootstrap 95% CIs (validation split):\n")
    for label, r in results.items():
        ci = r["confidence_intervals"]
        print(f"{label}:")
        for metric in ("precision", "recall", "f1", "pr_auc"):
            lo, hi = ci[f"{metric}_ci95"]
            print(f"  {metric}: [{lo:.3f}, {hi:.3f}]")

    print(f"\nFull results saved to {results_path}")


if __name__ == "__main__":
    main()
