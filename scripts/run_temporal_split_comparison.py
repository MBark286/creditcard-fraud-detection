#!/usr/bin/env python3
"""
One-off analysis: does the model's reported performance hold up on
genuinely "future" transactions, or is the stratified random split
flattering it?

A stratified random split shuffles all 284,807 transactions together
before splitting, so the model can end up trained on rows that occur
chronologically AFTER some of its own test rows. A fraud detector that
will run on tomorrow's transactions never gets to see tomorrow during
training — a temporal split (train on the earlier slice of `Time`, test
on the later slice) is the honest simulation of that. If performance
drops sharply under a temporal split, the random-split numbers elsewhere
in this project are optimistic.

Same XGBoost + SMOTE approach as production (src/models/trainer.py) is
used for both splits, so the split strategy is the only thing that
varies.

Usage:
    poetry run python scripts/run_temporal_split_comparison.py --data artifacts/creditcard.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import settings
from src.models.evaluator import bootstrap_confidence_intervals, find_optimal_threshold
from src.models.features import create_features_pipeline
from src.models.training_config import N_ESTIMATORS_CEILING

# Same hyperparameters as production and the SMOTE-vs-scale_pos_weight
# ablation (scripts/run_ablation.py) — isolates the split strategy as the
# only variable.
XGB_PARAMS = {
    "n_estimators": N_ESTIMATORS_CEILING,
    "learning_rate": 0.2,
    "max_depth": 6,
    "random_state": settings.RANDOM_STATE,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 20,
    "verbosity": 0,
}

TEST_SIZE = 0.2
VAL_SIZE = 0.1


def stratified_random_split(df: pd.DataFrame):
    X = df.drop(columns=["Class", "Time"])
    y = df["Class"]
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=settings.RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=settings.RANDOM_STATE,
        stratify=y_train_full,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def temporal_split(df: pd.DataFrame):
    """
    Sort by Time and cut chronologically: earliest 70% trains the model,
    the next 10% validates it, the last 20% (the "future") tests it. No
    shuffling, no stratification — whatever fraud rate each slice
    happens to contain is exactly what a deployed model would face.
    """
    df_sorted = df.sort_values("Time").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * (1 - TEST_SIZE - VAL_SIZE))
    val_end = int(n * (1 - TEST_SIZE))

    train_df = df_sorted.iloc[:train_end]
    val_df = df_sorted.iloc[train_end:val_end]
    test_df = df_sorted.iloc[val_end:]

    def xy(part: pd.DataFrame):
        return part.drop(columns=["Class", "Time"]), part["Class"]

    X_train, y_train = xy(train_df)
    X_val, y_val = xy(val_df)
    X_test, y_test = xy(test_df)
    return X_train, X_val, X_test, y_train, y_val, y_test


def run_variant(name: str, X_train, X_val, X_test, y_train, y_val, y_test) -> dict:
    y_train_arr, y_val_arr, y_test_arr = y_train.to_numpy(), y_val.to_numpy(), y_test.to_numpy()

    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    X_res, y_res = SMOTE(random_state=settings.RANDOM_STATE).fit_resample(X_train_s, y_train_arr)
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X_res, y_res, eval_set=[(X_val_s, y_val_arr)], verbose=False)

    threshold = find_optimal_threshold(model, X_val_s, y_val_arr)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test_arr, y_pred).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    ci = bootstrap_confidence_intervals(y_test_arr, y_proba, threshold)

    return {
        "name": name,
        "train_fraud_rate": float(y_train_arr.mean()),
        "val_fraud_rate": float(y_val_arr.mean()),
        "test_fraud_rate": float(y_test_arr.mean()),
        "threshold": threshold,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_test_arr, y_proba)),
        "pr_auc": float(average_precision_score(y_test_arr, y_proba)),
        "confidence_intervals": ci,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Temporal vs stratified random split comparison")
    parser.add_argument("--data", type=str, default="artifacts/creditcard.csv")
    parser.add_argument("--output", type=str, default="artifacts")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)

    random_parts = stratified_random_split(df)
    temporal_parts = temporal_split(df)

    results = [
        run_variant("stratified_random", *random_parts),
        run_variant("temporal", *temporal_parts),
    ]

    results_path = output_dir / "temporal_split_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\nSplit fraud rates (train / val / test):\n")
    for r in results:
        print(
            f"{r['name']:<20} {r['train_fraud_rate']:.4%} / "
            f"{r['val_fraud_rate']:.4%} / {r['test_fraud_rate']:.4%}"
        )

    print("\nTest-split performance:\n")
    header = (
        f"{'Split':<20} {'Thresh':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} "
        f"{'PR-AUC':>8} {'ROC-AUC':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<20} {r['threshold']:>8.4f} {r['precision']:>8.3f} "
            f"{r['recall']:>8.3f} {r['f1']:>8.3f} {r['pr_auc']:>8.3f} {r['roc_auc']:>8.3f}"
        )

    print("\nBootstrap 95% CIs:\n")
    for r in results:
        ci = r["confidence_intervals"]
        print(f"{r['name']}:")
        for metric in ("precision", "recall", "f1", "pr_auc"):
            lo, hi = ci[f"{metric}_ci95"]
            print(f"  {metric}: [{lo:.3f}, {hi:.3f}]")

    print(f"\nFull results saved to {results_path}")


if __name__ == "__main__":
    main()
