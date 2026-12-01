#!/usr/bin/env python3
"""
Full training pipeline CLI for the credit card fraud detection project.

Usage:
    poetry run python scripts/train_pipeline.py \
        --data artifacts/creditcard.csv \
        --output artifacts
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
from imblearn.over_sampling import SMOTE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import settings
from src.models import (
    TrainingConfig,
    create_features_pipeline,
    evaluate_model,
    export_onnx,
    find_optimal_threshold,
    load_and_split_data,
    train_model,
    tune_hyperparameters,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection model")
    parser.add_argument(
        "--data",
        type=str,
        default="artifacts/creditcard.csv",
        help="Path to dataset CSV",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Directory where to save model artifacts (default: settings.ARTIFACTS_DIR)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help=(
            "Search max_depth/learning_rate (random search, PR-AUC, 3-fold "
            "CV on the training split, SMOTE and early stopping inside each "
            "fold) instead of using the defaults in TrainingConfig. Writes "
            "every candidate's scores to tuning_results.json."
        ),
    )
    args = parser.parse_args()

    cfg = TrainingConfig(artifacts_dir=args.output)

    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(args.data)

    # Input feature names/order (what a caller must provide) — the scaler
    # was fit on a DataFrame with these column names, so inference must
    # rebuild a DataFrame with the same names before calling scaler.transform().
    feature_names = list(X_train.columns)
    with open(cfg.feature_names_path, "w") as f:
        json.dump(feature_names, f)

    scaler = create_features_pipeline()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    if args.tune:
        best_params = tune_hyperparameters(
            X_train_scaled, y_train, settings.RANDOM_STATE,
            results_path=cfg.artifacts_dir / "tuning_results.json",
        )
        cfg.model_params.update(best_params)

    # SMOTE only on the training split, after scaling, never on val/test/inference.
    X_train_trans, y_train_trans = SMOTE(random_state=settings.RANDOM_STATE).fit_resample(
        X_train_scaled, y_train
    )
    X_val_trans, X_test_trans = X_val_scaled, X_test_scaled

    joblib.dump(scaler, cfg.scaler_path)

    model = train_model(
        X_train_trans, y_train_trans,
        X_val_trans, y_val,
        cfg.model_params,
        cfg.model_path,
    )

    # Threshold is chosen on validation, never on test — see find_optimal_threshold().
    threshold = find_optimal_threshold(model, X_val_trans, y_val)
    metrics = evaluate_model(
        model, X_test_trans, y_test, threshold, cfg.metrics_path, cfg.pr_curve_path
    )

    # How many trees early stopping kept, so it is visible in the artifacts
    # that the ceiling (N_ESTIMATORS_CEILING) did not decide it.
    metrics["n_trees"] = int(model.best_iteration) + 1
    with open(cfg.metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    export_onnx(scaler, model, feature_names, threshold, cfg.onnx_path, cfg.onnx_meta_path)

    print("Training complete.")
    if args.tune:
        print(f"  Tuned params:  {cfg.model_params}")
    print(f"  Model:         {cfg.model_path}")
    print(f"  Scaler:        {cfg.scaler_path}")
    print(f"  ONNX model:    {cfg.onnx_path}")
    print(f"  ONNX metadata: {cfg.onnx_meta_path}")
    print(f"  Feature names: {cfg.feature_names_path}")
    print(f"  Metrics:       {cfg.metrics_path}")
    print(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:        {metrics['pr_auc']:.4f}")
    print(f"  Threshold:     {metrics['threshold']:.4f}")
    print(f"  Precision:     {metrics['precision']:.4f}")
    print(f"  Recall:        {metrics['recall']:.4f}")
    print(f"  Trees:         {metrics['n_trees']}")


if __name__ == "__main__":
    main()
