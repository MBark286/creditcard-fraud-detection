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
    load_and_split_data,
    create_features_pipeline,
    train_model,
    evaluate_model,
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

    metrics = evaluate_model(model, X_test_trans, y_test, cfg.metrics_path, cfg.roc_curve_path)

    print("Training complete.")
    print(f"  Model:         {cfg.model_path}")
    print(f"  Scaler:        {cfg.scaler_path}")
    print(f"  Feature names: {cfg.feature_names_path}")
    print(f"  Metrics:       {cfg.metrics_path}")
    print(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
    print(f"  Threshold:     {metrics['threshold']:.4f}")
    print(f"  Precision:     {metrics['precision']:.4f}")
    print(f"  Recall:        {metrics['recall']:.4f}")


if __name__ == "__main__":
    main()
