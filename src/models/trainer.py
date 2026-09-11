"""
XGBoost model training and serialization.
"""

import numpy as np
import xgboost as xgb
import joblib
from pathlib import Path
from typing import Any, Dict

from src.core import logger


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_params: Dict[str, Any],
    model_path: Path,
) -> xgb.XGBClassifier:
    """
    Train an XGBoost classifier on preprocessed features, with early
    stopping evaluated on a held-out validation split.

    Args:
        X_train: Training features (post-SMOTE, post-scaling)
        y_train: Training labels (balanced)
        X_val: Validation features (scaled, NOT resampled) used for early stopping
        y_val: Validation labels
        model_params: XGBoost hyperparameters (may include early_stopping_rounds)
        model_path: Path to save the trained model (joblib format)

    Returns:
        Trained XGBoost model
    """
    logger.info("Training XGBoost model")

    model = xgb.XGBClassifier(**model_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path} (best_iteration={model.best_iteration})")

    return model
