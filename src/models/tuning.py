"""
Optional hyperparameter search for the training pipeline.

Opt-in via `scripts/train_pipeline.py --tune` — the default training run
uses the hand-picked hyperparameters in training_config.py instead. This
is a bounded, laptop-feasible RandomizedSearchCV, not an exhaustive grid.
"""

import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src.core import logger

PARAM_DISTRIBUTIONS = {
    "clf__max_depth": [3, 4, 5, 6, 7],
    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "clf__n_estimators": [100, 200, 300, 400],
}


def tune_hyperparameters(X_train, y_train, random_state: int, n_iter: int = 15) -> dict:
    """
    Search for XGBoost hyperparameters, scored on PR-AUC (average_precision)
    — consistent with why the default config uses eval_metric="aucpr"
    rather than plain AUC (see training_config.py): with ~0.17% fraud,
    PR-AUC is far more sensitive to minority-class performance.

    SMOTE lives *inside* the cross-validated pipeline (not applied to
    X_train/y_train beforehand), so each fold's held-out portion is scored
    on real, non-resampled data — the same leakage concern that rules out
    applying SMOTE before the train/val/test split in the main pipeline.

    Args:
        X_train: Scaled training features (post scaler.fit_transform, pre-SMOTE)
        y_train: Training labels
        random_state: Seed for the search, SMOTE, and the CV folds
        n_iter: Number of random hyperparameter combinations to try

    Returns:
        Dict with just the searched params (max_depth, learning_rate,
        n_estimators), meant to be merged into TrainingConfig.model_params.
        early_stopping_rounds, eval_metric, random_state, and verbosity are
        left untouched — they aren't tuned here.
    """
    pipeline = Pipeline([
        ("smote", SMOTE(random_state=random_state)),
        ("clf", xgb.XGBClassifier(random_state=random_state, verbosity=0)),
    ])

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state),
        random_state=random_state,
        n_jobs=-1,
    )

    logger.info(f"Running hyperparameter search ({n_iter} candidates x 3-fold CV)...")
    search.fit(X_train, y_train)

    best_params = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
    logger.success(f"Best params: {best_params} (mean PR-AUC={search.best_score_:.4f})")

    return best_params
