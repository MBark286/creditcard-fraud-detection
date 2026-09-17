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
from src.models.training_config import N_ESTIMATORS_CEILING

PARAM_DISTRIBUTIONS: dict[str, list[int] | list[float]] = {
    "clf__max_depth": [3, 4, 5, 6, 7],
    "clf__learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
}


def tune_hyperparameters(X_train, y_train, random_state: int, n_iter: int = 15) -> dict:
    """
    Search for max_depth/learning_rate, scored on PR-AUC (average_precision)
    — consistent with why the default config uses eval_metric="aucpr"
    rather than plain AUC (see training_config.py): with ~0.17% fraud,
    PR-AUC is far more sensitive to minority-class performance.

    n_estimators is deliberately NOT searched here. Early stopping isn't
    applied during this CV search (XGBoost's sklearn API needs a per-fold
    eval_set for that, which cross-validation doesn't cleanly provide), so
    every candidate here trains its full n_estimators regardless of
    overfitting — a different regime than the final model, which stops
    early (e.g. at 60 rounds out of a 300 ceiling with the hand-picked
    defaults). A learning_rate that looks good run to completion under CV
    can behave very differently once early stopping cuts it short in real
    training — searching n_estimators here would tune a parameter under
    a regime the final model never actually uses. n_estimators is instead
    fixed at TrainingConfig's ceiling (N_ESTIMATORS_CEILING) and left
    untouched — early stopping decides the real count exactly as it does
    for the hand-picked defaults.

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
        Dict with just the searched params (max_depth, learning_rate),
        meant to be merged into TrainingConfig.model_params. n_estimators,
        early_stopping_rounds, eval_metric, random_state, and verbosity
        are left untouched — they aren't tuned here.
    """
    pipeline = Pipeline([
        ("smote", SMOTE(random_state=random_state)),
        (
            "clf",
            xgb.XGBClassifier(
                n_estimators=N_ESTIMATORS_CEILING,
                random_state=random_state,
                verbosity=0,
            ),
        ),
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
