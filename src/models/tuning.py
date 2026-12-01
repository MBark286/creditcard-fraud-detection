"""
Optional hyperparameter search for the training pipeline.

Opt-in via `scripts/train_pipeline.py --tune`; the default training run
uses the values in training_config.py, which were found by this search.
It is a bounded random search (a laptop-feasible number of candidates),
not an exhaustive grid.
"""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split

from src.core import logger
from src.models.training_config import PRODUCTION_MODEL_PARAMS

PARAM_DISTRIBUTIONS: dict[str, list[int] | list[float]] = {
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
}

N_FOLDS = 3
# Share of each fold's training part held back for early stopping.
EARLY_STOPPING_FRACTION = 0.125


def cross_validate_candidate(X, y, params: dict, random_state: int) -> dict:
    """
    Score one hyperparameter candidate with stratified k-fold CV, training
    each fold exactly the way the production model is trained.

    For every fold, the training part is split again: SMOTE oversamples one
    piece, and early stopping watches the other (real, never resampled)
    piece. So each candidate stops at its own tree count, as the final
    model does, and the fold's held-out part is never seen by SMOTE, by
    early stopping or by the fit. Scored on PR-AUC (average precision), the
    metric the production model's early stopping also watches.
    """
    model_params = {**PRODUCTION_MODEL_PARAMS, **params, "random_state": random_state}
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=random_state)
    scores: list[float] = []
    trees: list[int] = []
    for fit_idx, held_out_idx in folds.split(X, y):
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X[fit_idx], y[fit_idx],
            test_size=EARLY_STOPPING_FRACTION, stratify=y[fit_idx], random_state=random_state,
        )
        X_res, y_res = SMOTE(random_state=random_state).fit_resample(X_fit, y_fit)
        model = xgb.XGBClassifier(**model_params)
        model.fit(X_res, y_res, eval_set=[(X_stop, y_stop)], verbose=False)
        proba = model.predict_proba(X[held_out_idx])[:, 1]
        scores.append(float(average_precision_score(y[held_out_idx], proba)))
        trees.append(int(model.best_iteration) + 1)
    return {
        **params,
        "pr_auc_mean": float(np.mean(scores)),
        "pr_auc_std": float(np.std(scores)),
        "pr_auc_per_fold": scores,
        "trees_per_fold": trees,
    }


def tune_hyperparameters(
    X_train,
    y_train,
    random_state: int,
    n_iter: int = 15,
    results_path: Path | None = None,
) -> dict:
    """
    Random search over max_depth/learning_rate on the training split only.

    n_estimators is not searched: early stopping picks the tree count for
    every candidate, under the same ceiling the production model uses.

    Args:
        X_train: Scaled training features (post scaler.fit_transform, pre-SMOTE)
        y_train: Training labels
        random_state: Seed for the candidate sampling, the folds and SMOTE
        n_iter: Number of random hyperparameter combinations to try
        results_path: If given, every candidate's CV scores are written
            there as JSON, best first

    Returns:
        Dict with just the searched params (max_depth, learning_rate),
        meant to be merged into TrainingConfig.model_params.
    """
    X = np.asarray(X_train)
    y = np.asarray(y_train)
    candidates = list(
        ParameterSampler(PARAM_DISTRIBUTIONS, n_iter=n_iter, random_state=random_state)
    )

    logger.info(
        f"Running hyperparameter search ({len(candidates)} candidates x {N_FOLDS}-fold CV)..."
    )
    results = []
    for i, params in enumerate(candidates, start=1):
        result = cross_validate_candidate(X, y, params, random_state)
        logger.info(
            f"[{i}/{len(candidates)}] {params}: PR-AUC {result['pr_auc_mean']:.4f} "
            f"+/- {result['pr_auc_std']:.4f}, trees {result['trees_per_fold']}"
        )
        results.append(result)

    results.sort(key=lambda r: r["pr_auc_mean"], reverse=True)
    if results_path is not None:
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

    best_params = {key: results[0][key] for key in PARAM_DISTRIBUTIONS}
    logger.success(f"Best params: {best_params} (mean PR-AUC={results[0]['pr_auc_mean']:.4f})")
    return best_params
