"""
Configuration and constants for the training pipeline.

Artifact filenames must match what src.core.settings and the API's
ModelState.load_artifacts() expect, otherwise a freshly trained model
won't be loadable by the API.
"""

from pathlib import Path

from src.core import settings

# XGBoost is trained with early stopping, so this is a ceiling on how many
# trees it's allowed to try, not a target — early stopping decides the
# real count. src/models/tuning.py reuses this same ceiling for its search
# (rather than searching n_estimators itself) so a tuned model stops early
# under the same regime the hand-picked defaults do.
N_ESTIMATORS_CEILING = 300

# XGBoost hyperparameters. learning_rate/max_depth were found by `--tune`
# (RandomizedSearchCV, PR-AUC, 3-fold CV; see src/models/tuning.py) after
# fixing a bug where the search didn't account for early stopping — see
# the README's "Hyperparameter search" section for the before/after and
# confidence intervals. The one-off analysis scripts (scripts/run_ablation.py,
# scripts/run_temporal_split_comparison.py) import this directly rather than
# duplicating the literals, so they can't silently drift from production if
# these are ever retuned.
PRODUCTION_MODEL_PARAMS = {
    "n_estimators": N_ESTIMATORS_CEILING,
    "learning_rate": 0.2,
    "max_depth": 6,
    "random_state": settings.RANDOM_STATE,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 20,
    "verbosity": 0,
}


class Config:
    """Configuration for the training pipeline."""

    def __init__(self, artifacts_dir: str | None = None):
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else settings.ARTIFACTS_DIR
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Artifact filenames come from settings.*_PATH (via .name), the
        # same source src.api.dependencies.ModelState loads from, so
        # there is exactly one place declaring what each artifact is
        # called - this directory can still differ from settings'.
        self.model_path = self.artifacts_dir / settings.MODEL_PATH.name
        self.scaler_path = self.artifacts_dir / settings.SCALER_PATH.name
        self.onnx_path = self.artifacts_dir / settings.ONNX_MODEL_PATH.name
        self.onnx_meta_path = self.artifacts_dir / settings.MODEL_META_PATH.name
        self.feature_names_path = self.artifacts_dir / settings.FEATURE_NAMES_PATH.name
        self.metrics_path = self.artifacts_dir / settings.METRICS_PATH.name
        self.pr_curve_path = self.artifacts_dir / "pr_curve.png"

        self.model_params = dict(PRODUCTION_MODEL_PARAMS)
