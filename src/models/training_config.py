"""
Configuration and constants for the training pipeline.

Artifact filenames must match what src.core.settings and the API's
ModelState.load_artifacts() expect, otherwise a freshly trained model
won't be loadable by the API.
"""

from pathlib import Path

from src.core import settings

# XGBoost is trained with early stopping on the validation split, so this
# is only a safety ceiling: it is set far above the tree count early
# stopping actually picks, so that early stopping, not this number, decides
# when training ends. (An earlier ceiling of 300 was itself the binding
# limit: training stopped at the cap with validation PR-AUC still rising.)
# src/models/tuning.py trains every candidate under this same regime.
N_ESTIMATORS_CEILING = 3000

# XGBoost hyperparameters. learning_rate/max_depth come from `--tune`
# (random search, PR-AUC, 3-fold CV on the training split with SMOTE and
# early stopping inside each fold; see src/models/tuning.py and
# artifacts/tuning_results.json). The one-off analysis scripts
# (scripts/run_ablation.py, scripts/run_temporal_split_comparison.py)
# import this directly rather than duplicating the literals, so they can't
# silently drift from production if these are ever retuned.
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
