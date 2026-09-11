"""
Configuration and constants for the training pipeline.

Artifact filenames must match what src.core.settings and the API's
ModelState.load_artifacts() expect, otherwise a freshly trained model
won't be loadable by the API.
"""

from pathlib import Path
from typing import Optional

from src.core import settings


class Config:
    """Configuration for the training pipeline."""

    def __init__(self, artifacts_dir: Optional[str] = None):
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else settings.ARTIFACTS_DIR
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Artifact paths (names must match src.core.settings)
        self.model_path = self.artifacts_dir / "model_data.pkl"
        self.scaler_path = self.artifacts_dir / "scaler.pkl"
        self.feature_names_path = self.artifacts_dir / "feature_names.json"
        self.metrics_path = self.artifacts_dir / "metrics.json"
        self.roc_curve_path = self.artifacts_dir / "roc_curve.png"

        # XGBoost hyperparameters (tunable)
        self.model_params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 5,
            "random_state": settings.RANDOM_STATE,
            "eval_metric": "aucpr",
            "early_stopping_rounds": 20,
            "verbosity": 0,
        }
