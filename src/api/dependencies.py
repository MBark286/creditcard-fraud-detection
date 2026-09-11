"""
Dependency injection and global state management.
"""
import json
from pathlib import Path
from typing import Optional

import joblib

from src.core import logger, settings


class ModelState:
    """Global state container for loaded model artifacts."""

    def __init__(self):
        self.model: Optional[object] = None
        self.scaler: Optional[object] = None
        self.feature_names: Optional[list] = None
        self.threshold: float = settings.DEFAULT_THRESHOLD
        self.metrics: dict = {}
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self.model is not None and self.scaler is not None

    def load_artifacts(self, artifacts_dir: Optional[str] = None):
        """Load model artifacts from disk."""
        artifacts_path = Path(artifacts_dir) if artifacts_dir else settings.ARTIFACTS_DIR

        model_path = artifacts_path / "model_data.pkl"
        scaler_path = artifacts_path / "scaler.pkl"
        feature_names_path = artifacts_path / "feature_names.json"
        metrics_path = artifacts_path / "metrics.json"

        logger.info(f"Loading model artifacts from {artifacts_path}")

        try:
            self.model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")

            self.scaler = joblib.load(scaler_path)
            logger.info(f"Scaler loaded from {scaler_path}")

            with open(feature_names_path, "r") as f:
                self.feature_names = json.load(f)
            logger.info(f"Feature names loaded: {len(self.feature_names)} features")

            with open(metrics_path, "r") as f:
                self.metrics = json.load(f)
                self.threshold = self.metrics.get("threshold", settings.DEFAULT_THRESHOLD)
            logger.info(f"Threshold loaded: {self.threshold:.4f}")

            self._loaded = True
            logger.success("All artifacts loaded successfully")

        except FileNotFoundError as e:
            logger.error(f"Failed to load artifacts: {e}")
            raise


model_state = ModelState()


def get_model_state() -> ModelState:
    """Dependency injection function for FastAPI."""
    return model_state
