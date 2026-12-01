"""
Dependency injection and global state management.
"""
import json
from pathlib import Path

import joblib

from src.core import logger, settings
from src.services import InferenceBackend, OnnxBackend, PickleBackend


class ModelState:
    """Global state container for the loaded inference backend."""

    def __init__(self):
        self.backend: InferenceBackend | None = None
        self.backend_name: str | None = None  # "onnx" or "pickle", whichever actually loaded
        self.feature_names: list | None = None
        # Set from metrics.json by load_artifacts; there is no fallback
        # value, because a threshold not chosen for this model would make
        # every decision meaningless.
        self.threshold: float | None = None
        self.metrics: dict = {}
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self.backend is not None and self.threshold is not None

    def load_artifacts(self, artifacts_dir: str | None = None):
        """
        Load the configured inference backend (settings.INFERENCE_BACKEND,
        "onnx" by default) from disk, falling back to the pickle backend
        if the ONNX artifact is missing or fails to load — the ONNX
        conversion pipeline (skl2onnx + onnxmltools's XGBoost converter) is
        known to be version-sensitive, so a broken environment shouldn't
        take the whole API down when a working pickle fallback exists.
        """
        artifacts_path = Path(artifacts_dir) if artifacts_dir else settings.ARTIFACTS_DIR

        # Filenames come from settings.*_PATH (via .name), not repeated
        # literals, so there's one place that says what each artifact is
        # actually called - artifacts_path is still whatever directory
        # this call was given, default or overridden.
        feature_names_path = artifacts_path / settings.FEATURE_NAMES_PATH.name
        metrics_path = artifacts_path / settings.METRICS_PATH.name

        logger.info(f"Loading model artifacts from {artifacts_path}")

        try:
            with open(feature_names_path) as f:
                self.feature_names = json.load(f)
            logger.info(f"Feature names loaded: {len(self.feature_names)} features")

            with open(metrics_path) as f:
                self.metrics = json.load(f)
                self.threshold = float(self.metrics["threshold"])
            logger.info(f"Threshold loaded: {self.threshold:.4f}")
        except (FileNotFoundError, KeyError) as e:
            logger.error(f"Failed to load artifacts: {e}")
            raise

        if settings.INFERENCE_BACKEND == "onnx":
            try:
                self.backend = self._load_onnx_backend(artifacts_path)
                self.backend_name = "onnx"
                logger.success("ONNX inference backend loaded")
            except Exception as e:
                logger.warning(f"ONNX backend failed to load ({e}); falling back to pickle")
                self.backend = self._load_pickle_backend(artifacts_path)
                self.backend_name = "pickle"
        else:
            self.backend = self._load_pickle_backend(artifacts_path)
            self.backend_name = "pickle"

        self._loaded = True
        logger.success(f"All artifacts loaded successfully (backend: {self.backend_name})")

    def _load_pickle_backend(self, artifacts_path: Path) -> PickleBackend:
        assert self.feature_names is not None  # set by load_artifacts before this is called
        model = joblib.load(artifacts_path / settings.MODEL_PATH.name)
        scaler = joblib.load(artifacts_path / settings.SCALER_PATH.name)
        return PickleBackend(scaler, model, self.feature_names)

    def _load_onnx_backend(self, artifacts_path: Path) -> OnnxBackend:
        assert self.feature_names is not None  # set by load_artifacts before this is called
        import onnxruntime as ort

        session = ort.InferenceSession(str(artifacts_path / settings.ONNX_MODEL_PATH.name))
        return OnnxBackend(session, self.feature_names)


model_state = ModelState()


def get_model_state() -> ModelState:
    """Dependency injection function for FastAPI."""
    return model_state
