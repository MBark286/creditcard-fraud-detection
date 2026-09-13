"""
Application configuration and settings.
Centralizes all hardcoded values, paths, and environment variables.
"""
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings with environment variable support.

    All settings can be overridden via environment variables or .env file.
    Example: ARTIFACTS_DIR=/custom/path python -m src.api.app
    """

    # ===== PROJECT METADATA =====
    PROJECT_NAME: str = "Credit Card Fraud Detection API"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "XGBoost-powered credit card fraud detection system"

    # ===== PATHS (relative to project root) =====
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
    STATIC_DIR: Path = BASE_DIR / "static"

    # Model artifacts
    MODEL_PATH: Path = ARTIFACTS_DIR / "model_data.pkl"
    SCALER_PATH: Path = ARTIFACTS_DIR / "scaler.pkl"
    ONNX_MODEL_PATH: Path = ARTIFACTS_DIR / "model.onnx"
    MODEL_META_PATH: Path = ARTIFACTS_DIR / "model_meta.json"
    FEATURE_NAMES_PATH: Path = ARTIFACTS_DIR / "feature_names.json"
    METRICS_PATH: Path = ARTIFACTS_DIR / "metrics.json"

    # "onnx" is the default serving backend: a declarative, inspectable
    # format instead of a pickle tied to exact Python/xgboost/sklearn
    # versions. "pickle" is the documented fallback if ONNX ever fails to
    # load — see ModelState.load_artifacts() in src/api/dependencies.py.
    INFERENCE_BACKEND: Literal["onnx", "pickle"] = "onnx"

    # ===== MODEL SETTINGS =====
    DEFAULT_THRESHOLD: float = 0.42
    # Risk bands are relative to the model's decision threshold (loaded from
    # metrics.json at startup), not an absolute score — the F1-optimal
    # threshold shifts with training data/hyperparameters and can land
    # anywhere in (0, 1), so a fixed cutoff like 0.80 would silently break.
    MEDIUM_RISK_RATIO: float = 0.5  # score >= threshold * this ratio => MEDIUM
    N_FEATURES: int = 29  # Expected number of input features

    # ===== API SETTINGS =====
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    # Wide open on purpose: this demo has no auth and no private data, and a
    # portfolio demo needs to be callable from wherever it's shown (a local
    # frontend during dev, the deployed demo's own domain, someone poking at
    # it from the browser console). Before deploying anything with real users
    # or private data, replace "*" with the exact allowed origin(s), e.g.
    # ["https://creditcard-fraud-detection.onrender.com"].
    CORS_ORIGINS: list[str] = ["*"]

    # ===== SYNTHETIC DATA GENERATION =====
    MIN_SAMPLES: int = 10
    MAX_SAMPLES: int = 100_000
    MIN_FRAUD_RATE: float = 0.001  # 0.1%
    MAX_FRAUD_RATE: float = 1.0  # 100%
    DEFAULT_FRAUD_RATE: float = 0.1
    DEFAULT_SAMPLES: int = 1000
    RANDOM_STATE: int = 42

    # ===== LOGGING =====
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,  # Allow lowercase env vars
    )


settings = Settings()
