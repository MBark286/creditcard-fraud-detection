"""
Centralized logging setup.
"""
import sys

from loguru import logger

from .config import settings


def setup_ml_logging(name: str = "MLTrainer"):
    """Setup logging for ML training."""
    logger.remove()  # Clear default handler

    # Console (colorato)
    logger.add(
        sys.stdout,
        format=settings.LOG_FORMAT,
        level=settings.LOG_LEVEL
    )

    # File (artifacts/training.log)
    logger.add(
        settings.ARTIFACTS_DIR / "training.log",
        rotation="1 week",
        retention="30 days",
        level="INFO"
    )

    return logger.bind(module=name)
