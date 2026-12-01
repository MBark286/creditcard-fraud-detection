"""
Centralized logging setup.
"""
import sys

from loguru import logger

from .config import settings


def setup_logging(name: str = "FraudSentinel"):
    """Set up logging for both the API and the training scripts."""
    logger.remove()  # Clear default handler

    # Console
    logger.add(
        sys.stdout,
        format=settings.LOG_FORMAT,
        level=settings.LOG_LEVEL
    )

    # File (artifacts/fraud_detection.log) — best-effort: importing this module
    # (directly or via src.core) must not crash the whole process just
    # because ARTIFACTS_DIR isn't writable (e.g. a read-only container).
    # Console logging above still works either way.
    try:
        logger.add(
            settings.ARTIFACTS_DIR / "fraud_detection.log",
            rotation="1 week",
            retention="30 days",
            level="INFO"
        )
    except OSError as e:
        logger.warning(f"File logging disabled, could not open fraud_detection.log: {e}")

    return logger.bind(module=name)
