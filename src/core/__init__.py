"""
Core module: configuration and logging.
"""
from .config import settings, Settings
from .logging import setup_ml_logging

# Setup default logger per API (console + file)
logger = setup_ml_logging(name="FraudSentinel")

__all__ = [
    "settings",
    "Settings",
    "setup_ml_logging",
    "logger",
]
