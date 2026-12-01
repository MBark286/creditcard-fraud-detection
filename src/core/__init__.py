"""
Core module: configuration and logging.
"""
from .config import Settings, settings
from .logging import setup_logging

# Setup default logger per API (console + file)
logger = setup_logging(name="FraudSentinel")

__all__ = [
    "Settings",
    "logger",
    "settings",
    "setup_logging",
]
