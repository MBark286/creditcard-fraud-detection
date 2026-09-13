"""
Fraud prediction utility functions.
"""

import numpy as np
import pandas as pd

from src.core import logger, settings
from src.services.inference_backend import InferenceBackend


class FraudPredictor:
    """Handles fraud prediction inference logic."""

    @staticmethod
    def parse_features(features_str: str) -> np.ndarray:
        """Parse features from string format."""
        features_str = features_str.replace(",", " ")
        features = [float(x.strip()) for x in features_str.split() if x.strip()]

        if len(features) != settings.N_FEATURES:
            raise ValueError(f"Expected {settings.N_FEATURES} features, got {len(features)}")

        return np.array(features).reshape(1, -1)

    @staticmethod
    def get_risk_level(probability: float, threshold: float) -> str:
        """
        Classify risk level based on fraud probability, relative to the
        model's decision threshold (HIGH = at or above it).
        """
        if probability >= threshold:
            return "HIGH"
        elif probability >= threshold * settings.MEDIUM_RISK_RATIO:
            return "MEDIUM"
        else:
            return "LOW"

    @staticmethod
    def predict(
        features_array: np.ndarray,
        backend: InferenceBackend,
        threshold: float,
    ) -> dict:
        """
        Make a fraud prediction, agnostic to which inference backend
        (onnx or pickle) is active — see src/services/inference_backend.py.
        """
        logger.debug(f"Making prediction for features shape {features_array.shape}")

        features_df = pd.DataFrame(features_array, columns=backend.feature_names)
        pred_proba = float(backend.predict_proba(features_df)[0])

        prediction = 1 if pred_proba >= threshold else 0
        risk_level = FraudPredictor.get_risk_level(pred_proba, threshold)

        return {
            "prediction": int(prediction),
            "probability": pred_proba,
            "risk_level": risk_level,
            "threshold": float(threshold),
        }

    @staticmethod
    def predict_batch(
        df: pd.DataFrame,
        backend: InferenceBackend,
        threshold: float,
    ) -> list[dict]:
        """
        Vectorized fraud prediction over a DataFrame of transactions.

        Args:
            df: DataFrame containing at least the columns in backend.feature_names
            backend: Active inference backend (onnx or pickle)
            threshold: Decision threshold

        Returns:
            List of per-row result dicts: row, probability, prediction, risk_level
        """
        missing = [c for c in backend.feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        probabilities = backend.predict_proba(df[backend.feature_names])

        results = []
        for row_idx, proba in enumerate(probabilities):
            proba = float(proba)
            results.append({
                "row": row_idx,
                "probability": proba,
                "prediction": int(proba >= threshold),
                "risk_level": FraudPredictor.get_risk_level(proba, threshold),
            })
        return results
