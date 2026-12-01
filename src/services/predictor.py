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
    def parse_features(features_str: str, n_features: int) -> np.ndarray:
        """
        Parse a space/comma-separated feature string into a (1, n_features)
        array. n_features comes from the loaded model's feature list, so the
        expected count cannot drift from what the model was trained on.
        """
        features_str = features_str.replace(",", " ")
        # float() silently accepts "nan"/"inf"/"-inf" (and anything that
        # overflows to infinity) without raising, so a NaN/Inf token here
        # would otherwise reach the model as if it were valid data.
        features = [float(x.strip()) for x in features_str.split() if x.strip()]

        if len(features) != n_features:
            raise ValueError(f"Expected {n_features} features, got {len(features)}")

        if not all(np.isfinite(f) for f in features):
            raise ValueError("Features must all be finite numbers (no NaN/Infinity)")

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
        if df.empty:
            raise ValueError("CSV contains no data rows")

        missing = [c for c in backend.feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        feature_values = df[backend.feature_names]
        # A blank cell in the uploaded CSV is parsed by pandas as NaN with
        # no error of its own — reject it here rather than silently
        # feeding a non-finite value into the model.
        if not np.isfinite(feature_values.to_numpy(dtype=float)).all():
            raise ValueError(
                "Feature columns must all be finite numbers (no blank cells, NaN, or Infinity)"
            )

        probabilities = backend.predict_proba(feature_values)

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
