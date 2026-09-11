"""
Fraud prediction utility functions.
"""
from typing import Dict, List

import numpy as np
import pandas as pd

from src.core import logger, settings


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
        model,
        scaler,
        feature_names: List[str],
        threshold: float,
    ) -> Dict:
        """
        Make a fraud prediction with proper preprocessing.

        `scaler` was fit on a DataFrame with named columns (see
        scripts/train_pipeline.py), so the raw input array must be
        rewrapped into a DataFrame with the same column names/order
        before calling `scaler.transform()`.
        """
        logger.debug(f"Making prediction for features shape {features_array.shape}")

        features_df = pd.DataFrame(features_array, columns=feature_names)
        features_scaled = scaler.transform(features_df)

        pred_proba = model.predict_proba(features_scaled)[0][1]

        prediction = 1 if pred_proba >= threshold else 0
        risk_level = FraudPredictor.get_risk_level(pred_proba, threshold)

        return {
            "prediction": int(prediction),
            "probability": float(pred_proba),
            "risk_level": risk_level,
            "threshold": float(threshold),
        }

    @staticmethod
    def predict_batch(
        df: pd.DataFrame,
        model,
        scaler,
        feature_names: List[str],
        threshold: float,
    ) -> List[Dict]:
        """
        Vectorized fraud prediction over a DataFrame of transactions.

        Args:
            df: DataFrame containing at least the columns in `feature_names`
            model: Trained classifier
            scaler: Fitted preprocessing transformer
            feature_names: Expected input columns, in order
            threshold: Decision threshold

        Returns:
            List of per-row result dicts: row, probability, prediction, risk_level
        """
        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        features_scaled = scaler.transform(df[feature_names])
        probabilities = model.predict_proba(features_scaled)[:, 1]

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
