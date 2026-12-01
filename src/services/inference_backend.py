"""
Inference backends: a pickled scaler+XGBoost pair, or a single fused ONNX
graph — both behind the same predict_proba(features_df) interface.

Why this matters: the ONNX export bundles scaling and classification into
one graph (see scripts/train_pipeline.py), so there's no separate "scaler"
step to call on that path. Giving both backends the same one-call
interface means FraudPredictor and the API don't need to know or care
which backend is active, and the parity test (tests/test_onnx_parity.py)
compares the actual code path each one uses in production, not a stand-in
written just for the test.
"""

from typing import Protocol

import numpy as np
import pandas as pd


class InferenceBackend(Protocol):
    """Common interface both backends implement."""

    feature_names: list[str]

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """Return P(fraud) for each row, given the raw (unscaled) features."""
        ...


class PickleBackend:
    """Wraps the joblib-loaded scaler + XGBoost model behind one predict_proba()."""

    def __init__(self, scaler, model, feature_names: list[str]):
        self._scaler = scaler
        self._model = model
        self.feature_names = feature_names

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        scaled = self._scaler.transform(features_df[self.feature_names])
        return self._model.predict_proba(scaled)[:, 1]


class OnnxBackend:
    """
    Wraps an onnxruntime session for the fused scaler+model graph.

    The graph takes one named float32 input tensor per feature (not a
    single [N, 29] tensor) — the scaler's ColumnTransformer selects
    "Amount" by name internally, and skl2onnx needs a matching named input
    per column to resolve that at conversion time.
    """

    def __init__(self, session, feature_names: list[str]):
        self._session = session
        self.feature_names = feature_names

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        # One conversion to a float32 array, then a cheap column view per
        # input. Slicing the DataFrame once per feature (29 pandas selections
        # per call) used to cost more than the inference itself.
        values = features_df[self.feature_names].to_numpy(dtype=np.float32)
        inputs = {name: values[:, i : i + 1] for i, name in enumerate(self.feature_names)}
        _, probabilities = self._session.run(None, inputs)
        return np.asarray(probabilities)[:, 1]
