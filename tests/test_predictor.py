import numpy as np
import pandas as pd
import pytest

from src.services.predictor import FraudPredictor


def test_parse_features_correct_count():
    features_str = " ".join(["0.1"] * 29)
    arr = FraudPredictor.parse_features(features_str, 29)
    assert arr.shape == (1, 29)


def test_parse_features_wrong_count_raises():
    with pytest.raises(ValueError, match="Expected 29 features"):
        FraudPredictor.parse_features("1 2 3", 29)


def test_parse_features_handles_commas():
    arr = FraudPredictor.parse_features(",".join(["1.0"] * 29), 29)
    assert arr.shape == (1, 29)
    assert np.allclose(arr, 1.0)


@pytest.mark.parametrize("bad_token", ["nan", "inf", "-inf", "Infinity"])
def test_parse_features_rejects_non_finite_tokens(bad_token):
    features = ["0.1"] * 28 + [bad_token]
    with pytest.raises(ValueError, match="finite"):
        FraudPredictor.parse_features(" ".join(features), 29)


@pytest.mark.parametrize(
    "probability,threshold,expected",
    [
        (0.1, 0.5, "LOW"),      # below threshold * 0.5 (0.25)
        (0.3, 0.5, "MEDIUM"),   # between threshold * 0.5 and threshold
        (0.5, 0.5, "HIGH"),     # at or above threshold
        (0.9, 0.5, "HIGH"),
        # Regression: with a high decision threshold (e.g. from an
        # aggressively SMOTE-balanced training set), risk bands must stay
        # relative to it rather than break against an absolute cutoff.
        (0.5, 0.95, "MEDIUM"),
        (0.3, 0.95, "LOW"),
        (0.97, 0.95, "HIGH"),
    ],
)
def test_get_risk_level(probability, threshold, expected):
    assert FraudPredictor.get_risk_level(probability, threshold) == expected


class _StubBackend:
    """Deterministic stand-in for an InferenceBackend (onnx or pickle)."""

    def __init__(self, feature_names, fixed_proba=0.7):
        self.feature_names = feature_names
        self._fixed_proba = fixed_proba

    def predict_proba(self, features_df: pd.DataFrame):
        return np.full(len(features_df), self._fixed_proba)


def test_predict_returns_expected_shape_and_types():
    features = np.zeros((1, 3))
    backend = _StubBackend(feature_names=["a", "b", "c"])
    result = FraudPredictor.predict(features, backend, threshold=0.5)
    assert result["prediction"] == 1
    assert result["probability"] == pytest.approx(0.7)
    assert result["risk_level"] == "HIGH"
    assert result["threshold"] == 0.5


def test_predict_batch_flags_missing_columns():
    df = pd.DataFrame({"a": [1.0], "b": [2.0]})
    backend = _StubBackend(feature_names=["a", "b", "c"])
    with pytest.raises(ValueError, match="Missing required columns"):
        FraudPredictor.predict_batch(df, backend, threshold=0.5)


def test_predict_batch_returns_one_result_per_row():
    df = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0], "c": [0.0, 0.0]})
    backend = _StubBackend(feature_names=["a", "b", "c"])
    results = FraudPredictor.predict_batch(df, backend, threshold=0.5)
    assert len(results) == 2
    assert [r["row"] for r in results] == [0, 1]
    assert all(r["prediction"] == 1 for r in results)


def test_predict_batch_rejects_nan_from_a_blank_csv_cell():
    # pandas parses a blank cell as NaN with no error of its own; a CSV
    # upload with one empty field must still be rejected before inference.
    df = pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 3.0], "c": [4.0, 5.0]})
    backend = _StubBackend(feature_names=["a", "b", "c"])
    with pytest.raises(ValueError, match="finite"):
        FraudPredictor.predict_batch(df, backend, threshold=0.5)


def test_predict_batch_rejects_infinite_values():
    df = pd.DataFrame({"a": [1.0, np.inf], "b": [2.0, 3.0], "c": [4.0, 5.0]})
    backend = _StubBackend(feature_names=["a", "b", "c"])
    with pytest.raises(ValueError, match="finite"):
        FraudPredictor.predict_batch(df, backend, threshold=0.5)
