import numpy as np
import pandas as pd
import pytest

from src.services.predictor import FraudPredictor


def test_parse_features_correct_count():
    features_str = " ".join(["0.1"] * 29)
    arr = FraudPredictor.parse_features(features_str)
    assert arr.shape == (1, 29)


def test_parse_features_wrong_count_raises():
    with pytest.raises(ValueError, match="Expected 29 features"):
        FraudPredictor.parse_features("1 2 3")


def test_parse_features_handles_commas():
    arr = FraudPredictor.parse_features(",".join(["1.0"] * 29))
    assert arr.shape == (1, 29)
    assert np.allclose(arr, 1.0)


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
        (0.97, 0.95, "HIGH"),
    ],
)
def test_get_risk_level(probability, threshold, expected):
    assert FraudPredictor.get_risk_level(probability, threshold) == expected


class _StubModel:
    """Deterministic stand-in for a fitted classifier."""

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 0.3), np.full(n, 0.7)])


class _StubScaler:
    """Deterministic stand-in for a fitted ColumnTransformer/scaler."""

    def transform(self, df: pd.DataFrame):
        return df.to_numpy()


def test_predict_returns_expected_shape_and_types():
    features = np.zeros((1, 3))
    result = FraudPredictor.predict(
        features, _StubModel(), _StubScaler(), feature_names=["a", "b", "c"], threshold=0.5
    )
    assert result["prediction"] == 1
    assert result["probability"] == pytest.approx(0.7)
    assert result["risk_level"] == "HIGH"
    assert result["threshold"] == 0.5


def test_predict_batch_flags_missing_columns():
    df = pd.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        FraudPredictor.predict_batch(
            df, _StubModel(), _StubScaler(), feature_names=["a", "b", "c"], threshold=0.5
        )


def test_predict_batch_returns_one_result_per_row():
    df = pd.DataFrame({"a": [0.0, 0.0], "b": [0.0, 0.0], "c": [0.0, 0.0]})
    results = FraudPredictor.predict_batch(
        df, _StubModel(), _StubScaler(), feature_names=["a", "b", "c"], threshold=0.5
    )
    assert len(results) == 2
    assert [r["row"] for r in results] == [0, 1]
    assert all(r["prediction"] == 1 for r in results)
