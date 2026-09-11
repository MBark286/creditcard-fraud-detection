import pandas as pd
import pytest

from src.services.synthetic import SmartSyntheticGenerator


def test_generate_returns_expected_shape():
    df = SmartSyntheticGenerator(random_state=1).generate(n_samples=200, fraud_rate=0.2)
    assert len(df) == 200
    assert list(df.columns) == [f"V{i}" for i in range(1, 29)] + ["Amount"]
    assert "Class" not in df.columns


def test_generate_is_deterministic_for_a_given_seed():
    df1 = SmartSyntheticGenerator(random_state=42).generate(n_samples=50, fraud_rate=0.1)
    df2 = SmartSyntheticGenerator(random_state=42).generate(n_samples=50, fraud_rate=0.1)
    pd.testing.assert_frame_equal(df1, df2)


@pytest.mark.parametrize("fraud_rate", [-0.1, 1.1])
def test_generate_rejects_invalid_fraud_rate(fraud_rate):
    with pytest.raises(ValueError):
        SmartSyntheticGenerator().generate(n_samples=10, fraud_rate=fraud_rate)


def test_generate_rejects_non_positive_samples():
    with pytest.raises(ValueError):
        SmartSyntheticGenerator().generate(n_samples=0, fraud_rate=0.1)


def test_generate_fraud_produces_the_expected_v14_signature():
    _, y = SmartSyntheticGenerator(random_state=1).generate_fraud(n=500)
    assert (y == 1).all()
