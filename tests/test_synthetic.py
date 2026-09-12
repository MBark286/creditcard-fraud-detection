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


def test_generate_fraud_labels_all_rows_as_fraud():
    _, y = SmartSyntheticGenerator(random_state=1).generate_fraud(n=500)
    assert (y == 1).all()


def test_generate_fraud_produces_the_expected_v14_signature():
    X, _ = SmartSyntheticGenerator(random_state=1).generate_fraud(n=500)
    # V14 is column index 13; fraud rows should skew strongly negative there.
    assert X[:, 13].mean() < -5.0


def test_generate_with_labels_keeps_features_and_labels_aligned():
    """
    Regression test: generate_with_labels() used to regenerate X and y
    independently after generate() had already advanced the RNG state,
    so the returned Class column didn't correspond to the actual feature
    rows. This checks the fraud-pattern columns (V14, V4) are consistent
    with each row's own label, not just that labels exist.
    """
    df = SmartSyntheticGenerator(random_state=7).generate_with_labels(
        n_samples=300, fraud_rate=0.2
    )
    fraud_rows = df[df["Class"] == 1]
    normal_rows = df[df["Class"] == 0]

    assert len(fraud_rows) > 0 and len(normal_rows) > 0
    # Fraud rows should show the fraud signature (very negative V14);
    # normal rows should not, on average.
    assert fraud_rows["V14"].mean() < -5.0
    assert normal_rows["V14"].mean() > -2.0
