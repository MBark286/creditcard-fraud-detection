"""
Tests for the training pipeline (src/models/).

Uses a small synthetic dataset (via SmartSyntheticGenerator) instead of the
real ~150MB Kaggle CSV, so these run in CI without any external data. This
is also the test that would have caught the historical SMOTE/Pipeline
AttributeError and the evaluator's IndexError risk.
"""
import json

import joblib
import numpy as np
import pytest
from sklearn.metrics import precision_recall_curve

from src.models.evaluator import evaluate_model, find_optimal_threshold
from src.models.features import create_features_pipeline
from src.models.onnx_export import export_onnx
from src.models.preprocessor import load_and_split_data
from src.models.trainer import train_model
from src.models.training_config import Config
from src.models.tuning import PARAM_DISTRIBUTIONS, tune_hyperparameters
from src.services.synthetic import SmartSyntheticGenerator

FAST_PARAMS = {
    "n_estimators": 20,
    "learning_rate": 0.3,
    "max_depth": 3,
    "random_state": 42,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 5,
    "verbosity": 0,
}


@pytest.fixture()
def synthetic_csv(tmp_path):
    df = SmartSyntheticGenerator(random_state=1).generate_with_labels(
        n_samples=400, fraud_rate=0.15
    )
    # Add a Time column, matching the raw Kaggle CSV shape (must be dropped).
    df.insert(0, "Time", np.arange(len(df)))
    path = tmp_path / "synthetic.csv"
    df.to_csv(path, index=False)
    return path


def test_load_and_split_data_drops_time_and_stratifies(synthetic_csv):
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(
        str(synthetic_csv), test_size=0.2, val_size=0.1
    )

    assert "Time" not in X_train.columns
    assert list(X_train.columns) == [f"V{i}" for i in range(1, 29)] + ["Amount"]

    n_total = len(X_train) + len(X_val) + len(X_test)
    assert n_total == 400
    # Stratification should keep the fraud rate roughly similar across splits.
    for y in (y_train, y_val, y_test):
        assert 0.05 < y.mean() < 0.25


def test_create_features_pipeline_scales_amount_and_passes_v_columns_through(synthetic_csv):
    X_train, _, _, _, _, _ = load_and_split_data(str(synthetic_csv))

    scaler = create_features_pipeline()
    X_scaled = scaler.fit_transform(X_train)

    feature_names = list(scaler.get_feature_names_out())
    amount_idx = feature_names.index("Amount")
    v1_idx = feature_names.index("V1")

    # Amount should be standardized (mean ~0, std ~1); V1 passed through unchanged.
    assert X_scaled[:, amount_idx].mean() == pytest.approx(0, abs=1e-6)
    assert X_scaled[:, amount_idx].std() == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(X_scaled[:, v1_idx], X_train["V1"].to_numpy())


def test_train_model_produces_a_working_classifier(tmp_path, synthetic_csv):
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(str(synthetic_csv))
    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    from imblearn.over_sampling import SMOTE
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_s, y_train)

    model_path = tmp_path / "model.pkl"
    train_model(X_res, y_res, X_val_s, y_val, FAST_PARAMS, model_path)

    assert model_path.exists()
    reloaded = joblib.load(model_path)
    proba = reloaded.predict_proba(scaler.transform(X_test))[:, 1]
    assert proba.shape == (len(X_test),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_evaluate_model_reports_at_the_given_threshold_not_a_searched_one(tmp_path):
    """
    Regression test for the threshold-leakage bug: evaluate_model() used to
    search precision_recall_curve() on the TEST set itself and report
    metrics at whatever threshold that search found — meaning the reported
    numbers were biased by having tuned a hyperparameter (the threshold) on
    the same data used to evaluate it. evaluate_model() must now take a
    threshold as an argument and report metrics AT THAT THRESHOLD, not
    search for a different (better-looking) one.
    """

    class _StubModel:
        def predict_proba(self, X):
            # Fixed probabilities: 0.9 for the first two rows, 0.1 for the
            # rest — chosen so different thresholds give different, easily
            # hand-computed confusion matrices.
            proba = np.array([0.9, 0.9, 0.1, 0.1, 0.1])
            return np.column_stack([1 - proba, proba])

    X_test = np.zeros((5, 3))
    y_test = np.array([1, 0, 1, 0, 0])

    # An arbitrary, deliberately non-optimal threshold — evaluate_model must
    # honor it exactly rather than silently substituting a searched one.
    threshold = 0.5
    metrics = evaluate_model(
        _StubModel(), X_test, y_test, threshold, tmp_path / "metrics.json", tmp_path / "pr.png"
    )

    # At threshold 0.5: predictions are [1, 1, 0, 0, 0] vs actual [1, 0, 1, 0, 0]
    # -> tp=1 (row 0), fp=1 (row 1), fn=1 (row 2), tn=2 (rows 3, 4).
    assert metrics["threshold"] == threshold
    assert metrics["confusion_matrix"] == {"tp": 1, "tn": 2, "fp": 1, "fn": 1}
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)


def test_evaluate_model_writes_expected_metrics_schema(tmp_path, synthetic_csv):
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(str(synthetic_csv))
    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    from imblearn.over_sampling import SMOTE
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_s, y_train)
    model = train_model(X_res, y_res, X_val_s, y_val, FAST_PARAMS, tmp_path / "model.pkl")

    threshold = find_optimal_threshold(model, X_val_s, y_val)
    metrics = evaluate_model(
        model, X_test_s, y_test, threshold, tmp_path / "metrics.json", tmp_path / "pr.png"
    )

    expected_keys = (
        "threshold", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "confusion_matrix", "confidence_intervals",
    )
    for key in expected_keys:
        assert key in metrics
    assert metrics["threshold"] == threshold
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert set(metrics["confusion_matrix"]) == {"tp", "tn", "fp", "fn"}
    assert set(metrics["confidence_intervals"]) == {
        "precision_ci95", "recall_ci95", "f1_ci95", "pr_auc_ci95",
    }
    for lo, hi in metrics["confidence_intervals"].values():
        assert 0.0 <= lo <= hi <= 1.0
    assert (tmp_path / "pr.png").exists()
    # Sanity: the synthetic fraud pattern is strongly separable, so a model
    # trained on it should do meaningfully better than random guessing.
    assert metrics["roc_auc"] > 0.8


@pytest.mark.parametrize(
    "y_val,proba",
    [
        # A single positive, perfectly separated: exercises the case the
        # original regression test intended to cover.
        (np.array([0, 0, 0, 1]), np.array([0.0, 0.0, 0.0, 1.0])),
        # Only two unique probability values across the whole validation
        # set -> precision_recall_curve() returns just 1 threshold but 2
        # precision/recall points, the sharpest version of the length
        # mismatch find_optimal_threshold has to handle correctly.
        (np.array([0, 1, 0, 1, 0, 1]), np.array([0.2, 0.2, 0.2, 0.9, 0.2, 0.9])),
        # No positives at all in y_val: every "recall" is undefined/0, so
        # every F1 score collapses to 0 and the tie-break behavior matters.
        (np.array([0, 0, 0, 0]), np.array([0.1, 0.4, 0.6, 0.9])),
    ],
)
def test_find_optimal_threshold_picks_a_real_threshold_on_edge_case_curves(y_val, proba):
    """
    Regression test for the evaluator's IndexError risk: precision_recall_curve()
    returns one MORE precision/recall point than threshold (its last point,
    precision=1/recall=0, has no corresponding threshold). find_optimal_threshold()
    must discard that extra point before picking an index into `thresholds` —
    dropping the `precision[:-1], recall[:-1]` slicing in src/models/evaluator.py
    would misalign the two arrays for these inputs.

    Checked directly against the real thresholds sklearn returns for each
    input, rather than a single hand-picked case: a fixed example can pass
    by coincidence (verified: the single-positive case above does NOT
    actually exercise the out-of-bounds index, since the curve's synthetic
    last point never wins the argmax), so the meaningful assertion is that
    the returned threshold is always one of the genuine candidates.
    """

    class _FixedProbaModel:
        def predict_proba(self, X):
            return np.column_stack([1 - proba, proba])

    X_val = np.zeros((len(y_val), 3))
    _, _, real_thresholds = precision_recall_curve(y_val, proba)

    threshold = find_optimal_threshold(_FixedProbaModel(), X_val, y_val)

    assert 0.0 <= threshold <= 1.0
    assert len(real_thresholds) == 0 or threshold in real_thresholds


def test_config_paths_match_what_the_api_loader_expects(tmp_path):
    cfg = Config(artifacts_dir=str(tmp_path))
    assert cfg.model_path.name == "model_data.pkl"
    assert cfg.scaler_path.name == "scaler.pkl"
    assert cfg.feature_names_path.name == "feature_names.json"
    assert cfg.metrics_path.name == "metrics.json"
    assert tmp_path.exists()


def test_full_pipeline_runs_end_to_end_on_synthetic_data(tmp_path, synthetic_csv):
    """
    Full training pipeline, start to finish, on synthetic data. This is the
    test that would have caught the historical bug where SMOTE inside a
    Pipeline whose last step wasn't a sampler made fit_resample()
    unavailable, breaking the pipeline before it ever produced a model.
    """
    from imblearn.over_sampling import SMOTE

    cfg = Config(artifacts_dir=str(tmp_path))
    cfg.model_params = FAST_PARAMS

    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(str(synthetic_csv))

    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_s, y_train)

    model = train_model(X_res, y_res, X_val_s, y_val, cfg.model_params, cfg.model_path)
    threshold = find_optimal_threshold(model, X_val_s, y_val)
    metrics = evaluate_model(
        model, X_test_s, y_test, threshold, cfg.metrics_path, cfg.pr_curve_path
    )

    assert cfg.model_path.exists()
    assert cfg.metrics_path.exists()
    assert metrics["roc_auc"] > 0.8


def test_tune_hyperparameters_returns_a_valid_choice_from_the_search_space(synthetic_csv):
    X_train, _, _, y_train, _, _ = load_and_split_data(str(synthetic_csv))
    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)

    # n_iter kept small so this test runs in a couple seconds, not minutes.
    best = tune_hyperparameters(X_train_s, y_train, random_state=42, n_iter=3)

    assert set(best) == {"max_depth", "learning_rate"}
    assert best["max_depth"] in PARAM_DISTRIBUTIONS["clf__max_depth"]
    assert best["learning_rate"] in PARAM_DISTRIBUTIONS["clf__learning_rate"]


def test_export_onnx_produces_a_graph_matching_the_pickle_model(tmp_path, synthetic_csv):
    """
    Exports a small model trained on synthetic data and checks the ONNX
    graph agrees with the pickle model it was converted from — the same
    property tests/test_onnx_parity.py checks against the real production
    artifacts, exercised here on a fast synthetic model so it runs in CI
    without needing artifacts/model.onnx to already exist.
    """
    import onnxruntime as ort

    from src.services.inference_backend import OnnxBackend, PickleBackend

    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(str(synthetic_csv))
    feature_names = list(X_train.columns)

    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    from imblearn.over_sampling import SMOTE
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train_s, y_train)
    model = train_model(X_res, y_res, X_val_s, y_val, FAST_PARAMS, tmp_path / "model.pkl")
    threshold = find_optimal_threshold(model, X_val_s, y_val)

    onnx_path = tmp_path / "model.onnx"
    meta_path = tmp_path / "model_meta.json"
    export_onnx(scaler, model, feature_names, threshold, onnx_path, meta_path)

    assert onnx_path.exists()
    assert meta_path.exists()

    with open(meta_path) as f:
        meta = json.load(f)
    expected_keys = {
        "onnx_sha256", "trained_at", "threshold", "feature_names",
        "target_opset", "library_versions",
    }
    assert expected_keys <= set(meta)
    assert meta["threshold"] == threshold
    assert meta["feature_names"] == feature_names

    pickle_backend = PickleBackend(scaler, model, feature_names)
    onnx_backend = OnnxBackend(ort.InferenceSession(str(onnx_path)), feature_names)

    pickle_proba = pickle_backend.predict_proba(X_test[feature_names])
    onnx_proba = onnx_backend.predict_proba(X_test[feature_names])
    assert np.abs(pickle_proba - onnx_proba).max() < 1e-4
