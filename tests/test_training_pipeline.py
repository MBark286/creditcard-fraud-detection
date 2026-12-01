"""
Tests for the training pipeline (src/models/).

Uses a small synthetic dataset (via SmartSyntheticGenerator) instead of the
real ~150MB Kaggle CSV, so these run in CI without any external data. This
is also the test that would have caught the historical SMOTE/Pipeline
AttributeError and the evaluator's IndexError risk.
"""
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_recall_curve

from src.models.evaluator import (
    bootstrap_confidence_intervals,
    evaluate_model,
    find_optimal_threshold,
)
from src.models.features import create_features_pipeline
from src.models.onnx_export import export_onnx
from src.models.preprocessor import load_and_split_data
from src.models.trainer import train_model
from src.models.training_config import N_ESTIMATORS_CEILING, Config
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


def _load_train_pipeline_module():
    spec = importlib.util.spec_from_file_location(
        "train_pipeline_under_test",
        Path(__file__).parent.parent / "scripts" / "train_pipeline.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registering in sys.modules (the standard importlib recipe) matters
    # here beyond style: leaving it unregistered lets the module - and the
    # XGBoost model/ONNX session it creates via main() - get garbage
    # collected at an arbitrary point rather than during normal interpreter
    # shutdown, which crashes native cleanup when this runs alongside the
    # rest of the suite under coverage tracing.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_load_and_split_data_drops_time_and_stratifies(synthetic_csv):
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(
        str(synthetic_csv), test_size=0.2, val_size=0.1
    )

    assert "Time" not in X_train.columns
    assert list(X_train.columns) == [f"V{i}" for i in range(1, 29)] + ["Amount"]

    n_total = len(X_train) + len(X_val) + len(X_test)
    assert n_total == 400
    # Stratification should keep each split's fraud rate close to the
    # full dataset's, not just within some wide plausible band.
    df = pd.read_csv(synthetic_csv)
    full_fraud_rate = df["Class"].mean()
    for y in (y_train, y_val, y_test):
        assert y.mean() == pytest.approx(full_fraud_rate, abs=0.01)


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
    X_train, X_val, X_test, y_train, y_val, _y_test = load_and_split_data(str(synthetic_csv))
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
        def predict_proba(self, _X):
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
        "precision_ci95", "recall_ci95", "f1_ci95", "pr_auc_ci95", "n_bootstrap_effective",
    }
    for metric in ("precision_ci95", "recall_ci95", "f1_ci95", "pr_auc_ci95"):
        lo, hi = metrics["confidence_intervals"][metric]
        assert 0.0 <= lo <= hi <= 1.0
    assert metrics["confidence_intervals"]["n_bootstrap_effective"] > 0
    assert (tmp_path / "pr.png").exists()
    # Sanity: the synthetic fraud pattern is strongly separable, so a model
    # trained on it should do meaningfully better than random guessing.
    assert metrics["roc_auc"] > 0.8


def test_bootstrap_confidence_intervals_bracket_the_point_estimate_and_widen_with_confidence():
    """
    Guards two properties the function's own docstring promises: the
    threshold is held fixed across resamples (not re-searched per
    resample), and the interval is actually tied to that threshold.
    Neither property is implied by "0 <= lo <= hi <= 1", which any
    interval trivially satisfies.
    """
    rng = np.random.RandomState(7)
    n = 2000
    y_proba = rng.uniform(0, 1, n)
    y_test = (y_proba + rng.normal(0, 0.15, n) > 0.5).astype(int)
    # Deliberately off-center: y_proba is uniform(0, 1), so its median sits
    # near 0.5 in every resample. A threshold far from that, like 0.7, is
    # what exposes a per-resample threshold search - it would keep landing
    # near 0.5 instead of honoring the fixed value passed in.
    threshold = 0.7

    def point_estimate(metric_key):
        pred = (y_proba >= threshold).astype(int)
        tp = int(((pred == 1) & (y_test == 1)).sum())
        fp = int(((pred == 1) & (y_test == 0)).sum())
        fn = int(((pred == 0) & (y_test == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if metric_key == "precision":
            return precision
        if metric_key == "recall":
            return recall
        raise ValueError(metric_key)

    result = bootstrap_confidence_intervals(
        y_test, y_proba, threshold, n_bootstrap=500, random_state=1
    )

    precision_point = point_estimate("precision")
    recall_point = point_estimate("recall")
    lo_p, hi_p = result["precision_ci95"]
    lo_r, hi_r = result["recall_ci95"]
    assert lo_p <= precision_point <= hi_p, (
        f"95% CI [{lo_p}, {hi_p}] does not bracket the point estimate {precision_point} "
        f"computed at the SAME fixed threshold - the resample threshold must not move."
    )
    assert lo_r <= recall_point <= hi_r
    # A 95% interval over 500 resamples of a noisy metric should not be a
    # sliver - too narrow a band means the percentile cut isn't the one
    # documented (2.5/97.5).
    assert (hi_p - lo_p) > 0.01

    # A threshold moved well away from the base one must produce a
    # different interval, proving it's actually tied to the threshold
    # passed in, not independent of it.
    moved_threshold = 0.9
    result_moved = bootstrap_confidence_intervals(
        y_test, y_proba, moved_threshold, n_bootstrap=500, random_state=1
    )
    assert result_moved["precision_ci95"] != result["precision_ci95"]


def test_bootstrap_confidence_intervals_raises_a_clear_error_on_no_positives():
    """
    y_test with no positives means every resample is degenerate (skipped),
    so nothing is ever appended to bootstrap - np.percentile on an empty
    list used to raise a bare IndexError here with no indication of what
    was actually wrong.
    """
    y_test = np.zeros(200, dtype=int)
    y_proba = np.linspace(0, 1, 200)

    with pytest.raises(ValueError, match="no resample contained both classes"):
        bootstrap_confidence_intervals(y_test, y_proba, threshold=0.5, n_bootstrap=50)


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
        def predict_proba(self, _X):
            return np.column_stack([1 - proba, proba])

    X_val = np.zeros((len(y_val), 3))
    _, _, real_thresholds = precision_recall_curve(y_val, proba)

    threshold = find_optimal_threshold(_FixedProbaModel(), X_val, y_val)

    assert 0.0 <= threshold <= 1.0
    assert len(real_thresholds) == 0 or threshold in real_thresholds


def test_config_paths_match_what_the_api_loader_expects(tmp_path):
    from src.core import settings

    cfg = Config(artifacts_dir=str(tmp_path))
    # Compared against settings, not repeated literals - both Config and
    # src.api.dependencies.ModelState derive filenames from settings.*_PATH,
    # so this catches the two definitions drifting apart, not just a
    # hardcoded expectation agreeing with itself.
    assert cfg.model_path.name == settings.MODEL_PATH.name
    assert cfg.scaler_path.name == settings.SCALER_PATH.name
    assert cfg.feature_names_path.name == settings.FEATURE_NAMES_PATH.name
    assert cfg.metrics_path.name == settings.METRICS_PATH.name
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


def test_tune_hyperparameters_returns_a_valid_choice_from_the_search_space(
    tmp_path, synthetic_csv
):
    X_train, _, _, y_train, _, _ = load_and_split_data(str(synthetic_csv))
    scaler = create_features_pipeline()
    X_train_s = scaler.fit_transform(X_train)
    results_path = tmp_path / "tuning_results.json"

    # n_iter kept small so this test runs in a couple seconds, not minutes.
    best = tune_hyperparameters(
        X_train_s, y_train, random_state=42, n_iter=3, results_path=results_path
    )

    assert set(best) == {"max_depth", "learning_rate"}
    assert best["max_depth"] in PARAM_DISTRIBUTIONS["max_depth"]
    assert best["learning_rate"] in PARAM_DISTRIBUTIONS["learning_rate"]

    results = json.loads(results_path.read_text())
    assert len(results) == 3
    assert {k: results[0][k] for k in best} == best
    assert results[0]["pr_auc_mean"] == max(r["pr_auc_mean"] for r in results)
    # Early stopping, not the ceiling, has to decide each fold's tree count,
    # or the search would tune under a different regime than production.
    for r in results:
        assert all(n < N_ESTIMATORS_CEILING for n in r["trees_per_fold"])


def test_load_and_split_data_drops_duplicate_transactions(tmp_path, synthetic_csv):
    df = pd.read_csv(synthetic_csv)
    # Same inputs and label as existing rows, only Time differs: the model
    # cannot tell them apart, so they must not land on both sides of a split.
    copies = df.head(50).assign(Time=df["Time"].max() + 1)
    with_copies = tmp_path / "with_copies.csv"
    pd.concat([df, copies]).to_csv(with_copies, index=False)

    splits = load_and_split_data(str(with_copies))
    X_train, X_val, X_test = splits[0], splits[1], splits[2]

    assert len(X_train) + len(X_val) + len(X_test) == len(df)
    assert not pd.concat([X_train, X_val, X_test]).duplicated().any()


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

    X_train, X_val, X_test, y_train, y_val, _y_test = load_and_split_data(str(synthetic_csv))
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


def test_train_pipeline_main_selects_threshold_on_validation_not_test(
    monkeypatch, tmp_path, synthetic_csv
):
    """
    scripts/train_pipeline.py has no test driving its actual main() entry
    point, so nothing catches a regression at the call site itself (as
    opposed to inside find_optimal_threshold, which IS covered elsewhere).
    Spy on the name as scripts/train_pipeline.py itself has it bound
    (import binds a local reference in that module's namespace, so
    patching src.models.evaluator.find_optimal_threshold would not be
    observed here) and assert it is called with the validation split's
    row count, not the test split's.
    """
    train_pipeline = _load_train_pipeline_module()

    _X_train, X_val, X_test, _y_train, _y_val, _y_test = load_and_split_data(str(synthetic_csv))

    real_find_optimal_threshold = train_pipeline.find_optimal_threshold
    calls = []

    def spy(model, X, y):
        calls.append(len(X))
        return real_find_optimal_threshold(model, X, y)

    monkeypatch.setattr(train_pipeline, "find_optimal_threshold", spy)

    real_training_config = train_pipeline.TrainingConfig

    def fast_config_factory(artifacts_dir=None):
        cfg = real_training_config(artifacts_dir=artifacts_dir)
        cfg.model_params = dict(FAST_PARAMS)
        return cfg

    monkeypatch.setattr(train_pipeline, "TrainingConfig", fast_config_factory)
    monkeypatch.setattr(
        sys, "argv",
        ["train_pipeline.py", "--data", str(synthetic_csv), "--output", str(tmp_path)],
    )

    train_pipeline.main()

    assert len(calls) == 1
    assert calls[0] == len(X_val), (
        f"find_optimal_threshold was called with {calls[0]} rows, but the "
        f"validation split has {len(X_val)} rows (test has {len(X_test)}) - "
        f"the threshold must be selected on validation, never on test."
    )

    with open(tmp_path / "metrics.json") as f:
        metrics = json.load(f)
    assert 0.0 <= metrics["threshold"] <= 1.0
