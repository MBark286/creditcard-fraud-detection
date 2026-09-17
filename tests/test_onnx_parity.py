"""
Parity between the pickle and ONNX inference backends.

Runs against the real committed artifacts (artifacts/model_data.pkl,
scaler.pkl, model.onnx) and a fixture built by
scripts/build_parity_fixture.py from the real test split
(tests/fixtures/test_split_sample.npz, committed - no need for the 150MB
Kaggle CSV in CI): a uniform random sample of that split, plus every row
where the two backends' probabilities actually diverge past a small
floor, so the fixture can't accidentally avoid the only rows that would
fail this test. The fixture also stores reference probabilities from the
pickle backend at the time it was built, so this doubles as a regression
test against a silent behavior change in xgboost/scikit-learn on an
upgrade - not just pickle-vs-onnx agreement.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pytest

from src.services.inference_backend import OnnxBackend, PickleBackend

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "test_split_sample.npz"
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"

# Both backends emit float32 (XGBClassifier.predict_proba and the ONNX
# graph alike), so this is not a float32-vs-float64 rounding gap - the
# divergence comes from the converted tree graph taking a different
# branch than the original model on a small number of rows, see the
# README's "Model artifact & runtime parity" section. Set from the
# measured worst case on the real held-out test split (max 0.078657,
# see scripts/build_parity_fixture.py's output), not an assumed noise
# floor, with headroom above it. No row in the fixture, or anywhere in
# the full test split, comes within an order of magnitude of flipping a
# decision at the real threshold (~0.998) - see
# test_onnx_and_pickle_agree_on_every_decision below, the assertion that
# actually matters for what a user of the API experiences.
PROBABILITY_ATOL = 0.08

# Recorded when the fixture was last built - not itself a pass/fail gate,
# but a growth alarm: if a retrain or a library upgrade pushes the real
# divergence meaningfully past this, re-run
# scripts/build_parity_fixture.py and update this constant, rather than
# silently absorbing a bigger gap into PROBABILITY_ATOL above.
REFERENCE_MAX_DIVERGENCE = 0.078657


@pytest.fixture(scope="module")
def fixture_data():
    data = np.load(FIXTURE_PATH, allow_pickle=True)
    # str(...) matters: numpy's unicode string type isn't recognized the
    # same way plain str is by some scikit-learn internals (ColumnTransformer
    # ends up treating the column names as absent, not as themselves).
    feature_names = [str(name) for name in data["feature_names"]]
    import pandas as pd
    X = pd.DataFrame(data["X"], columns=feature_names)
    return X, data["y"], data["reference_proba"], feature_names


@pytest.fixture(scope="module")
def pickle_backend(fixture_data):
    _, _, _, feature_names = fixture_data
    scaler = joblib.load(ARTIFACTS_DIR / "scaler.pkl")
    model = joblib.load(ARTIFACTS_DIR / "model_data.pkl")
    return PickleBackend(scaler, model, feature_names)


@pytest.fixture(scope="module")
def onnx_backend(fixture_data):
    _, _, _, feature_names = fixture_data
    session = ort.InferenceSession(str(ARTIFACTS_DIR / "model.onnx"))
    return OnnxBackend(session, feature_names)


@pytest.fixture(scope="module")
def model_meta():
    with open(ARTIFACTS_DIR / "model_meta.json") as f:
        return json.load(f)


def test_fixture_has_no_missing_values(fixture_data):
    """
    Precondition the parity check below assumes: no NaNs. Some ONNX
    converter versions handle base_score/missing-value defaults
    differently — asserting this explicitly means a future dataset or
    fixture change that introduces NaNs fails loudly here, not silently
    inside the parity math.
    """
    X, _, _, _ = fixture_data
    assert not X.isna().any().any()


def test_pickle_backend_matches_recorded_reference_probabilities(fixture_data, pickle_backend):
    """
    Regression test: re-run the pickle backend on the fixture and compare
    against the probabilities recorded when the fixture was built. Catches
    a silent behavior change from an xgboost/scikit-learn upgrade, which
    the pickle-vs-onnx comparison alone wouldn't (both could drift
    together, or the fixture's own reference could just be stale).
    """
    X, _, reference_proba, _ = fixture_data
    fresh_proba = pickle_backend.predict_proba(X)
    max_diff = np.abs(fresh_proba - reference_proba).max()
    assert max_diff < 1e-9, (
        f"Pickle backend no longer reproduces the fixture's recorded probabilities "
        f"(max diff {max_diff}) — an xgboost/scikit-learn upgrade likely changed "
        f"behavior. Investigate before assuming this is safe to ignore."
    )


def test_onnx_matches_pickle_within_tolerance(fixture_data, pickle_backend, onnx_backend):
    X, _, _, _feature_names = fixture_data

    pickle_proba = pickle_backend.predict_proba(X)
    onnx_proba = onnx_backend.predict_proba(X)

    max_diff = np.abs(pickle_proba - onnx_proba).max()
    print(f"\nmax |p_pickle - p_onnx| = {max_diff:.2e} (tolerance: {PROBABILITY_ATOL:.0e})")

    assert max_diff < PROBABILITY_ATOL, (
        f"ONNX and pickle predictions diverge by {max_diff:.2e}, over the "
        f"{PROBABILITY_ATOL:.0e} tolerance - investigate the conversion, not the test."
    )
    assert max_diff < REFERENCE_MAX_DIVERGENCE * 1.5, (
        f"max divergence {max_diff:.2e} is more than 50% above the last recorded "
        f"reference ({REFERENCE_MAX_DIVERGENCE:.2e}) - re-run "
        f"scripts/build_parity_fixture.py and update REFERENCE_MAX_DIVERGENCE if this "
        f"is expected (e.g. after a retrain)."
    )


def test_onnx_and_pickle_agree_on_every_decision(
    fixture_data, pickle_backend, onnx_backend, model_meta
):
    """
    Probabilities can differ infinitesimally and still be fine (see the
    tolerance test above) — what actually matters for the API is that the
    fraud/not-fraud decision, at the real decision threshold, is identical
    100% of the time. The threshold comes from model_meta.json, never
    hardcoded here or in the service — see src/models/onnx_export.py.
    """
    X, _, _, _ = fixture_data
    threshold = model_meta["threshold"]

    pickle_decisions = pickle_backend.predict_proba(X) >= threshold
    onnx_decisions = onnx_backend.predict_proba(X) >= threshold

    disagreements = int((pickle_decisions != onnx_decisions).sum())
    assert disagreements == 0, (
        f"{disagreements}/{len(X)} rows disagree on the fraud decision at "
        f"threshold {threshold} between backends — this would mean the two "
        f"backends give users different fraud verdicts, not just slightly "
        f"different confidence numbers."
    )


def test_onnx_graph_input_names_match_training_feature_order(onnx_backend, model_meta):
    """
    A silent feature reorder wouldn't crash anything — a mismatched
    DataFrame would happily hand 29 floats to the graph in the wrong
    order and produce a confidently wrong prediction. This checks the
    ACTUAL ONNX graph's declared input names (not just that two metadata
    files happen to agree with each other), against the order recorded
    at training time.
    """
    graph_input_names = [i.name for i in onnx_backend._session.get_inputs()]
    assert graph_input_names == model_meta["feature_names"]
