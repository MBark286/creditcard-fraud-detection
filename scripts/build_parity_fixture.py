#!/usr/bin/env python3
"""
Builds tests/fixtures/test_split_sample.npz - the fixture tests/test_onnx_parity.py
runs against instead of the full ~150MB Kaggle CSV, so parity checks run in
CI with no external data.

The fixture is a uniform random sample of the real held-out test split (a
uniform sample naturally reflects the real ~0.17% fraud rate, unlike a
fraud-enriched one) plus every row on the FULL test split whose
pickle-vs-ONNX probability actually diverges past a small floor, labeled as
a deliberate inclusion rather than part of the sample. A pure uniform
sample this size would almost certainly miss those rows entirely (they are
a fraction of a percent of the test split), which is exactly how the
fixture this replaces ended up measuring a parity number that could not
fail: it excluded the only rows where the two backends actually disagree.

Usage:
    poetry run python scripts/build_parity_fixture.py --data artifacts/creditcard.csv
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import settings
from src.models.preprocessor import load_and_split_data
from src.services.inference_backend import OnnxBackend, PickleBackend

N_UNIFORM_SAMPLE = 500
# Rows above this are included regardless of the uniform sample - see the
# module docstring. Set well below the smallest divergence the audit that
# prompted this script found meaningful (1e-4), so the fixture keeps some
# margin of moderately-divergent rows around the ones that actually matter.
DIVERGENCE_FLOOR = 1e-5


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the ONNX parity test fixture")
    parser.add_argument("--data", type=str, default="artifacts/creditcard.csv")
    parser.add_argument(
        "--artifacts", type=str, default="artifacts", help="Where model/scaler live"
    )
    parser.add_argument(
        "--output", type=str, default="tests/fixtures/test_split_sample.npz"
    )
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts)
    scaler = joblib.load(artifacts_dir / "scaler.pkl")
    model = joblib.load(artifacts_dir / "model_data.pkl")

    with open(artifacts_dir / "feature_names.json") as f:
        feature_names = json.load(f)

    session = ort.InferenceSession(str(artifacts_dir / "model.onnx"))

    pickle_backend = PickleBackend(scaler, model, feature_names)
    onnx_backend = OnnxBackend(session, feature_names)

    _, _, X_test, _, _, y_test = load_and_split_data(args.data)
    X_test = X_test[feature_names]

    pickle_proba = pickle_backend.predict_proba(X_test)
    onnx_proba = onnx_backend.predict_proba(X_test)
    diff = np.abs(pickle_proba - onnx_proba)

    rng = np.random.RandomState(settings.RANDOM_STATE)
    n = len(X_test)
    uniform_idx = rng.choice(n, size=min(N_UNIFORM_SAMPLE, n), replace=False)
    divergent_idx = np.where(diff > DIVERGENCE_FLOOR)[0]

    print(f"Test split: {n} rows, {int(y_test.sum())} fraud")
    print(f"Uniform sample: {len(uniform_idx)} rows")
    print(f"Divergent rows (|p_pickle - p_onnx| > {DIVERGENCE_FLOOR:.0e}): {len(divergent_idx)}")
    print(f"Max divergence on the full test split: {diff.max():.6f}")

    combined_idx = np.sort(np.union1d(uniform_idx, divergent_idx))
    print(f"Combined fixture size (deduplicated): {len(combined_idx)} rows")

    X_fixture = X_test.iloc[combined_idx].reset_index(drop=True)
    y_fixture = y_test.to_numpy()[combined_idx]
    reference_proba = pickle_proba[combined_idx]
    is_divergent_inclusion = np.isin(combined_idx, divergent_idx)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        X=X_fixture.to_numpy(dtype=np.float32),
        y=y_fixture,
        reference_proba=reference_proba.astype(np.float32),
        feature_names=np.array(feature_names),
        is_divergent_inclusion=is_divergent_inclusion,
    )
    print(
        f"\nFixture saved to {output_path} ({len(combined_idx)} rows, "
        f"{int(y_fixture.sum())} fraud, {int(is_divergent_inclusion.sum())} "
        f"deliberately-included divergent rows)"
    )


if __name__ == "__main__":
    main()
