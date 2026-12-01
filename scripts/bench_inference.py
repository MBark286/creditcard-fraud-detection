#!/usr/bin/env python3
"""
Benchmark the pickle vs ONNX inference backends on the same machine.

Usage:
    poetry run python scripts/bench_inference.py
"""
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.services.inference_backend import OnnxBackend, PickleBackend

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
N_SINGLE_ITERATIONS = 1000
N_BATCH_ROWS = 1000
N_WARMUP = 20


def make_sample_df(feature_names: list[str], n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    return pd.DataFrame(rng.randn(n, len(feature_names)).astype(np.float32), columns=feature_names)


def time_single_predictions(backend, sample_row: pd.DataFrame, n: int) -> tuple[float, float]:
    """Returns (p50_ms, p99_ms) over n single-row predict_proba calls."""
    durations = []
    for _ in range(n):
        start = time.perf_counter()
        backend.predict_proba(sample_row)
        durations.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(durations, 50)), float(np.percentile(durations, 99))


def time_batch_prediction(backend, batch_df: pd.DataFrame) -> float:
    """Returns total ms for one predict_proba call over the whole batch."""
    start = time.perf_counter()
    backend.predict_proba(batch_df)
    return (time.perf_counter() - start) * 1000


def time_load_pickle() -> float:
    start = time.perf_counter()
    scaler = joblib.load(ARTIFACTS_DIR / "scaler.pkl")
    model = joblib.load(ARTIFACTS_DIR / "model_data.pkl")
    PickleBackend(scaler, model, [])
    return (time.perf_counter() - start) * 1000


def time_load_onnx() -> float:
    start = time.perf_counter()
    session = ort.InferenceSession(str(ARTIFACTS_DIR / "model.onnx"))
    OnnxBackend(session, [])
    return (time.perf_counter() - start) * 1000


def main() -> None:
    with open(ARTIFACTS_DIR / "feature_names.json") as f:
        feature_names = json.load(f)

    scaler = joblib.load(ARTIFACTS_DIR / "scaler.pkl")
    model = joblib.load(ARTIFACTS_DIR / "model_data.pkl")
    pickle_backend = PickleBackend(scaler, model, feature_names)

    session = ort.InferenceSession(str(ARTIFACTS_DIR / "model.onnx"))
    onnx_backend = OnnxBackend(session, feature_names)

    sample_row = make_sample_df(feature_names, 1)
    batch_df = make_sample_df(feature_names, N_BATCH_ROWS)

    # Warm-up: onnxruntime's first call is measurably slower than steady
    # state, and that first-touch cost is per input SHAPE (its execution
    # plan/allocator can grow on first seeing a new shape) — warm up both
    # the single-row and the batch shape, or the batch timing below would
    # silently absorb the batch shape's one-time cost.
    for backend in (pickle_backend, onnx_backend):
        for _ in range(N_WARMUP):
            backend.predict_proba(sample_row)
        backend.predict_proba(batch_df)

    results = {}
    for name, backend in (("pickle", pickle_backend), ("onnx", onnx_backend)):
        p50, p99 = time_single_predictions(backend, sample_row, N_SINGLE_ITERATIONS)
        batch_ms = time_batch_prediction(backend, batch_df)
        results[name] = {"p50_ms": p50, "p99_ms": p99, "batch_ms": batch_ms}

    # Re-loading the artifacts in this already-warm process: libraries are
    # imported and files are in the OS cache, so this is not a cold start.
    # Memory is not reported: both backends share one process, so a single
    # resident-memory reading cannot be attributed to either of them.
    results["pickle"]["load_ms"] = time_load_pickle()
    results["onnx"]["load_ms"] = time_load_onnx()

    print(f"\nMachine: {platform.platform()} / {platform.processor()}")
    print(f"Python: {platform.python_version()}")
    print(f"Single-prediction: {N_SINGLE_ITERATIONS} iterations. Batch: {N_BATCH_ROWS} rows.\n")

    rows = [
        ("Single p50 (ms)", "p50_ms", ".4f"),
        ("Single p99 (ms)", "p99_ms", ".4f"),
        ("Batch 1000 rows (ms)", "batch_ms", ".4f"),
        ("Artifact load, warm (ms)", "load_ms", ".4f"),
    ]
    header = f"{'Metric':<28} {'pickle':>12} {'onnx':>12}"
    print(header)
    print("-" * len(header))
    for label, key, fmt in rows:
        pickle_val = format(results["pickle"][key], fmt)
        onnx_val = format(results["onnx"][key], fmt)
        print(f"{label:<28} {pickle_val:>12} {onnx_val:>12}")


if __name__ == "__main__":
    main()
