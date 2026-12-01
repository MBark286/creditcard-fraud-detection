"""
API route handlers.
"""

from io import BytesIO

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from src.core import logger, settings
from src.services import FraudPredictor, SmartSyntheticGenerator

from .dependencies import ModelState, get_model_state
from .schemas import (
    MAX_BATCH_ROWS,
    BatchPredictionResponse,
    BatchResult,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

router = APIRouter()

# Neither limit alone is enough: bytes-per-row varies by more than an
# order of magnitude depending on column values, so a byte cap without a
# row cap (or vice versa) still lets an adversarial or just-large upload
# through. Sized to keep peak memory for a batch request in the tens of
# megabytes, comfortable headroom under a 512MB instance even with a
# second request in flight. MAX_BATCH_ROWS lives in schemas.py because the
# CSV generator's ceiling uses it too.
MAX_BATCH_BYTES = 15 * 1024 * 1024


@router.get("/health", response_model=HealthResponse)
async def health_check(state: ModelState = Depends(get_model_state)):
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if state.is_loaded else "degraded",
        model_loaded=state.backend is not None,
        inference_backend=state.backend_name,
        threshold=state.threshold if state.is_loaded else None,
        medium_risk_ratio=settings.MEDIUM_RISK_RATIO,
        precision=state.metrics.get("precision"),
        recall=state.metrics.get("recall"),
        pr_auc=state.metrics.get("pr_auc"),
        roc_auc=state.metrics.get("roc_auc"),
    )


@router.post("/api/predict/single", response_model=PredictionResponse)
def predict_single(request: PredictionRequest, state: ModelState = Depends(get_model_state)):
    """
    Predict fraud for a single transaction.

    A plain (non-async) def: this body does no awaiting and is entirely
    CPU-bound (parsing, scaling, inference), so FastAPI runs it in its
    worker threadpool instead of inline on the event loop — an `async def`
    here would block every other in-flight request for the duration.
    """
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    assert state.backend is not None and state.threshold is not None  # guaranteed by is_loaded

    try:
        features_array = FraudPredictor.parse_features(
            request.features, len(state.backend.feature_names)
        )
        result = FraudPredictor.predict(features_array, state.backend, state.threshold)
        return PredictionResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from e


async def _read_capped(file: UploadFile, max_bytes: int) -> bytes:
    """
    Reads the upload in chunks, aborting as soon as it exceeds max_bytes,
    so a large or adversarial upload is never fully buffered into memory
    just to be rejected - a single `await file.read()` would defeat the
    point of having a cap at all.
    """
    chunks = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"CSV upload exceeds the {max_bytes // (1024 * 1024)}MB limit",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_and_predict_batch(raw: bytes, backend, threshold, max_rows: int) -> list[dict]:
    df = pd.read_csv(BytesIO(raw))
    if len(df) > max_rows:
        raise ValueError(f"CSV has {len(df)} rows, exceeding the {max_rows}-row batch limit")
    return FraudPredictor.predict_batch(df, backend, threshold)


@router.post("/api/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    file: UploadFile = File(...),
    state: ModelState = Depends(get_model_state),
):
    """
    Predict fraud for a CSV file of transactions (columns: V1-V28, Amount).

    CSV parsing and inference are entirely CPU-bound and synchronous, so
    they're offloaded to the worker threadpool via run_in_threadpool
    instead of running inline on the event loop — otherwise a large upload
    would block every other in-flight request (including a liveness probe)
    for the duration of this one.
    """
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    assert state.backend is not None and state.threshold is not None  # guaranteed by is_loaded

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    # Outside the try below on purpose: it raises HTTPException directly,
    # and HTTPException is itself an Exception, so inside that block it
    # would be caught and re-wrapped as a 500 by the catch-all below
    # instead of propagating as the 413 it actually is.
    raw = await _read_capped(file, MAX_BATCH_BYTES)

    try:
        raw_results = await run_in_threadpool(
            _parse_and_predict_batch, raw, state.backend, state.threshold, MAX_BATCH_ROWS
        )
        results = [BatchResult(**r) for r in raw_results]

        fraud_count = sum(r.prediction for r in results)
        total = len(results)

        return BatchPredictionResponse(
            total_transactions=total,
            fraud_detected=fraud_count,
            fraud_rate=f"{(fraud_count / total * 100) if total else 0:.2f}%",
            all_results=results,
        )
    except pd.errors.ParserError as e:
        # Must be checked before ValueError: pandas.errors.ParserError is
        # itself a ValueError subclass, so this branch would otherwise be
        # unreachable dead code.
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Batch prediction failed") from e


@router.post("/api/generate/csv", response_model=GenerateResponse)
def generate_csv(request: GenerateRequest):
    """
    Generate synthetic fraud dataset.

    A plain (non-async) def: generating up to MAX_BATCH_ROWS rows (the
    GenerateRequest.n_samples ceiling) is CPU-bound numpy work with no
    awaiting, so it runs in the worker threadpool rather than blocking
    the event loop.
    """
    try:
        logger.info(f"Generating {request.n_samples} samples (fraud_rate={request.fraud_rate:.1%})")

        generator = SmartSyntheticGenerator()
        df = generator.generate(n_samples=request.n_samples, fraud_rate=request.fraud_rate)

        csv_content = df.to_csv(index=False)
        csv_preview = df.head(10).to_csv(index=False)

        fraud_count = SmartSyntheticGenerator.fraud_count(request.n_samples, request.fraud_rate)
        normal_count = request.n_samples - fraud_count

        return GenerateResponse(
            csv_content=csv_content,
            csv_preview=csv_preview,
            total_rows=request.n_samples,
            fraud_count=fraud_count,
            normal_count=normal_count
        )
    except Exception as e:
        # n_samples/fraud_rate are already range-validated by GenerateRequest,
        # so anything raised here is an unexpected internal failure, not a
        # client input error — log it and report 500, like the other
        # endpoints' catch-all branch does.
        logger.exception("Synthetic CSV generation failed")
        raise HTTPException(status_code=500, detail="CSV generation failed") from e
