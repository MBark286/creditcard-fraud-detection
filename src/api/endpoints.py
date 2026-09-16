"""
API route handlers.
"""

from io import BytesIO, StringIO

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from src.core import logger
from src.services import FraudPredictor, SmartSyntheticGenerator

from .dependencies import ModelState, get_model_state
from .schemas import (
    BatchPredictionResponse,
    BatchResult,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

router = APIRouter()

BATCH_PREVIEW_ROWS = 20


@router.get("/health", response_model=HealthResponse)
async def health_check(state: ModelState = Depends(get_model_state)):
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if state.is_loaded else "degraded",
        model_loaded=state.backend is not None,
        scaler_loaded=state.backend is not None,
        inference_backend=state.backend_name,
        threshold=state.threshold if state.is_loaded else None,
        precision=state.metrics.get("precision"),
        recall=state.metrics.get("recall"),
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
    assert state.backend is not None  # guaranteed by is_loaded

    try:
        features_array = FraudPredictor.parse_features(request.features)
        result = FraudPredictor.predict(features_array, state.backend, state.threshold)
        return PredictionResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}") from e


def _parse_and_predict_batch(raw: bytes, backend, threshold) -> list[dict]:
    df = pd.read_csv(BytesIO(raw))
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
    assert state.backend is not None  # guaranteed by is_loaded

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    try:
        raw = await file.read()
        raw_results = await run_in_threadpool(
            _parse_and_predict_batch, raw, state.backend, state.threshold
        )
        results = [BatchResult(**r) for r in raw_results]

        fraud_count = sum(r.prediction for r in results)
        total = len(results)

        return BatchPredictionResponse(
            total_transactions=total,
            fraud_detected=fraud_count,
            fraud_rate=f"{(fraud_count / total * 100) if total else 0:.2f}%",
            results_preview=results[:BATCH_PREVIEW_ROWS],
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
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {e}") from e


@router.post("/api/generate/csv", response_model=GenerateResponse)
def generate_csv(request: GenerateRequest):
    """
    Generate synthetic fraud dataset.

    A plain (non-async) def: generating up to MAX_SAMPLES rows is
    CPU-bound numpy work with no awaiting, so it runs in the worker
    threadpool rather than blocking the event loop.
    """
    try:
        logger.info(f"Generating {request.n_samples} samples (fraud_rate={request.fraud_rate:.1%})")

        generator = SmartSyntheticGenerator()
        df = generator.generate(n_samples=request.n_samples, fraud_rate=request.fraud_rate)

        csv_buffer = StringIO()
        df.to_csv(csv_buffer, index=False)
        csv_content = csv_buffer.getvalue()

        lines = csv_content.split("\n")
        csv_preview = "\n".join(lines[:11])

        fraud_count = int(request.n_samples * request.fraud_rate)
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
        raise HTTPException(status_code=500, detail=f"Generation error: {e}") from e
