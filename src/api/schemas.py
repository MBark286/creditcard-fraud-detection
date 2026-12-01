"""
Pydantic schemas for API validation.
"""


from pydantic import BaseModel, Field

# Shared by the batch endpoint's row cap and the generator's ceiling, so the
# demo can never generate a file its own batch endpoint would reject.
MAX_BATCH_ROWS = 20_000

# 29 numbers need a few hundred characters; anything far longer is rejected
# before parsing, so one oversized request cannot exhaust the demo's memory.
MAX_FEATURES_CHARS = 2_000


class PredictionRequest(BaseModel):
    features: str = Field(
        ...,
        max_length=MAX_FEATURES_CHARS,
        description="29 features as space/comma-separated string",
    )


class PredictionResponse(BaseModel):
    prediction: int = Field(..., ge=0, le=1)
    probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    threshold: float


class BatchResult(BaseModel):
    row: int
    probability: float
    prediction: int
    risk_level: str


class BatchPredictionResponse(BaseModel):
    total_transactions: int
    fraud_detected: int
    fraud_rate: str
    all_results: list[BatchResult]


class GenerateRequest(BaseModel):
    n_samples: int = Field(1000, ge=10, le=MAX_BATCH_ROWS)
    fraud_rate: float = Field(0.1, ge=0.001, le=1.0)


class GenerateResponse(BaseModel):
    csv_content: str
    csv_preview: str
    total_rows: int
    fraud_count: int
    normal_count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    inference_backend: str | None = None
    threshold: float | None
    medium_risk_ratio: float | None = None
    precision: float | None = None
    recall: float | None = None
    pr_auc: float | None = None
    roc_auc: float | None = None
