"""
Pydantic schemas for API validation.
"""


from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: str = Field(..., description="29 features as space/comma-separated string")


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
    results_preview: list[BatchResult]
    all_results: list[BatchResult]


class GenerateRequest(BaseModel):
    n_samples: int = Field(1000, ge=10, le=100000)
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
    scaler_loaded: bool
    inference_backend: str | None = None
    threshold: float | None
    medium_risk_ratio: float | None = None
    precision: float | None = None
    recall: float | None = None
    roc_auc: float | None = None
