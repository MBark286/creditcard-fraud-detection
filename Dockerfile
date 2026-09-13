FROM python:3.12-slim

# libgomp1: required for XGBoost's OpenMP-based multithreading at import time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir poetry==2.3.2

WORKDIR /app

# Dependencies first, copied alone — this layer is only rebuilt when
# pyproject.toml/poetry.lock change, not on every source-code edit.
COPY pyproject.toml poetry.lock ./
RUN poetry config virtualenvs.create false \
    && poetry install --no-interaction --without dev

# The application itself: code, frontend, and the small trained-model
# artifacts. Deliberately NOT the raw dataset (artifacts/creditcard.csv,
# ~150MB, third-party, never needed at serving time), and not tests/ or
# dev tooling — those belong to CI, not the serving image.
COPY src/ src/
COPY static/ static/
COPY artifacts/model_data.pkl artifacts/scaler.pkl artifacts/model.onnx artifacts/model_meta.json artifacts/feature_names.json artifacts/metrics.json artifacts/

EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
