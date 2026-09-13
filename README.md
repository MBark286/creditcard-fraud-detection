# Credit Card Fraud Detection

[![CI](https://github.com/MBark286/creditcard-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/MBark286/creditcard-fraud-detection/actions/workflows/ci.yml)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/MBark286/creditcard-fraud-detection)

Credit card fraud detection: an XGBoost classifier trained on the [Kaggle
Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
served through a FastAPI REST API with a single-page web UI for single,
batch (CSV upload), and synthetic-data workflows.

![ROC curve](artifacts/roc_curve.png)

## Deploy your own demo

Click the button above, sign in with GitHub, and Render reads
[`render.yaml`](render.yaml) to configure the service automatically
(Docker build, free plan, health check on `/health`) — no manual setup.
Render's free plan needs no credit card; exceeding its limits pauses the
service rather than billing you. It also redeploys automatically on every
push to `main`, so the live demo always matches this repo.

One follow-up once it's live: open the service's environment variables in
the Render dashboard and set `CORS_ORIGINS` to your actual deployed URL
(e.g. `["https://creditcard-fraud-detection.onrender.com"]`) instead of the
default `["*"]` — see the comment in `src/core/config.py` for why the
default is wide open in the first place.

## Architecture

```
src/
├── api/        FastAPI app, routes, request/response schemas, DI
├── core/       Settings (pydantic-settings) and logging (loguru)
├── models/     Training pipeline: split, scaling, training, evaluation
└── services/   Inference logic and synthetic data generation
scripts/        CLI entry point for training
static/         Frontend (single HTML file, no build step)
artifacts/      Trained model, scaler, feature names, metrics (tracked in git)
```

The model artifacts committed in `artifacts/` let the API run out of the box
without retraining. The raw dataset (`creditcard.csv`, ~150MB, third-party)
is **not** included — see below to fetch it.

## Setup

Requires Python 3.11/3.12 and [Poetry](https://python-poetry.org/).

```bash
poetry install
```

## Running the API

```bash
poetry run uvicorn src.api.app:app --reload
```

Open http://localhost:8000 for the web UI, or http://localhost:8000/docs
for the interactive API docs.

### Running with Docker

```bash
docker build -t creditcard-fraud-detection .
docker run -p 8000:8000 creditcard-fraud-detection
```

Same result as `poetry run uvicorn ...` above, but fully isolated from
whatever Python/dependencies happen to be on your machine. The image only
contains what's needed to serve the API — not the raw dataset, tests, or
dev tooling. CI builds this image on every push/PR as a smoke test (see
`.github/workflows/ci.yml`).

### Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Model status + current metrics |
| `/api/predict/single` | POST | Predict fraud for one transaction (29 space/comma-separated features: V1-V28, Amount) |
| `/api/predict/batch` | POST | Predict fraud for a CSV file (multipart upload, columns: V1-V28, Amount) |
| `/api/generate/csv` | POST | Generate a synthetic transaction dataset |

## Retraining the model

1. Download `creditcard.csv` from Kaggle and place it at `artifacts/creditcard.csv`.
2. Run the training pipeline:

```bash
poetry run python scripts/train_pipeline.py --data artifacts/creditcard.csv
```

This writes `model_data.pkl`, `scaler.pkl`, `feature_names.json`,
`metrics.json`, and `roc_curve.png` into `artifacts/`. The pipeline:

- Splits the data into train/validation/test (stratified, `Time` column dropped).
- Scales `Amount` (V1-V28 are already PCA components from the source dataset).
- Oversamples the training split only with SMOTE (never validation/test).
- Trains an XGBoost classifier with early stopping on the validation split.
- Picks the F1-optimal decision threshold on the held-out test split.

Add `--tune` to search for `max_depth`/`learning_rate`/`n_estimators` via
`RandomizedSearchCV` (PR-AUC, 3-fold CV) instead of using the hand-picked
defaults in `TrainingConfig` — see `src/models/tuning.py`. Slower (a couple
of minutes), and not guaranteed to beat the defaults on every run (it
optimizes cross-validated PR-AUC, a different signal than the single
held-out test split the final metrics are reported on).

## Current model performance

(on the held-out test split, see `artifacts/metrics.json`)

| Metric | Value |
|---|---|
| ROC-AUC | 0.964 |
| Precision | 83.2% |
| Recall | 80.6% |
| F1 | 0.819 |
| Decision threshold | 0.955 |

## Tests, linting, type checking

```bash
poetry run pytest --cov=src --cov-report=term-missing
poetry run ruff check .
poetry run mypy src
```

All three run in CI on every push/PR to `main` (see `.github/workflows/ci.yml`).

## License

MIT
