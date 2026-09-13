# Credit Card Fraud Detection

[![CI](https://github.com/MBark286/creditcard-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/MBark286/creditcard-fraud-detection/actions/workflows/ci.yml)

🔗 **[Live demo](https://creditcard-fraud-detection-ptpa.onrender.com/)** — hosted on Render's free tier; the first request after a period of inactivity can take 20-40s to wake up.

Credit card fraud detection: an XGBoost classifier trained on the [Kaggle
Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
served through a FastAPI REST API with a single-page web UI for single,
batch (CSV upload), and synthetic-data workflows.

![Precision-recall curve](artifacts/pr_curve.png)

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

### Deploying your own copy

[`render.yaml`](render.yaml) is a Render Blueprint — connect this repo on
[Render](https://render.com) (New → Blueprint) and it configures the
service automatically from the existing Dockerfile (free plan, health
check on `/health`). Render's free plan needs no credit card; exceeding
its limits pauses the service rather than billing you. One follow-up once
it's live: set the `CORS_ORIGINS` environment variable to your actual
deployed URL (e.g. `["https://your-app.onrender.com"]`) instead of the
demo default `["*"]` — see the comment in `src/core/config.py` for why the
default is wide open in the first place.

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
`metrics.json`, and `pr_curve.png` into `artifacts/`. The pipeline:

- Splits the data into train/validation/test (stratified, `Time` column dropped).
- Scales `Amount` (V1-V28 are already PCA components from the source dataset).
- Oversamples the training split only with SMOTE (never validation/test).
- Trains an XGBoost classifier with early stopping on the validation split.
- Picks the F1-optimal decision threshold **on the validation split**, then
  reports final metrics on the test split at that fixed threshold (see
  "Methodology fix" below for why this distinction matters).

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
| PR-AUC (average precision) | 0.720 |
| ROC-AUC | 0.964 |
| Precision | 83.7% |
| Recall | 78.6% |
| F1 | 0.811 |
| Decision threshold | 0.961 (chosen on validation) |

PR-AUC is listed first deliberately: with ~0.17% fraud, ROC-AUC can look
excellent even for a mediocre model, since the overwhelming number of true
negatives dominates its false-positive-rate axis — the same reason
training itself optimizes `eval_metric="aucpr"` (see
`src/models/training_config.py`). The precision-recall curve above, not a
ROC curve, is this README's opening image for the same reason.

### Methodology fix: the decision threshold used to leak from the test set

Earlier versions of this project picked the F1-optimal decision threshold
by searching `precision_recall_curve()` **on the test set**, then reported
precision/recall/F1 at that same threshold, on that same test set. That's
leakage: the threshold is a hyperparameter, and tuning it against the exact
data used to report performance optimistically biases the numbers. The fix
(`find_optimal_threshold()` in `src/models/evaluator.py`) searches the
threshold on the **validation** split instead — already used for early
stopping — and evaluates it on the test split only once, with no further
search there.

The honest before/after, on the same trained model:

| Metric | Before (threshold picked on test) | After (threshold picked on validation) |
|---|---|---|
| Threshold | 0.955 | 0.961 |
| Precision | 83.2% | 83.7% |
| Recall | 80.6% | 78.6% |
| F1 | 0.819 | 0.811 |

Recall and F1 both come down slightly — the "before" numbers were mildly
optimistic. That's the point of fixing it: the "after" numbers are the ones
that actually generalize to transactions the threshold-selection process
never saw.

## Limitations

- **Public, widely-used dataset.** `creditcard.csv` is one of the most
  common fraud-detection benchmarks on Kaggle — useful for a portfolio
  project, but not a substitute for validation on a real, proprietary
  transaction stream.
- **PCA-anonymized features.** V1-V28 are already PCA components from the
  dataset's original authors; there's no way to do domain-informed feature
  engineering (merchant category, device fingerprint, velocity checks,
  etc.) on top of anonymized components.
- **Two days of transactions.** The entire dataset spans two days from one
  source. Stratified random splitting (used here) mixes those two days
  across train/validation/test; it does not test whether the model
  generalizes to transactions from a later time period than it was trained
  on, which is the situation a real deployed model would actually face.
- **Synthetic demo data isn't an accuracy measure.** The "Generate CSV" and
  batch-upload demo flows use `SmartSyntheticGenerator`, which samples each
  feature independently — it has no covariance structure between V1-V28
  like real transactions do. It's useful for exercising the API end to
  end; predictions on it say nothing about real-world model accuracy
  (only `artifacts/metrics.json`, from the real Kaggle test split, does).
- **Portfolio scale.** No monitoring, no drift detection, no A/B-tested
  threshold, no human-review queue for borderline cases — the pieces a
  production fraud system would need beyond the model itself.

## Tests, linting, type checking

```bash
poetry run pytest --cov=src --cov-report=term-missing
poetry run ruff check .
poetry run mypy src
```

All three run in CI on every push/PR to `main` (see `.github/workflows/ci.yml`).

## License

MIT
