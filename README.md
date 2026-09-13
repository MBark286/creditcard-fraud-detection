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

This writes `model_data.pkl`, `scaler.pkl`, `model.onnx`, `model_meta.json`,
`feature_names.json`, `metrics.json`, and `pr_curve.png` into `artifacts/`.
The pipeline:

- Splits the data into train/validation/test (stratified, `Time` column dropped).
- Scales `Amount` (V1-V28 are already PCA components from the source dataset).
- Oversamples the training split only with SMOTE (never validation/test).
- Trains an XGBoost classifier with early stopping on the validation split.
- Picks the F1-optimal decision threshold **on the validation split**, then
  reports final metrics on the test split at that fixed threshold (see
  "Methodology fix" below for why this distinction matters).

Add `--tune` to search for `max_depth`/`learning_rate` via
`RandomizedSearchCV` (PR-AUC, 3-fold CV, SMOTE inside each fold) instead of
using the hand-picked defaults — see `src/models/tuning.py` and
"Hyperparameter search" below. The current defaults were themselves found
this way.

## Current model performance

(on the held-out test split, see `artifacts/metrics.json`; 95% CI from
1,000 bootstrap resamples of the test split, in brackets)

| Metric | Value |
|---|---|
| PR-AUC (average precision) | 0.867 [0.802, 0.924] |
| ROC-AUC | 0.975 |
| Precision | 96.1% [91.3%, 100%] |
| Recall | 75.5% [67.3%, 83.8%] |
| F1 | 0.846 [0.786, 0.899] |
| Decision threshold | 0.998 (chosen on validation) |

PR-AUC is listed first deliberately: with ~0.17% fraud, ROC-AUC can look
excellent even for a mediocre model, since the overwhelming number of true
negatives dominates its false-positive-rate axis — the same reason
training itself optimizes `eval_metric="aucpr"` (see
`src/models/training_config.py`). The precision-recall curve above, not a
ROC curve, is this README's opening image for the same reason.

The confidence intervals matter here: with only ~98 fraud cases in the
test split, a single point estimate is noisy. Precision and PR-AUC have
intervals that don't overlap with weaker configurations tried during
development (see "Hyperparameter search" below) — that difference is
probably real. Recall's interval is wide enough that small changes in it
between configurations are not reliably distinguishable from resampling
noise.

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

### Hyperparameter search: a second bug, then a real improvement

The first version of `--tune` searched `max_depth`/`learning_rate`/
`n_estimators` together, but early stopping isn't applied during the CV
search (XGBoost's sklearn API needs a per-fold `eval_set` for that, which
cross-validation doesn't cleanly provide) — so every candidate trained its
full `n_estimators` regardless of overfitting, a different regime than the
final model, which stops early. A `learning_rate` that looked good when
run to completion under CV could behave very differently once early
stopping cut it short in real training. Concretely, this search picked
`learning_rate=0.1` and scored *worse* than the hand-picked defaults on
the held-out test split (precision 72.6% vs. 83.7%, F1 ~0.755 vs. 0.811)
— the search was optimizing for a training regime the final model never
actually used.

The fix: `n_estimators` is no longer searched. It's fixed at the same
ceiling the hand-picked defaults use (`N_ESTIMATORS_CEILING` in
`training_config.py`), so early stopping decides the real count the same
way for every candidate. Re-run with that fix, the search found
`learning_rate=0.2, max_depth=6` — these are now the defaults in
`training_config.py`.

Before adopting them, the two configurations were compared with bootstrap
confidence intervals (1,000 resamples of the test split), not just point
estimates — with ~98 fraud cases in the test split, a single number isn't
enough to tell a real improvement from noise:

| Metric | Previous defaults (lr=0.05, depth=5) | New defaults (lr=0.2, depth=6) | Overlap? |
|---|---|---|---|
| Precision | 83.7% [76.1%, 90.6%] | 96.1% [91.3%, 100%] | No — likely a real difference |
| Recall | 78.6% [70.4%, 86.3%] | 75.5% [67.3%, 83.8%] | Yes, substantially — not distinguishable from noise |
| F1 | 0.811 [0.744, 0.868] | 0.846 [0.786, 0.899] | Partially |
| PR-AUC | 0.720 [0.626, 0.808] | 0.867 [0.802, 0.924] | Barely — likely a real difference |

The honest conclusion isn't "the new configuration wins across the
board" — it's that it trades essentially unchanged recall for meaningfully
higher precision, which is why it was adopted as the default rather than
just noted as an alternative.

## Model artifact & runtime parity

The API serves predictions from `artifacts/model.onnx` by default (a
`PickleBackend`/`OnnxBackend` pair behind one shared interface — see
`src/services/inference_backend.py`), not the pickled scaler/model
directly. Three reasons, in order of how much they matter:

1. **The serving artifact shouldn't be a pickle.** A pickle is tied to
   exact Python/xgboost/scikit-learn versions, breaks silently on an
   upgrade, and executes arbitrary code on load. ONNX is a declarative,
   versioned, inspectable format instead.
2. **Portability toward on-device inference.** ONNX is the natural
   intermediate step toward Core ML — the same model that serves the API
   should be able to run inside an iOS app.
3. **Parity discipline is what makes swapping a model safe.** If you can't
   demonstrate two inference paths produce the same output on the same
   input, you can't change a backend, a library version, or a runtime
   without crossing your fingers. The parity test below is what turns "I
   exported to ONNX" into "I know the export is correct."

`INFERENCE_BACKEND` in `src/core/config.py` can be set to `"pickle"` to
force the fallback path; if the ONNX artifact is missing or fails to load,
`ModelState` falls back to it automatically and logs a warning (see
`src/api/dependencies.py`) — a version-sensitive export step shouldn't be
able to take the whole API down when a working fallback exists.

### Parity, checked in CI on every push

`tests/test_onnx_parity.py` runs against the real committed artifacts and
a 500-row fixture sampled from the actual test split
(`tests/fixtures/test_split_sample.npz`, committed — no need for the
150MB Kaggle CSV in CI):

- max `|p_pickle - p_onnx|` = **6.91e-06** (tolerance: 1e-4) — the residual
  is float32-vs-float64 noise, not a bug.
- **100%** decision agreement between backends at the real threshold.
- The fixture also stores the pickle backend's probabilities at the time
  it was built, so the test doubles as a regression check against a
  silent behavior change from a future xgboost/scikit-learn upgrade —
  not just backend-to-backend agreement.

### Benchmark: pickle vs. ONNX

```bash
poetry run python scripts/bench_inference.py
```

Measured on Apple M-series (macOS-26.6.2-arm64), Python 3.12, 1,000
single-prediction iterations, one 1,000-row batch call, after a 20-call
warm-up:

| Metric | pickle | onnx |
|---|---|---|
| Single prediction p50 (ms) | 1.48 | 6.46 |
| Single prediction p99 (ms) | 2.12 | 32.22 |
| Batch, 1,000 rows (ms) | 3.08 | 11.95 |
| Cold start (ms) | 15.59 | 23.43 |
| Resident memory (MB) | 183.4 | 183.4 |

**ONNX is slower here, on every metric** — worth saying plainly rather
than picking whichever numbers flatter the choice already made. The
likely cause: the graph takes one named tensor per feature (29 separate
inputs) rather than a single `[N, 29]` tensor, because the scaler's
`ColumnTransformer` selects `Amount` by column name — skl2onnx needs a
matching named input per column to resolve that at conversion time. That
fragmentation adds per-call overhead onnxruntime doesn't get to amortize
on a model this small (a few hundred shallow trees). None of this changes
why ONNX is the default here: none of the three reasons above were about
speed.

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
