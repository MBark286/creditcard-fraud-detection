# Credit Card Fraud Detection

[![CI](https://github.com/MBark286/creditcard-fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/MBark286/creditcard-fraud-detection/actions/workflows/ci.yml)

🔗 **[Live demo](https://creditcard-fraud-detection-ptpa.onrender.com/)** - hosted on Render's free tier; the first request after a period of inactivity can take up to a minute while the instance wakes up.

Credit card fraud detection: an XGBoost classifier trained on the [Kaggle
Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
served through a FastAPI REST API with a single-page web UI for single,
batch (CSV upload), and synthetic-data workflows.

## What this is, and what it isn't

The model is trained on the ULB credit-card fraud dataset from Kaggle: 284,807 transactions from two days of 2013, 492 of them fraudulent (0.17%), with features V1-V28 given as anonymized principal components.

That dataset choice is deliberate and limiting.
The features carry no business meaning, so there is no domain feature engineering to show (merchant category, device fingerprint, velocity checks, and the like).
The data is static, so there is no drift and no retraining loop.
Any headline score on it is close to meaningless - this problem has been solved thousands of times over.

What this repository is about is the engineering around the model: a pipeline that reproduces from scratch, leakage found and removed with the before/after numbers kept in the open, ruff, mypy, the full test suite, and a container build gating every pull request, and a live demo you can click.

What it is not: a fraud detection result, or a production-scale system.

![Precision-recall curve](artifacts/pr_curve.png)

## Architecture

```
src/
├── api/        FastAPI app, routes, request/response schemas, DI
├── core/       Settings (pydantic-settings) and logging (loguru)
├── models/     Training pipeline: split, scaling, training, evaluation
└── services/   Inference logic and synthetic data generation
scripts/        Training pipeline CLI, plus one-off analyses whose
                conclusions are written into this README
static/         Frontend (single HTML file, no build step)
artifacts/      Trained model, scaler, feature names, metrics (tracked in git)
Dockerfile      Serving image (see "Deployment" below)
render.yaml     Render deploy config, points at the Dockerfile above
```

The model artifacts committed in `artifacts/` let the API run out of the box
without retraining. The raw dataset (`creditcard.csv`, ~150MB, third-party)
is **not** included - see below to fetch it.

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
| `/api/predict/batch` | POST | Predict fraud for a CSV file (multipart upload, columns: V1-V28, Amount; capped at 20,000 rows / 15MB) |
| `/api/generate/csv` | POST | Generate a synthetic transaction dataset (10-20,000 rows, so the result can always be uploaded to the batch endpoint) |

## Deployment

```bash
docker build -t creditcard-fraud-detection .
docker run -p 8000:8000 creditcard-fraud-detection
```

The container reads the `PORT` environment variable and defaults to 8000
(`Dockerfile`'s `CMD`), runs as a non-root user, and only ever needs the
committed `artifacts/` files - not the raw dataset. This is the same image
`render.yaml` builds for the live demo linked at the top of this file
(`runtime: docker`, `dockerfilePath: ./Dockerfile`), and the one CI builds
on every push/PR (see "Tests, linting, type checking" below).

## Retraining the model

1. Download `creditcard.csv` from Kaggle and place it at `artifacts/creditcard.csv`.
2. Run the training pipeline:

```bash
poetry run python scripts/train_pipeline.py --data artifacts/creditcard.csv
```

This writes `model_data.pkl`, `scaler.pkl`, `model.onnx`, `model_meta.json`, `feature_names.json`, `metrics.json`, and `pr_curve.png` into `artifacts/`.
The pipeline:

- Drops duplicate transactions (same inputs and label), so no row can appear on both sides of a split (see "Second leak" below).
- Splits the data into train/validation/test (stratified, `Time` column dropped).
- Scales `Amount` (V1-V28 are already PCA components from the source dataset).
- Oversamples the training split only with SMOTE (never validation/test).
- Trains an XGBoost classifier with early stopping on the validation split; the current model stops at 82 trees, far below the 3,000-tree safety ceiling.
- Picks the F1-optimal decision threshold **on the validation split**, then reports final metrics on the test split at that fixed threshold (see "Methodology fix" below for why this distinction matters).

Add `--tune` to search `max_depth`/`learning_rate` (random search, PR-AUC, 3-fold cross-validation on the training split, with SMOTE and early stopping inside each fold) instead of using the defaults; every candidate's scores go to `artifacts/tuning_results.json`.
The current defaults come from this search - see `src/models/tuning.py` and "Hyperparameter search" below.

Three further one-off analysis scripts (not part of the production pipeline, but reproducible against the same data) back the "Beyond point metrics" section below:

```bash
poetry run python scripts/run_ablation.py --data artifacts/creditcard.csv
poetry run python scripts/find_cost_optimal_threshold.py --data artifacts/creditcard.csv
poetry run python scripts/run_temporal_split_comparison.py --data artifacts/creditcard.csv
```

## Current model performance

(on the held-out test split, see `artifacts/metrics.json`; 95% CI from 1,000 bootstrap resamples of the test split, in brackets)

| Metric | Value |
|---|---|
| PR-AUC (average precision) | 0.798 [0.716, 0.870] |
| ROC-AUC | 0.952 |
| Precision | 90.7% [83.6%, 96.2%] |
| Recall | 71.6% [62.5%, 79.8%] |
| F1 | 0.800 [0.727, 0.857] |
| Decision threshold | 0.977 (chosen on validation) |

PR-AUC is listed first deliberately: with ~0.17% fraud, ROC-AUC can look excellent even for a mediocre model, since the overwhelming number of true negatives dominates its false-positive-rate axis.
That is also why training optimizes `eval_metric="aucpr"` (see `src/models/training_config.py`), why the API's `/health` and the web UI show PR-AUC, and why this README opens with a precision-recall curve rather than a ROC curve.

The confidence intervals matter here: with only 95 fraud cases in the test split, a single point estimate is noisy.
These intervals describe this one pre-chosen configuration's performance on held-out data; the choice of configuration itself was made by cross-validation on the training split (see "Hyperparameter search" below), so the test numbers above stay a single, untouched evaluation.

### Methodology fix: the decision threshold used to leak from the test set

Earlier versions of this project picked the F1-optimal decision threshold by searching `precision_recall_curve()` **on the test set**, then reported precision/recall/F1 at that same threshold, on that same test set.
That's leakage: the threshold is a hyperparameter, and tuning it against the exact data used to report performance optimistically biases the numbers.
The fix (`find_optimal_threshold()` in `src/models/evaluator.py`) searches the threshold on the **validation** split instead and evaluates it on the test split only once, with no further search there.

The before/after below was measured when the fix was made, on the model of that time (`learning_rate=0.05`, `max_depth=5`, before the duplicate removal described next), so it is a historical record and cannot be reproduced from the current artifacts:

| Metric | Before (threshold picked on test) | After (threshold picked on validation) |
|---|---|---|
| Threshold | 0.955 | 0.961 |
| Precision | 83.2% | 83.7% |
| Recall | 80.6% | 78.6% |
| F1 | 0.819 | 0.811 |

Recall and F1 both come down slightly - the "before" numbers were mildly optimistic.

### Second leak: duplicate transactions on both sides of the split

The source dataset contains 9,144 rows that repeat another row's inputs and label exactly (19 of them fraud); they differ at most in `Time`, which the model never sees.
A random split put copies on both sides: 8 of the 98 fraud cases in the old test split were exact copies of training rows, so part of the test score measured memorization.
`drop_duplicate_transactions()` (`src/models/preprocessor.py`) now removes them before any split, keeping 275,663 rows (473 fraud), and every number in this README was regenerated after it.

Same code, same hyperparameters, before and after removing the duplicates:

| Metric | With duplicates | Without duplicates |
|---|---|---|
| PR-AUC | 0.867 [0.802, 0.924] | 0.798 [0.716, 0.870] |
| Precision | 96.1% | 90.7% |
| Recall | 75.5% | 71.6% |
| F1 | 0.846 | 0.800 |
| Trees kept by early stopping | 297 (at the 300 cap) | 82 |

The two test splits are not the same rows (removing duplicates changes the split), so this is not a paired comparison, but the direction is consistent on every metric.
The tree count changed too: with duplicates, validation PR-AUC kept improving until training hit the old 300-tree cap, plausibly because validation also contained copies of training rows and rewarded memorizing them.
On the deduplicated data, early stopping ends at 82 trees whether the cap is 300 or 3,000, so the drop in the table comes from the data, not from the cap.

### Hyperparameter search

The search has been fixed twice, and both bugs were the same mismatch: candidates were trained differently from the final model.

1. The first version searched `n_estimators` together with `max_depth`/`learning_rate` inside `RandomizedSearchCV`, where early stopping did not run, so every candidate trained to its full tree count while the final model stopped early.
2. The second version stopped searching `n_estimators` and fixed it at the 300-tree ceiling.
   That only looked consistent: the CV candidates still ran without early stopping, and the final model happened to run to the same 300 trees because the cap, not early stopping, was ending training (see the table above).

The current version (`src/models/tuning.py`) drops `RandomizedSearchCV` and trains every fold the way production trains: each fold's training part is split again, SMOTE oversamples one piece, and early stopping watches the other, real piece; the fold's held-out part is scored on PR-AUC and never seen by SMOTE, early stopping or the fit.
Run on the deduplicated data, it picked `learning_rate=0.2, max_depth=6` (mean CV PR-AUC 0.823, standard deviation 0.030 across folds), ahead of the next candidate at 0.730 (0.136); these are the defaults in `training_config.py`, and all 15 candidates are in `artifacts/tuning_results.json`.

Two limits are worth stating: early stopping inside a fold watches only about 25 fraud cases, so the tree counts it picks vary a lot between folds (from 3 to 161 across candidates); and 15 random candidates over a 25-point grid is a bounded search, not an exhaustive one.

## Model artifact & runtime parity

The API serves predictions from `artifacts/model.onnx` by default (a `PickleBackend`/`OnnxBackend` pair behind one shared interface - see `src/services/inference_backend.py`), not the pickled scaler/model directly.
Three reasons, in order of how much they matter:

1. **The serving artifact shouldn't be a pickle.** A pickle is tied to exact Python/xgboost/scikit-learn versions, breaks silently on an upgrade, and executes arbitrary code on load. ONNX is a declarative, versioned, inspectable format instead.
2. **Portability toward on-device inference.** ONNX is the natural intermediate step toward Core ML - the same model that serves the API should be able to run inside an iOS app.
3. **Parity discipline is what makes swapping a model safe.** If you can't demonstrate two inference paths produce the same output on the same input, you can't change a backend, a library version, or a runtime without crossing your fingers.

`INFERENCE_BACKEND` (an env var read by `src/core/config.py`, see `.env.example`) can be set to `"pickle"` to force the fallback path; if the ONNX artifact is missing or fails to load, `ModelState` falls back to it automatically and logs a warning (see `src/api/dependencies.py`).

### Parity: what CI checks, and what was measured offline

`tests/test_onnx_parity.py` runs in CI against the committed artifacts and a fixture built by `scripts/build_parity_fixture.py` from the real test split (`tests/fixtures/test_split_sample.npz`, 651 rows, so CI does not need the 150MB CSV).
The fixture is a uniform random sample of 500 rows plus every row that could make a parity test fail: all 95 fraud cases, every row either backend scores at or above half the threshold, and every row where the two backends diverge by more than 1e-5.
On that fixture, CI checks that:

- the backends differ by less than 1e-3 in probability;
- they make the same fraud decision on every row, including all the rows above the threshold (the test first asserts such rows exist, so it cannot pass vacuously);
- the pickle backend still reproduces the probabilities recorded when the fixture was built, which catches a silent behavior change from an xgboost/scikit-learn upgrade.

Measured offline on the full test split (55,133 rows) when the fixture was built: the largest divergence is 7.8e-5, only 2 rows exceed 1e-5, and there are no decision disagreements.
The row closest to the threshold sits 0.00094 away from it, about 12 times the largest divergence.
(The previous, 297-tree model diverged by up to 0.079 on a few rows; the smaller current model leaves fewer splits where the converted graph can branch differently.)

### Benchmark: pickle vs. ONNX

```bash
poetry run python scripts/bench_inference.py
```

Measured on Apple silicon (macOS 27, arm64), Python 3.12, 1,000 single-prediction iterations and one 1,000-row batch call after a warm-up, both backends in the same process:

| Metric | pickle | onnx |
|---|---|---|
| Single prediction p50 (ms) | 1.49 | 0.18 |
| Single prediction p99 (ms) | 2.09 | 0.30 |
| Batch, 1,000 rows (ms) | 1.94 | 1.54 |
| Artifact load, warm process (ms) | 2.66 | 6.21 |

An earlier version of this table had ONNX slower on every metric and blamed onnxruntime for it.
Profiling showed the cause was the Python wrapper, which built the graph's 29 named inputs with 29 separate DataFrame selections per call; `session.run` itself took about 0.13 ms.
The wrapper now converts the frame to one float32 array and passes column views, and ONNX is about 8 times faster per single prediction.
The load row is a reload in an already-warm process (libraries imported, files cached), not a cold start, and memory is not reported because both backends share one process.

## Beyond point metrics: calibration, cost, and generalization

The metrics above answer "how good is the model at threshold 0.977, measured with a stratified random split, trained with SMOTE?"
Each of those three choices is a decision, not a given, and this section checks them.
All numbers below come from `scripts/run_ablation.py`, `scripts/find_cost_optimal_threshold.py`, and `scripts/run_temporal_split_comparison.py`, run against the held-out test split (results saved to `artifacts/*.json`).

### Imbalance-handling strategy: SMOTE vs. scale_pos_weight vs. a linear baseline

Production trains on SMOTE-resampled data.
Two alternatives, trained on the same split with the same tree hyperparameters, for comparison:

| Variant | Threshold | Precision | Recall | F1 | PR-AUC | Brier score |
|---|---|---|---|---|---|---|
| SMOTE (production) | 0.977 | 90.7% [83.6%, 96.2%] | 71.6% [62.5%, 79.8%] | 0.800 | 0.798 [0.716, 0.870] | 0.00129 |
| scale_pos_weight (582.0, no resampling) | 0.918 | 92.3% [85.9%, 97.3%] | 75.8% [67.1%, 84.1%] | 0.832 | 0.814 [0.738, 0.884] | 0.00055 |
| Logistic regression (balanced, linear baseline) | 1.000 | 82.9% [75.0%, 90.7%] | 71.6% [62.5%, 80.4%] | 0.768 | 0.692 [0.591, 0.788] | 0.02172 |

`scale_pos_weight` is ahead of SMOTE on every point estimate and clearly better calibrated (Brier score less than half), but the confidence intervals overlap heavily on precision, recall, F1 and PR-AUC.
The linear baseline is clearly worse on PR-AUC, which confirms that the nonlinear boundary XGBoost fits is doing real work.

Why production still uses SMOTE: this table is computed on the test split.
Switching the production model because of it would be choosing a configuration on test data, the same leakage this project removed from the threshold.
The right way to make that switch is to put the imbalance strategy into the cross-validated search on the training split, next to `max_depth` and `learning_rate`; that is the next step, and `scale_pos_weight` would also remove the resampling step entirely.

### Is the model calibrated? Reliability diagram and Brier score

![Reliability diagram](artifacts/reliability_diagram.png)

A well-calibrated model's points sit on the diagonal: when it says "70% fraud probability," 70% of those rows should actually be fraud.
With ~0.17% fraud, equal-width bins dump nearly everything into the first bin, and equal-count bins fare no better, so `reliability_diagram_data()` (`src/models/calibration.py`) bins on a **log scale of predicted probability**, with the same fixed bin edges for all three models.
(An earlier version derived the edges from each model's own smallest prediction, so the models got different bins and the linear baseline's top bin was stretched until it looked as if it never got confident.)

All three models are overconfident in their highest bin, to very different degrees:

- `scale_pos_weight`: about 0.92 predicted vs. 0.82 observed, the closest to the diagonal.
- SMOTE: about 0.64 predicted vs. 0.32 observed; training on a synthetically balanced set inflates its probabilities.
- Logistic regression: about 0.43 predicted vs. 0.02 observed over 4,399 rows; its balanced class weights push thousands of legitimate transactions to high scores, which is why its Brier score is by far the worst.

None of the three is calibrated well enough to read its score as a probability; fitting a calibrator on the validation split (isotonic or Platt) would be the fix if the API had to expose probabilities rather than decisions.

### Picking an operating threshold by cost, not F1

F1 treats a false positive and a missed fraud as equally costly, and no fraud team believes that.
`find_cost_optimal_threshold()` sweeps thresholds minimizing expected cost, using each row's real `Amount` as the cost of a missed fraud and an assumed flat cost per false positive (this dataset has no real figure for a wrongly-declined transaction, so three illustrative values are used).
The threshold is selected on the **validation** split, and its cost is evaluated once, exactly, on the test split:

![Cost curve](artifacts/cost_curve.png)

| FP cost assumption | Cost-optimal threshold (validation) | Test cost at that threshold | Test cost at the F1-optimal threshold (0.977) |
|---|---|---|---|
| Low ($5) | 0.296 | $3,437 | $5,540 |
| Medium ($25) | 0.965 | $4,705 | $5,680 |
| High ($100) | 0.965 | $5,455 | $6,205 |

(Both costs are computed exactly with `cost_at_threshold()`, not read off the sweep's grid.)

Moving to the cost-optimal threshold lowers the test cost in all three scenarios: by 38%, 17% and 12%.
With cheap false positives the best threshold drops all the way to 0.296, flagging many more transactions to catch more fraud; once a false positive costs $25 or more, it stays close to the F1-optimal one.
An earlier, pre-deduplication version of this analysis found the opposite at $100, which is a reminder of how much these conclusions move with fewer than a hundred fraud cases to evaluate on.

### Does performance hold up on future transactions?

Stratified random splitting (used everywhere else in this README) shuffles all transactions before splitting, so the model can be trained on rows that occur after some of its test rows.
A deployed model only ever sees the future.
`scripts/run_temporal_split_comparison.py` sorts by `Time` and cuts chronologically (earliest 70% train, next 10% validation, last 20% test), training the same SMOTE+XGBoost approach as production on each split:

| Split | Train / val / test fraud rate | Threshold | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|
| Stratified random (production) | 0.172% / 0.171% / 0.172% | 0.977 | 90.7% [83.6%, 96.2%] | 71.6% [62.5%, 79.8%] | 0.800 | 0.798 [0.716, 0.870] |
| Temporal (chronological) | 0.189% / 0.123% / 0.134% | 0.944 | 84.4% [75.0%, 92.8%] | 73.0% [63.3%, 83.5%] | 0.783 | 0.781 [0.697, 0.871] |

Two observations:

1. Fraud isn't evenly distributed across the two-day window: the later transactions have a noticeably lower fraud rate than the earlier ones, which a random split hides entirely.
2. After removing duplicates, the two splits are close: PR-AUC 0.781 vs. 0.798, with almost identical intervals. Before the duplicate removal the gap looked larger (0.783 vs. 0.867), and part of that gap was the random split's leak: duplicates can straddle a random split far more easily than a chronological one.

## Limitations

- **Two days of transactions.** The temporal-split comparison above is a
  first check on whether the stratified random split (used for the
  headline metrics) is optimistic, but a two-day window is a thin basis
  for concluding much about longer-term drift either way.
- **Synthetic demo data isn't an accuracy measure.** The "Generate CSV" and
  batch-upload demo flows use `SmartSyntheticGenerator`, which samples each
  of V1-V28 independently from its own real per-class mean/std - it has no
  covariance structure between them like real transactions do. That
  independence has a measured cost: on 20,000 freshly generated rows at a
  10% fraud rate, the production model flags 41.9% of the generated fraud
  rows, well below its 71.6% recall on the real test split, since a real
  fraud row has several columns extreme at once and independent sampling
  loses that joint signal. It's useful for exercising the API end to end;
  predictions on it say nothing about real-world model accuracy (only
  `artifacts/metrics.json`, from the real Kaggle test split, does).
- **Portfolio scale.** No monitoring, no drift detection, no A/B-tested
  threshold, no human-review queue for borderline cases - the pieces a
  production fraud system would need beyond the model itself.

## Tests, linting, type checking

```bash
poetry run pytest
poetry run ruff check .
poetry run mypy src scripts tests
```

`pytest` picks up its coverage flags and fail-under gate from
`[tool.pytest.ini_options]` in `pyproject.toml`, so a plain `pytest` run and
CI measure exactly the same thing. All three of these, plus a Docker build,
run in CI on every push/PR to `main` (see `.github/workflows/ci.yml`).

## Dataset and citation

The data is the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) published on Kaggle by the Machine Learning Group of ULB (Université Libre de Bruxelles).
It was collected and analysed during a research collaboration between Worldline and the ULB Machine Learning Group.
It is not included in this repository: download `creditcard.csv` from the Kaggle page (a free Kaggle account is required) and place it at `artifacts/creditcard.csv`, as described in "Retraining the model" above.
Kaggle lists it under the Open Database License (database) and the Database Contents License (contents).

The dataset authors ask users to cite their work, starting with:

> Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi.
> Calibrating Probability with Undersampling for Unbalanced Classification.
> In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.

The full list of related publications is on the Kaggle dataset page.

## License

MIT, for the code in this repository.
The dataset keeps its own license (see above).

---

Built with AI coding assistance; the design decisions and the review of every change are mine.
