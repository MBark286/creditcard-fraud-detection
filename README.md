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
| `/api/generate/csv` | POST | Generate a synthetic transaction dataset |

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
using the hand-picked defaults - see `src/models/tuning.py` and
"Hyperparameter search" below. The current defaults were themselves found
this way.

Three further one-off analysis scripts (not part of the production
pipeline, but reproducible against the same data) back the "Beyond point
metrics" section below:

```bash
poetry run python scripts/run_ablation.py --data artifacts/creditcard.csv
poetry run python scripts/find_cost_optimal_threshold.py --data artifacts/creditcard.csv
poetry run python scripts/run_temporal_split_comparison.py --data artifacts/creditcard.csv
```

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
negatives dominates its false-positive-rate axis - the same reason
training itself optimizes `eval_metric="aucpr"` (see
`src/models/training_config.py`). The precision-recall curve above, not a
ROC curve, is this README's opening image for the same reason.

The confidence intervals matter here: with only ~98 fraud cases in the
test split, a single point estimate is noisy. These intervals describe
this one pre-chosen configuration's performance on held-out data - they
are not what decided the configuration itself; see "Hyperparameter
search" below for that comparison, which runs on the validation split
instead so the test numbers above stay a single, untouched evaluation.

### Methodology fix: the decision threshold used to leak from the test set

Earlier versions of this project picked the F1-optimal decision threshold
by searching `precision_recall_curve()` **on the test set**, then reported
precision/recall/F1 at that same threshold, on that same test set. That's
leakage: the threshold is a hyperparameter, and tuning it against the exact
data used to report performance optimistically biases the numbers. The fix
(`find_optimal_threshold()` in `src/models/evaluator.py`) searches the
threshold on the **validation** split instead - already used for early
stopping - and evaluates it on the test split only once, with no further
search there.

The honest before/after, on the same trained model:

| Metric | Before (threshold picked on test) | After (threshold picked on validation) |
|---|---|---|
| Threshold | 0.955 | 0.961 |
| Precision | 83.2% | 83.7% |
| Recall | 80.6% | 78.6% |
| F1 | 0.819 | 0.811 |

Recall and F1 both come down slightly - the "before" numbers were mildly
optimistic. That's the point of fixing it: the "after" numbers are the ones
that actually generalize to transactions the threshold-selection process
never saw.

### Hyperparameter search: a second bug, then a real improvement

The first version of `--tune` searched `max_depth`/`learning_rate`/
`n_estimators` together, but early stopping isn't applied during the CV
search (XGBoost's sklearn API needs a per-fold `eval_set` for that, which
cross-validation doesn't cleanly provide) - so every candidate trained its
full `n_estimators` regardless of overfitting, a different regime than the
final model, which stops early. A `learning_rate` that looked good when
run to completion under CV could behave very differently once early
stopping cut it short in real training. Concretely, this search picked
`learning_rate=0.1` and scored *worse* than the hand-picked defaults on
the held-out test split (precision 72.6% vs. 83.7%, F1 ~0.755 vs. 0.811)
- the search was optimizing for a training regime the final model never
actually used.

The fix: `n_estimators` is no longer searched. It's fixed at the same
ceiling the hand-picked defaults use (`N_ESTIMATORS_CEILING` in
`training_config.py`), so early stopping decides the real count the same
way for every candidate. Re-run with that fix, the search found
`learning_rate=0.2, max_depth=6` - these are now the defaults in
`training_config.py`.

Before adopting them as the default, the two configurations were compared
with bootstrap confidence intervals (1,000 resamples,
`scripts/compare_hyperparameter_configs.py`) computed on the
**validation** split, not test: test is reserved for the one-time
held-out report above, and comparing candidate configurations against it
first would be the same leakage this project documents removing from the
decision threshold itself - it would let the final report be quietly
shaped by which configuration got to see the test split first.

| Metric | Previous defaults (lr=0.05, depth=5) | New defaults (lr=0.2, depth=6) | Overlap? |
|---|---|---|---|
| Precision | 87.5% [75.7%, 97.0%] | 97.3% [90.6%, 100%] | Barely - point estimates sit just outside each other's interval |
| Recall | 71.4% [58.3%, 84.2%] | 73.5% [61.2%, 86.0%] | Yes, heavily - not distinguishable from noise |
| F1 | 0.787 [0.677, 0.875] | 0.837 [0.741, 0.914] | Partially |
| PR-AUC | 0.676 [0.526, 0.804] | 0.786 [0.668, 0.897] | Mostly - substantial overlap |

With only ~49 fraud cases in the validation split (about half the test
split's), these intervals are wide enough that every metric overlaps to
some degree - the honest reading is "directionally better on all four
metrics, not cleanly proven better on any one of them," which is a more
modest claim than a test-split comparison would have supported. The new
configuration was adopted on that consistent direction, together with
being the configuration `--tune`'s own search (a separate, internal
3-fold cross-validation within the training split) actually selected. The
"Current model performance" table above reports what this one pre-chosen
configuration achieves on the held-out test split - a single evaluation,
not the comparison that picked it.

## Model artifact & runtime parity

The API serves predictions from `artifacts/model.onnx` by default (a
`PickleBackend`/`OnnxBackend` pair behind one shared interface - see
`src/services/inference_backend.py`), not the pickled scaler/model
directly. Three reasons, in order of how much they matter:

1. **The serving artifact shouldn't be a pickle.** A pickle is tied to
   exact Python/xgboost/scikit-learn versions, breaks silently on an
   upgrade, and executes arbitrary code on load. ONNX is a declarative,
   versioned, inspectable format instead.
2. **Portability toward on-device inference.** ONNX is the natural
   intermediate step toward Core ML - the same model that serves the API
   should be able to run inside an iOS app.
3. **Parity discipline is what makes swapping a model safe.** If you can't
   demonstrate two inference paths produce the same output on the same
   input, you can't change a backend, a library version, or a runtime
   without crossing your fingers. The parity test below is what turns "I
   exported to ONNX" into "I know the export is correct."

`INFERENCE_BACKEND` (an env var read by `src/core/config.py`, see
`.env.example`) can be set to `"pickle"` to force the fallback path; if the
ONNX artifact is missing or fails to load,
`ModelState` falls back to it automatically and logs a warning (see
`src/api/dependencies.py`) - a version-sensitive export step shouldn't be
able to take the whole API down when a working fallback exists.

### Parity, checked in CI on every push

`tests/test_onnx_parity.py` runs against the real committed artifacts and
a fixture built by `scripts/build_parity_fixture.py` from the actual test
split (`tests/fixtures/test_split_sample.npz`, committed - no need for the
150MB Kaggle CSV in CI): a uniform random sample of that split, plus every
row where the two backends' probabilities actually diverge past a small
floor, so the fixture can't end up excluding the only rows that would
make this test fail.

- max `|p_pickle - p_onnx|` = **0.0787** on the real held-out test split
  (10 of 56,962 rows exceed a 1e-4 tolerance). Both backends emit
  float32, so this isn't a float32-vs-float64 rounding gap - it's the
  converted tree graph taking a different branch than the original model
  on a small number of rows.
- **100%** decision agreement between backends at the real threshold
  (~0.998), across the entire test split - no row comes within an order
  of magnitude of flipping a decision, which is what actually matters for
  what a user of the API experiences.
- The fixture also stores the pickle backend's probabilities at the time
  it was built, so the test doubles as a regression check against a
  silent behavior change from a future xgboost/scikit-learn upgrade -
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

**ONNX is slower here, on every metric** - worth saying plainly rather
than picking whichever numbers flatter the choice already made. The
likely cause: the graph takes one named tensor per feature (29 separate
inputs) rather than a single `[N, 29]` tensor, because the scaler's
`ColumnTransformer` selects `Amount` by column name - skl2onnx needs a
matching named input per column to resolve that at conversion time. That
fragmentation adds per-call overhead onnxruntime doesn't get to amortize
on a model this small (a few hundred shallow trees). None of this changes
why ONNX is the default here: none of the three reasons above were about
speed.

## Beyond point metrics: calibration, cost, and generalization

The metrics above answer "how good is the model at threshold 0.998,
measured with a stratified random split, trained with SMOTE?" Each of
those three choices is a decision, not a given - this section checks
whether they were the right ones. All numbers below come from
`scripts/run_ablation.py`, `scripts/find_cost_optimal_threshold.py`, and
`scripts/run_temporal_split_comparison.py`, run against the real held-out
test split (results saved to `artifacts/*.json`).

### Imbalance-handling strategy: SMOTE vs. scale_pos_weight vs. a linear baseline

Production trains on SMOTE-resampled data. Two alternatives, trained on
the same split with the same tree hyperparameters, for comparison:

| Variant | Threshold | Precision | Recall | F1 | PR-AUC | Brier score |
|---|---|---|---|---|---|---|
| SMOTE (production) | 0.998 | 96.1% [91.3%, 100%] | 75.5% [67.3%, 83.8%] | 0.846 | 0.867 [0.802, 0.924] | 0.00057 |
| scale_pos_weight (576.9, no resampling) | 0.811 | 89.0% [81.9%, 95.1%] | 82.7% [74.7%, 89.4%] | 0.857 | 0.881 [0.819, 0.933] | 0.00047 |
| Logistic regression (balanced, linear baseline) | 1.000 | 83.0% [75.0%, 90.4%] | 79.6% [71.4%, 87.2%] | 0.812 | 0.719 [0.622, 0.814] | 0.02240 |

Honest reading: SMOTE and `scale_pos_weight` are **not distinguishable**
on precision, recall, F1, or PR-AUC - their confidence intervals overlap
heavily. What does separate them is calibration (next section) and
usability: `scale_pos_weight` needs no resampling step and lands on a
threshold (0.811) that's far easier to reason about and monitor than
0.998. The linear baseline, in contrast, is clearly and distinguishably
worse on PR-AUC - its interval (0.622-0.814) barely touches the tree
models' (0.802-0.933) - confirming the nonlinear boundary XGBoost is
fitting is doing real work, not just adding complexity for its own sake.

### Is the model calibrated? Reliability diagram and Brier score

![Reliability diagram](artifacts/reliability_diagram.png)

A well-calibrated model's points sit on the diagonal: when it says "70%
fraud probability," 70% of those rows should actually be fraud. Binning
by predicted probability doesn't work the usual ways here - with ~0.17%
fraud, equal-width bins dump nearly everything into the first bin, and
equal-count quantile bins fare no better, since even the top 10%-by-count
bin is still overwhelmingly confident true negatives. `reliability_diagram_data()`
(`src/models/calibration.py`) bins on a **log scale of predicted
probability** instead, which is what actually resolves the tiny
high-confidence tail where fraud lives.

The diagram shows what the Brier scores above already suggested: SMOTE's
highest-probability bin sits visibly below the diagonal (~0.67 predicted
vs. ~0.51 observed) - its confidence is inflated, a known side effect of
training on synthetically rebalanced data. `scale_pos_weight` tracks the
diagonal closely (~0.93 predicted vs. ~0.82 observed). The linear
baseline never gets confident at all - its highest bin barely clears
0.07 - and that's consistent with its much *higher* (worse) Brier score:
with ~0.17% fraud, Brier score is dominated by how close to 0 a model
gets on the overwhelming majority of true negatives, and a model that
never commits strongly in either direction pays for that on every one of
them, even though it isn't confidently wrong the way SMOTE's inflated
tail is.

### Picking an operating threshold by cost, not F1

F1 treats a false positive and a missed fraud as equally costly. No fraud
team believes that - a real trade-off needs real dollar figures.
`find_cost_optimal_threshold()` sweeps thresholds minimizing actual
expected cost, using each test row's real `Amount` as the cost of a
missed fraud (a fraud that slips through costs exactly what it stole) and
an assumed flat cost per false positive (this dataset has no real figure
for "cost of a wrongly-declined transaction," so it's swept across a few
illustrative values rather than presented as one guess):

![Cost curve](artifacts/cost_curve.png)

| FP cost assumption | Cost-optimal threshold | Cost at that threshold | Cost at the F1-optimal threshold (0.998) |
|---|---|---|---|
| Low ($5) | 0.910 | $2,886 | $3,277 |
| Medium ($25) | 0.910 | $3,126 | $3,337 |
| High ($100) | 0.910 | $4,026 | $3,562 |

(Both costs are evaluated exactly, via `cost_at_threshold()`, not read
off the nearest of a sweep's grid points - that grid is coarse enough to
land on a neighboring threshold with a different false-positive count
than the threshold of interest actually has.)

The cost-optimal threshold is selected on the **validation** split and
its cost evaluated once, exactly, on the held-out test split - selecting
it on test, as an earlier version of this analysis did, is the same
leakage this project documents removing from the decision threshold
itself, and it mattered here: the validation-selected threshold (0.910)
is higher than what a test-selected sweep would have picked (0.854), and
the two disagree about whether moving away from the F1-optimal threshold
is worth it at all.

At the low and medium FP-cost assumptions, moving to 0.910 still reduces
expected cost, by 11.9% and 6.3% respectively. At the high ($100)
assumption, it does not: cost at 0.910 is $4,026, about 13% *more* than
the $3,562 at the F1-optimal threshold - a looser threshold flags more
false positives, and at $100 apiece those now outweigh the fraud it
additionally catches. An earlier, test-selected version of this analysis
reported savings at every FP-cost assumption tested; that conclusion does
not survive an honest selection procedure.

The cost-optimal threshold landing on exactly the same value (0.910)
across all three FP-cost assumptions is a property of the **validation**
split's probability distribution now, not the test split's: predicted
probabilities there are similarly bimodal (most rows sit near 0.0 or 1.0
confidence, very few in between), producing the same kind of flat plateau
described in earlier versions of this analysis. That plateau is part of
why the high-cost scenario goes wrong - a threshold chosen on one finite
sample's plateau doesn't necessarily sit on the corresponding plateau of
a different finite sample (the test split), and near a cost curve's
minimum, a small shift between splits is enough to flip whether the move
helps or hurts. The practical conclusion is more modest than a single
"moving the threshold saves money" claim: this threshold is worth
adopting if false positives are cheap, worth checking carefully if they
are not, and a plateau observed on one split is not a guarantee about
another.

### Does performance hold up on future transactions?

Stratified random splitting (used everywhere else in this README) shuffles
all transactions together before splitting train/validation/test - the
model can end up trained on rows that occur chronologically *after* some
of its own test rows. A deployed model never gets that luxury: it only
ever sees the future. `scripts/run_temporal_split_comparison.py` sorts by
the dataset's `Time` column and cuts chronologically (earliest 70% train,
next 10% validation, last 20% test) instead, training the same
SMOTE+XGBoost approach as production on each split for a fair comparison:

| Split | Train / val / test fraud rate | Threshold | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|
| Stratified random (production) | 0.173% / 0.172% / 0.172% | 0.998 | 96.1% [91.3%, 100%] | 75.5% [67.3%, 83.8%] | 0.846 | 0.867 [0.802, 0.924] |
| Temporal (chronological) | 0.193% / 0.116% / 0.132% | 0.972 | 94.7% [88.1%, 100%] | 72.0% [60.6%, 81.8%] | 0.818 | 0.783 [0.684, 0.868] |

Two honest observations, not one reassuring one:

1. Fraud isn't evenly distributed across the two-day window - the
   chronological test slice (the later transactions) has a noticeably
   lower fraud rate than the earlier training slice. A temporally
   deployed model would be scored on a naturally different fraud rate
   than it trained on, which a random split hides entirely.
2. Point estimates are directionally lower under the temporal split
   (PR-AUC 0.783 vs. 0.867), but with only ~75 fraud cases in the
   temporal test slice, the confidence intervals overlap substantially
   with the random split's (0.684-0.868 vs. 0.802-0.924) - this single
   comparison can't distinguish "genuinely worse at generalizing to the
   future" from "this particular 56,962-row slice happened to be a bit
   harder." It's suggestive, not proof, and it's exactly the kind of gap
   a stratified random split can't reveal on its own.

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
  10% fraud rate, the production model flags 31.8% of the generated fraud
  rows, well below its 75.5% recall on the real test split, since a real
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
