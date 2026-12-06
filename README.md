# Employee Attrition MLOps

An end-to-end, reproducible employee attrition classification project with DVC-managed input data, a scikit-learn-compatible handwritten gradient-descent estimator, a scikit-learn `LogisticRegression` baseline, MLflow experiment tracking, model and drift gates, and CI.

## Architecture

```mermaid
flowchart LR
	A["Kaggle CSV (DVC)"] --> B["Validate, clean, split"]
	B --> C["Train 2 estimators × 5 C values"]
	C --> D["Select by validation F1"]
	D --> E["Evaluate once on held-out test"]
	B --> F["Simulate production drift"]
	F --> G["Evidently report and drift gate"]
```

## Portfolio Summary

### Business question

Can employee attributes help identify groups that may benefit from voluntary retention support? This project builds and compares two logistic-regression estimators and demonstrates a reproducible path from data validation through monitoring.

### Data and method

The analysis uses the full 1,470-row IBM HR Analytics Attrition dataset. Stratified splits produce 940 training, 236 validation, and 294 test rows. Five regularization strengths are compared for both the custom gradient-descent estimator and scikit-learn's built-in estimator. Model selection uses validation F1; the test set is held out until the selected model is evaluated.

### What “handwritten” means

“Handwritten” describes how the estimator algorithm is implemented in `src/model.py`; it does not mean the model's coefficients or employee information are entered by hand. During `.fit()`, the estimator reads the training rows, calculates gradients, and learns its coefficients automatically. The scikit-learn-compatible API allows the custom estimator to be compared with the library's `LogisticRegression` baseline.

### Held-out test results

The selected gradient-descent model (`C=10`) achieved:

| Metric | Test result |
| --- | ---: |
| Accuracy | 0.772 |
| Precision | 0.398 |
| Recall | 0.702 |
| F1 | 0.496 |

Best validation-F1 comparison (the test split is not used for selection):

| Estimator | Best `C` | Validation F1 |
| --- | ---: | ---: |
| Handwritten gradient descent | 3 and 10 (tie) | 0.504 |
| scikit-learn `LogisticRegression` | 1 | 0.500 |

The model identifies about 70% of attrition cases in this test split, but precision below 0.40 means many flagged cases did not attrit. It may be useful for evaluating aggregate, voluntary retention-support programs; these results do not justify decisions about individual employees.

### Limitations and responsible use

This is a small, single-source observational dataset and one random holdout, not proof of performance across organizations or time. Associations are not causal explanations. Before any operational use, validate on recent data, evaluate subgroup performance and potential disparate impact, check calibration, and involve HR/legal stakeholders. Do not use the score as a basis for hiring, firing, compensation, promotion, or other adverse individual decisions.

The comparison table is in `reports/experiment_comparison.csv`; it contains validation results for all ten estimator/configuration runs. Final test metrics are kept separately in `reports/metrics.json`.

### Suggested next improvements

- Configure shared DVC storage so reviewers can retrieve the full dataset from a fresh clone.
- Repeat model selection with stratified cross-validation and report score variability, not only one validation split.
- Assess calibration and subgroup performance, then validate any retention-support workflow with domain experts and affected stakeholders.

## Setup

Use Python 3.11. Create and activate a virtual environment, then install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## GitHub Codespaces

The Codespaces dev container installs only `requirements-test.txt` on creation, so the workspace and test suite start without pulling the full DVC, Evidently, and MLflow stack. To run training, experiment tracking, DVC commands, or drift monitoring, install the full pinned set with `python -m pip install -r requirements.txt`. For faster repeat launches, enable a Codespaces prebuild for the `main` branch in the repository's Codespaces settings.

Place the Kaggle HR attrition CSV at `data/raw/hr_attrition.csv`. The expected target column is `Attrition` with `Yes` and `No` labels. Raw CSVs are excluded from Git. The repository configures a default local DVC remote at `../../employee-attrition-mlops-dvc-remote` relative to the project root:

```powershell
dvc add -f data/raw/hr_attrition.csv
dvc push
git add .dvc/config data/raw/hr_attrition.csv.dvc
```

Commit the DVC pointer, not the raw CSV. The current pointer references the full 1,470-row Kaggle dataset; the committed sample fixture is reserved for tests and CI. The configured DVC remote is local to this machine, so `dvc pull` from another clone will work only if the remote directory is shared at the same path. For portable access, configure shared DVC storage, push the dataset there, and commit the updated `.dvc/config`.

## Run the pipeline

```powershell
python src/preprocess.py
python src/train.py
python src/evaluate.py
python src/run_experiments.py
python src/compare_experiments.py
python src/monitor_drift.py
```

Preprocessing removes duplicate rows, validates and normalizes the target, injects a small reproducible amount of feature missingness, then creates stratified train/validation/test splits. The default 60/20/20 split of 1,470 rows produces 940 train, 236 validation, and 294 test rows (split rounding can shift one row between train and validation). Hyperparameter selection uses validation metrics only; `evaluate.py` evaluates the selected model once on the untouched test split. The model's imputation and scaling statistics are fit on training data only. Evaluation writes `reports/metrics.json` and exits nonzero when test F1 falls below `model.minimum_f1`. Drift monitoring writes `reports/drift_report.html` and enforces the configured drift-share gate.

For a complete local run using only the committed fixture:

The fixture is intentionally tiny and synthetic. Its metrics are only a CI smoke test; they are not a model-quality estimate. Use the full 1,470-row Kaggle CSV for training and generalization analysis.

```powershell
python src/preprocess.py --input tests/fixtures/sample_hr_attrition.csv
python src/run_experiments.py --data-version sample-fixture
python src/evaluate.py
python src/monitor_drift.py
```

## Experiment tracking

The editable implementation and JSON persistence are in `src/model.py`. The custom gradient-descent classifier implements scikit-learn's estimator API; the sweep also includes the built-in `LogisticRegression` estimator as a baseline. Training saves estimator coefficients and encoder state as UTF-8 JSON at `models/attrition_model.json`, and logs a custom MLflow pyfunc artifact to the local `mlruns/` store under the `employee-attrition` experiment. Inspect the MLflow runs with:

```powershell
mlflow ui --backend-store-uri ./mlruns
```

Each run logs configured hyperparameters, estimator type, the DVC hash or supplied data-version label, validation F1, accuracy, precision, recall, the model artifact, and a readable JSON copy. `src/run_experiments.py` evaluates five regularization strengths for both estimators, ranks only the current sweep by validation F1, and saves the best JSON model. `src/compare_experiments.py` queries MLflow with `mlflow.search_runs()` and exports `reports/experiment_comparison.csv` with all matching validation runs; use `--metric accuracy` to rank the printed table by accuracy instead. The final untouched test metrics remain separate in `reports/metrics.json`. CI uploads its local `mlruns/` store as an Actions artifact.

Run the test suite with:

```powershell
pytest tests/ -v
```

## Configuration and CI

Paths, split settings, missingness, model hyperparameters, quality threshold, and drift threshold live in `configs/config.yaml`. GitHub Actions runs on pushes to `main` and pull requests targeting `main`; its `train` job depends on the full `test` suite, then preprocesses the committed sample, logs five experiments, and evaluates the best model against the configured threshold.

## Repository layout

- `src/`: preprocessing, training, evaluation, experiment comparison, and drift monitoring.
- `tests/`: preprocessing, data validation, and model validation coverage.
- `data/raw/`: local Kaggle input, tracked through DVC rather than Git.
- `data/processed/`, `models/`, `mlruns/`: generated local artifacts excluded from Git.
- `reports/`: generated local evaluation metrics and drift HTML report.