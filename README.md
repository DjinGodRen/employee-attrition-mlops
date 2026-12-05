# Employee Attrition MLOps

An end-to-end, reproducible employee attrition classification project with DVC-managed input data, a scikit-learn training pipeline, MLflow experiment tracking, model and drift gates, and CI.

## Setup

Use Python 3.11. Create and activate a virtual environment, then install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the Kaggle HR attrition CSV at `data/raw/hr_attrition.csv`. The expected target column is `Attrition` with `Yes` and `No` labels. Raw CSVs are excluded from Git. The repository configures a default local DVC remote at `../../employee-attrition-mlops-dvc-remote` relative to the project root:

```powershell
dvc add -f data/raw/hr_attrition.csv
dvc push
git add .dvc/config data/raw/hr_attrition.csv.dvc
```

Commit the DVC pointer, not the raw CSV. The initial `data/raw/hr_attrition.csv` is seeded from the committed sample fixture because the Kaggle export was not present when this scaffold was prepared; replace it with the full dataset and rerun `dvc add` before real model analysis. A clone can run `dvc pull` when the configured remote is available at the same local path. For collaborators or public CI runners, replace the local remote with shared DVC storage, push the data there, and commit the updated `.dvc/config`. The committed sample fixture keeps tests and CI independent of Kaggle access.

## Run the pipeline

```powershell
python src/preprocess.py
python src/train.py
python src/evaluate.py
python src/run_experiments.py
python src/compare_experiments.py
python src/monitor_drift.py
```

Preprocessing removes duplicate rows, validates and normalizes the target, injects a small reproducible amount of feature missingness, then creates train/test splits. The model pipeline imputes missing feature values using training data only. Evaluation writes `reports/metrics.json` and exits nonzero when F1 falls below `model.minimum_f1`. Drift monitoring writes `reports/drift_report.html` and enforces the configured drift-share gate.

For a complete local run using only the committed fixture:

```powershell
python src/preprocess.py --input tests/fixtures/sample_hr_attrition.csv
python src/run_experiments.py --data-version sample-fixture
python src/evaluate.py
python src/monitor_drift.py
```

## Experiment tracking

Training logs parameters and the scikit-learn model to the local `mlruns/` store under the `employee-attrition` experiment. Inspect it with:

```powershell
mlflow ui --backend-store-uri ./mlruns
```

Each run logs configured hyperparameters, the DVC hash or supplied data-version label, held-out F1, accuracy, precision, recall, and the scikit-learn model artifact. `src/run_experiments.py` runs five different regularization strengths, ranks them by held-out F1, and saves the best model. `src/compare_experiments.py` queries MLflow with `mlflow.search_runs()`; use `--metric accuracy` to rank by accuracy instead. CI uploads its local `mlruns/` store as an Actions artifact.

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
- `reports/`: generated evaluation metrics and drift HTML report, available for versioning.