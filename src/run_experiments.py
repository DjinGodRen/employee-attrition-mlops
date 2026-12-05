"""Run five logistic-regression configurations and retain the best F1 model."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import joblib
import mlflow
import mlflow.sklearn
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-version", help="Optional descriptive data version label.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with config_path.open(encoding="utf-8") as config_file:
        config: dict[str, Any] = yaml.safe_load(config_file)
    root = config_path.parent.parent
    train_script = root / "src" / "train.py"
    regularization_values = config["experiments"]["regularization_c_values"]

    for regularization_c in regularization_values:
        command = [
            sys.executable,
            str(train_script),
            "--config",
            str(config_path),
            "--regularization-c",
            str(regularization_c),
            "--run-name",
            f"logistic-regression-c-{regularization_c:g}",
        ]
        if args.data_version:
            command.extend(["--data-version", args.data_version])
        subprocess.run(command, cwd=root, check=True)

    tracking_uri = (root / config["paths"]["tracking_uri"]).resolve()
    mlflow.set_tracking_uri(tracking_uri.as_uri())
    experiment = mlflow.get_experiment_by_name("employee-attrition")
    if experiment is None:
        raise SystemExit("No 'employee-attrition' MLflow experiment was created.")
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["metrics.f1 DESC"],
        max_results=5,
    )
    if runs.empty or "metrics.f1" not in runs:
        raise SystemExit("The experiment runs did not log an F1 metric.")

    best_run = runs.iloc[0]
    best_model = mlflow.sklearn.load_model(f"runs:/{best_run['run_id']}/model")
    model_path = root / config["paths"]["model"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    print(
        f"Best run {best_run['run_id']} achieved F1={best_run['metrics.f1']:.3f}; "
        f"saved its model to {model_path}."
    )


if __name__ == "__main__":
    main()