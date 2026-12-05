"""Compare custom gradient descent with the library estimator on validation data."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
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
    model_path = root / config["paths"]["model"]
    regularization_values = config["experiments"]["regularization_c_values"]
    estimator_types = config["experiments"]["estimator_types"]
    if len(regularization_values) != 5:
        raise ValueError("Exactly five regularization values are required for the experiment sweep.")
    if not estimator_types:
        raise ValueError("At least one estimator type is required for the experiment sweep.")
    sweep_id = uuid.uuid4().hex

    for estimator_type in estimator_types:
        for regularization_c in regularization_values:
            candidate_path = model_path.with_name(
                f"{model_path.stem}_{estimator_type}_c_{regularization_c:g}{model_path.suffix}"
            )
            command = [
                sys.executable,
                str(train_script),
                "--config",
                str(config_path),
                "--estimator-type",
                estimator_type,
                "--regularization-c",
                str(regularization_c),
                "--run-name",
                f"{estimator_type}-c-{regularization_c:g}",
                "--sweep-id",
                sweep_id,
                "--model",
                str(candidate_path),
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
        filter_string=(
            f"tags.sweep_id = '{sweep_id}' "
            "and params.estimator_api = 'scikit-learn' "
            "and attributes.status = 'FINISHED'"
        ),
        order_by=["metrics.f1 DESC"],
        max_results=len(regularization_values) * len(estimator_types),
    )
    if runs.empty or "metrics.f1" not in runs:
        raise SystemExit("The experiment runs did not log an F1 metric.")

    best_run = runs.iloc[0]
    best_c = float(best_run["params.regularization_c"])
    best_estimator_type = best_run["params.estimator_type"]
    best_model_path = model_path.with_name(
        f"{model_path.stem}_{best_estimator_type}_c_{best_c:g}{model_path.suffix}"
    )
    if not best_model_path.exists():
        raise SystemExit(f"Could not find the JSON model for best regularization C={best_c:g}.")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_model_path, model_path)
    print(
        f"Best validation run {best_run['run_id']} ({best_estimator_type}, C={best_c:g}) "
        f"achieved F1={best_run['metrics.f1']:.3f}; "
        f"saved its model to {model_path}."
    )


if __name__ == "__main__":
    main()