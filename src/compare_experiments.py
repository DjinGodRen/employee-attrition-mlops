"""Rank MLflow runs by a selected metric."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--metric", default="f1")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with config_path.open(encoding="utf-8") as config_file:
        config: dict[str, Any] = yaml.safe_load(config_file)
    root = config_path.parent.parent
    tracking_uri = (root / config["paths"]["tracking_uri"]).resolve()
    raw_data_path = config["paths"]["raw_data"]
    pointer_path = root / f"{raw_data_path}.dvc"
    if pointer_path.exists():
        with pointer_path.open(encoding="utf-8") as pointer_file:
            pointer = yaml.safe_load(pointer_file)
        outputs = pointer.get("outs", [])
        data_version = f"dvc-md5:{outputs[0]['md5']}" if outputs and outputs[0].get("md5") else "unavailable"
    else:
        raw_path = root / raw_data_path
        data_version = (
            f"sha256:{hashlib.sha256(raw_path.read_bytes()).hexdigest()}"
            if raw_path.exists()
            else "unavailable"
        )
    mlflow.set_tracking_uri(tracking_uri.as_uri())
    experiment = mlflow.get_experiment_by_name("employee-attrition")
    if experiment is None:
        raise SystemExit("No 'employee-attrition' MLflow experiment exists yet.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            "attributes.status = 'FINISHED' "
            "and params.estimator_api = 'scikit-learn' "
            f"and params.data_version = '{data_version}'"
        ),
        order_by=[f"metrics.{args.metric} DESC"],
        max_results=args.limit,
    )
    if runs.empty:
        raise SystemExit("No runs are available to compare.")
    metric_column = f"metrics.{args.metric}"
    if metric_column not in runs:
        raise SystemExit(f"Metric '{args.metric}' was not logged for these runs.")
    columns = [
        column
        for column in [
            "run_id",
            metric_column,
            "params.estimator_type",
            "params.regularization_c",
            "status",
        ]
        if column in runs
    ]
    print(runs[columns].to_string(index=False))


if __name__ == "__main__":
    main()