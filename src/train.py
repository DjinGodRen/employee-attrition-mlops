"""Train a preprocessing and logistic-regression pipeline with MLflow tracking."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

if __package__:
    from .model import EmployeeAttritionModel
else:
    from model import EmployeeAttritionModel


def load_config(config_path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(config_path).resolve()
    with path.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file), path.parent.parent


def build_model(
    frame: pd.DataFrame,
    target: str,
    max_iter: int = 2000,
    learning_rate: float = 0.05,
    regularization_c: float = 1.0,
    class_weight: str | None = "balanced",
    random_state: int = 42,
    estimator_type: str = "gradient_descent",
    tolerance: float = 1e-7,
) -> EmployeeAttritionModel:
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' is missing from training data.")
    return EmployeeAttritionModel(
        max_iter=max_iter,
        learning_rate=learning_rate,
        regularization_c=regularization_c,
        class_weight=class_weight,
        random_state=random_state,
        estimator_type=estimator_type,
        tolerance=tolerance,
    )


def get_data_version(root: Path, raw_data_path: str, explicit_version: str | None = None) -> str:
    if explicit_version:
        return explicit_version

    pointer_path = root / f"{raw_data_path}.dvc"
    if pointer_path.exists():
        with pointer_path.open(encoding="utf-8") as pointer_file:
            pointer = yaml.safe_load(pointer_file)
        outputs = pointer.get("outs", [])
        if outputs and outputs[0].get("md5"):
            return f"dvc-md5:{outputs[0]['md5']}"

    raw_path = root / raw_data_path
    if raw_path.exists():
        digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        return f"sha256:{digest}"
    return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--train", help="Training CSV; defaults to the configured path.")
    parser.add_argument("--validation", help="Validation CSV; defaults to the configured path.")
    parser.add_argument("--model", help="Output model file; defaults to the configured path.")
    parser.add_argument(
        "--estimator-type",
        choices=["gradient_descent", "sklearn_logistic_regression"],
        help="Override model.estimator_type.",
    )
    parser.add_argument("--regularization-c", type=float, help="Override model.regularization_c.")
    parser.add_argument("--run-name", help="Optional MLflow run name.")
    parser.add_argument("--sweep-id", help="Tag this run as part of a hyperparameter sweep.")
    parser.add_argument("--data-version", help="Data version label; defaults to the DVC hash when available.")
    args = parser.parse_args()

    config, root = load_config(args.config)
    train_path = Path(args.train) if args.train else root / config["paths"]["train_data"]
    validation_path = (
        Path(args.validation)
        if args.validation
        else root / config["paths"]["validation_data"]
    )
    model_path = Path(args.model) if args.model else root / config["paths"]["model"]
    if not train_path.is_absolute():
        train_path = root / train_path
    if not validation_path.is_absolute():
        validation_path = root / validation_path
    if not model_path.is_absolute():
        model_path = root / model_path

    target = config["data"]["target"]
    model_config = config["model"]
    if model_config["type"] != "logistic_regression":
        raise ValueError(f"Unsupported model type: {model_config['type']}")
    max_iter = model_config["max_iter"]
    learning_rate = model_config["learning_rate"]
    tolerance = model_config["tolerance"]
    estimator_type = args.estimator_type or model_config["estimator_type"]
    regularization_c = (
        args.regularization_c
        if args.regularization_c is not None
        else model_config["regularization_c"]
    )
    class_weight = model_config["class_weight"]
    random_state = config["data"]["random_state"]
    data_version = get_data_version(root, config["paths"]["raw_data"], args.data_version)
    frame = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)
    model = build_model(
        frame,
        target,
        max_iter=max_iter,
        learning_rate=learning_rate,
        regularization_c=regularization_c,
        class_weight=class_weight,
        random_state=random_state,
        estimator_type=estimator_type,
        tolerance=tolerance,
    )
    model.fit(frame.drop(columns=[target]), frame[target])
    predictions = model.predict(validation.drop(columns=[target]))
    validation_metrics = {
        "accuracy": float(accuracy_score(validation[target], predictions)),
        "f1": float(f1_score(validation[target], predictions, pos_label="Yes", zero_division=0)),
        "precision": float(precision_score(validation[target], predictions, pos_label="Yes", zero_division=0)),
        "recall": float(recall_score(validation[target], predictions, pos_label="Yes", zero_division=0)),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    import mlflow
    import mlflow.pyfunc

    class AttritionPyfuncModel(mlflow.pyfunc.PythonModel):
        def __init__(self, fitted_model: EmployeeAttritionModel) -> None:
            self.model = fitted_model

        def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> Any:
            return self.model.predict(model_input)

    tracking_uri = (root / config["paths"]["tracking_uri"]).resolve()
    mlflow.set_tracking_uri(tracking_uri.as_uri())
    mlflow.set_experiment("employee-attrition")
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(
            {
                "model_type": model_config["type"],
                "estimator_type": estimator_type,
                "estimator_api": "scikit-learn",
                "estimator_library": (
                    "project-custom"
                    if estimator_type == "gradient_descent"
                    else "scikit-learn"
                ),
                "max_iter": max_iter,
                "regularization_c": regularization_c,
                "class_weight": class_weight,
                "random_state": random_state,
                "minimum_f1": model_config["minimum_f1"],
                "training_rows": len(frame),
                "feature_count": len(frame.columns) - 1,
                "data_version": data_version,
            }
        )
        if estimator_type == "gradient_descent":
            mlflow.log_params({"learning_rate": learning_rate, "tolerance": tolerance})
        mlflow.log_metrics(validation_metrics)
        if args.sweep_id:
            mlflow.set_tag("sweep_id", args.sweep_id)
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=AttritionPyfuncModel(model),
        )
        mlflow.log_artifact(str(model_path), artifact_path="readable_model_json")
    print(f"Data version: {data_version}")
    print(f"Validation metrics: {validation_metrics}")
    print(f"Saved model to {model_path} and logged the run to {tracking_uri}.")


if __name__ == "__main__":
    main()