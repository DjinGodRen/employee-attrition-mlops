"""Evaluate a saved model and fail when its test F1 misses the configured gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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


def evaluate_predictions(actual: pd.Series, predicted: Any) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, pos_label="Yes", zero_division=0)),
        "recall": float(recall_score(actual, predicted, pos_label="Yes", zero_division=0)),
        "f1": float(f1_score(actual, predicted, pos_label="Yes", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--test", help="Test CSV; defaults to the configured path.")
    parser.add_argument("--model", help="Model file; defaults to the configured path.")
    args = parser.parse_args()

    config, root = load_config(args.config)
    test_path = Path(args.test) if args.test else root / config["paths"]["test_data"]
    model_path = Path(args.model) if args.model else root / config["paths"]["model"]
    if not test_path.is_absolute():
        test_path = root / test_path
    if not model_path.is_absolute():
        model_path = root / model_path

    target = config["data"]["target"]
    test = pd.read_csv(test_path)
    model = EmployeeAttritionModel.load(model_path)
    metrics = evaluate_predictions(test[target], model.predict(test.drop(columns=[target])))
    reports_dir = root / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    if metrics["f1"] < config["model"]["minimum_f1"]:
        raise SystemExit(
            f"Model gate failed: F1 {metrics['f1']:.3f} is below "
            f"{config['model']['minimum_f1']:.3f}."
        )


if __name__ == "__main__":
    main()