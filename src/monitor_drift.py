"""Generate an Evidently data drift report and enforce the configured drift gate."""

from __future__ import annotations

import argparse
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset


def find_drift_share(value: Any) -> float | None:
    if isinstance(value, dict):
        for key in ("share_of_drifted_columns", "share_of_drifted_features", "share"):
            if key in value and isinstance(value[key], Real):
                return float(value[key])
        for nested in value.values():
            found = find_drift_share(nested)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = find_drift_share(nested)
            if found is not None:
                return found
    return None


def find_drifted_features(value: Any, threshold: float) -> list[str]:
    features: set[str] = set()
    if isinstance(value, dict):
        metrics = value.get("metrics")
        if isinstance(metrics, list):
            for metric in metrics:
                metric_id = metric.get("metric_id", "")
                if not metric_id.startswith("ValueDrift(column="):
                    continue
                score = metric.get("value")
                if isinstance(score, Real) and float(score) < threshold:
                    feature = metric_id.removeprefix("ValueDrift(column=").rsplit(")", 1)[0]
                    feature = feature.split(",threshold=", 1)[0]
                    features.add(feature)
    elif isinstance(value, list):
        for nested in value:
            features.update(find_drifted_features(nested, threshold))
    return sorted(features)


def simulate_production_data(frame: pd.DataFrame) -> pd.DataFrame:
    simulated = frame.copy()
    if "Age" in simulated.columns:
        simulated["Age"] = simulated["Age"] + 15
    if "MonthlyIncome" in simulated.columns:
        simulated["MonthlyIncome"] = simulated["MonthlyIncome"] * 1.5
    return simulated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--reference", help="Reference CSV; defaults to the training split.")
    parser.add_argument("--current", help="Current CSV; defaults to the test split.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with config_path.open(encoding="utf-8") as config_file:
        config: dict[str, Any] = yaml.safe_load(config_file)
    root = config_path.parent.parent
    reference_path = Path(args.reference) if args.reference else root / config["paths"]["train_data"]
    current_path = Path(args.current) if args.current else root / config["paths"]["test_data"]
    if not reference_path.is_absolute():
        reference_path = root / reference_path
    if not current_path.is_absolute():
        current_path = root / current_path

    target = config["data"]["target"]
    reference = pd.read_csv(reference_path).drop(columns=[target], errors="ignore")
    current = pd.read_csv(current_path).drop(columns=[target], errors="ignore")
    if not args.current:
        current = simulate_production_data(current)
    column_threshold = config["monitoring"]["per_column_drift_threshold"]
    maximum = config["monitoring"]["maximum_drifted_columns_share"]
    column_thresholds = {column: column_threshold for column in reference.columns}
    report = Report(
        metrics=[
            DataDriftPreset(
                drift_share=maximum,
                per_column_threshold=column_thresholds,
            )
        ]
    )
    result = report.run(reference_data=reference, current_data=current)
    reports_dir = root / config["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "drift_report.html"
    result.save_html(str(report_path))

    results = result.dict()
    drift_share = find_drift_share(results)
    if drift_share is None:
        raise SystemExit("Could not read the drifted-column share from Evidently's report output.")
    drifted_features = find_drifted_features(results, column_threshold)
    feature_summary = ", ".join(drifted_features) if drifted_features else "none"
    print(f"Drifted features: {feature_summary}.")
    print(f"Drifted-column share: {drift_share:.3f} (maximum {maximum:.3f}).")
    if drift_share > maximum:
        raise SystemExit(f"Drift gate failed; report saved to {report_path}.")
    print(f"Drift report saved to {report_path}.")


if __name__ == "__main__":
    main()