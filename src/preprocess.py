"""Validate, perturb, and split the employee attrition dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(config_path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(config_path).resolve()
    with path.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file), path.parent.parent


def validate_input_frame(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Input dataset is empty.")
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' is missing.")

    cleaned = frame.drop_duplicates().dropna(subset=[target]).copy()
    labels = cleaned[target].astype(str).str.strip().str.lower()
    label_map = {
        "yes": "Yes",
        "no": "No",
        "1": "Yes",
        "0": "No",
        "true": "Yes",
        "false": "No",
    }
    normalized = labels.map(label_map)
    if normalized.isna().any():
        invalid = sorted(labels[normalized.isna()].unique().tolist())
        raise ValueError(f"Unsupported target labels: {invalid}")
    cleaned[target] = normalized
    return cleaned.dropna(axis=1, how="all")


def inject_missing_values(
    frame: pd.DataFrame,
    target: str,
    fraction: float = 0.02,
    random_state: int = 42,
) -> pd.DataFrame:
    if not 0 <= fraction < 1:
        raise ValueError("missing_fraction must be at least 0 and less than 1.")

    result = frame.copy()
    rng = np.random.default_rng(random_state)
    for column in result.columns:
        if column == target or result[column].empty:
            continue
        count = int(len(result) * fraction)
        if fraction > 0 and count == 0:
            count = 1
        if count:
            rows = rng.choice(result.index.to_numpy(), size=min(count, len(result)), replace=False)
            result.loc[rows, column] = pd.NA
    return result


def preprocess_data(
    frame: pd.DataFrame,
    target: str,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
    missing_fraction: float = 0.02,
    drop_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cleaned = validate_input_frame(frame, target)
    cleaned = cleaned.drop(columns=[column for column in drop_columns if column in cleaned.columns])
    if len(cleaned) < 4:
        raise ValueError("At least four valid rows are required to split the dataset.")
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("test_size and validation_size must be between 0 and 1.")
    perturbed = inject_missing_values(cleaned, target, missing_fraction, random_state)
    stratify = perturbed[target] if perturbed[target].value_counts().min() >= 2 else None
    train_validation, test = train_test_split(
        perturbed,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    validation_stratify = (
        train_validation[target]
        if train_validation[target].value_counts().min() >= 2
        else None
    )
    train, validation = train_test_split(
        train_validation,
        test_size=validation_size,
        random_state=random_state,
        stratify=validation_stratify,
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--input", help="CSV source; defaults to the configured raw dataset.")
    parser.add_argument("--output-dir", help="Directory for train.csv and test.csv.")
    args = parser.parse_args()

    config, root = load_config(args.config)
    input_path = Path(args.input) if args.input else root / config["paths"]["raw_data"]
    output_dir = Path(args.output_dir) if args.output_dir else root / config["paths"]["processed_dir"]
    if not input_path.is_absolute():
        input_path = root / input_path
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    settings = config["data"]
    frame = pd.read_csv(input_path)
    train, validation, test = preprocess_data(
        frame,
        target=settings["target"],
        test_size=settings["test_size"],
        validation_size=settings["validation_size"],
        random_state=settings["random_state"],
        missing_fraction=settings["missing_fraction"],
        drop_columns=tuple(settings.get("drop_columns", [])),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    validation.to_csv(output_dir / "validation.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    print(
        f"Wrote {len(train)} training, {len(validation)} validation, "
        f"and {len(test)} test rows to {output_dir}."
    )


if __name__ == "__main__":
    main()