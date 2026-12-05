"""Project-authored feature encoding and binary logistic regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class FeatureEncoder:
    """Impute and encode mixed numeric and categorical input features."""

    def fit(self, frame: pd.DataFrame) -> FeatureEncoder:
        if frame.empty or frame.shape[1] == 0:
            raise ValueError("Training features must contain rows and columns.")

        self.columns_ = frame.columns.tolist()
        self.numeric_columns_ = frame.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns_ = [
            column for column in self.columns_ if column not in self.numeric_columns_
        ]
        self.numeric_imputations_: dict[str, float] = {}
        self.numeric_means_: dict[str, float] = {}
        self.numeric_scales_: dict[str, float] = {}
        self.categorical_imputations_: dict[str, str] = {}
        self.categories_: dict[str, list[str]] = {}

        feature_names = []
        for column in self.numeric_columns_:
            values = pd.to_numeric(frame[column], errors="coerce")
            non_missing = values.dropna()
            median = float(non_missing.median()) if not non_missing.empty else 0.0
            filled = values.fillna(median).to_numpy(dtype=np.float64)
            mean = float(filled.mean())
            scale = float(filled.std())
            if not np.isfinite(scale) or scale == 0:
                scale = 1.0
            self.numeric_imputations_[column] = median
            self.numeric_means_[column] = mean
            self.numeric_scales_[column] = scale
            feature_names.append(column)

        for column in self.categorical_columns_:
            values = frame[column].dropna().map(str)
            mode = str(values.mode().iloc[0]) if not values.empty else "__missing__"
            filled = frame[column].fillna(mode).map(str)
            categories = sorted(filled.unique().tolist())
            self.categorical_imputations_[column] = mode
            self.categories_[column] = categories
            feature_names.extend(f"{column}=={category}" for category in categories)

        self.feature_names_out_ = feature_names
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        missing_columns = [column for column in self.columns_ if column not in frame.columns]
        if missing_columns:
            raise ValueError(f"Input is missing required columns: {missing_columns}")

        aligned = frame.loc[:, self.columns_]
        blocks = []
        for column in self.numeric_columns_:
            values = pd.to_numeric(aligned[column], errors="coerce")
            filled = values.fillna(self.numeric_imputations_[column]).to_numpy(dtype=np.float64)
            scaled = (filled - self.numeric_means_[column]) / self.numeric_scales_[column]
            blocks.append(scaled.reshape(-1, 1))

        for column in self.categorical_columns_:
            values = aligned[column].fillna(self.categorical_imputations_[column]).map(str).to_numpy()
            categories = self.categories_[column]
            encoded = np.column_stack([values == category for category in categories]).astype(np.float64)
            blocks.append(encoded)

        if not blocks:
            raise ValueError("No encodable feature columns were found.")
        return np.concatenate(blocks, axis=1)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)

    def to_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "columns": self.columns_,
            "numeric_columns": self.numeric_columns_,
            "categorical_columns": self.categorical_columns_,
            "numeric_imputations": self.numeric_imputations_,
            "numeric_means": self.numeric_means_,
            "numeric_scales": self.numeric_scales_,
            "categorical_imputations": self.categorical_imputations_,
            "categories": self.categories_,
            "feature_names_out": self.feature_names_out_,
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> FeatureEncoder:
        encoder = cls()
        encoder.columns_ = state["columns"]
        encoder.numeric_columns_ = state["numeric_columns"]
        encoder.categorical_columns_ = state["categorical_columns"]
        encoder.numeric_imputations_ = state["numeric_imputations"]
        encoder.numeric_means_ = state["numeric_means"]
        encoder.numeric_scales_ = state["numeric_scales"]
        encoder.categorical_imputations_ = state["categorical_imputations"]
        encoder.categories_ = state["categories"]
        encoder.feature_names_out_ = state["feature_names_out"]
        return encoder

    def _check_fitted(self) -> None:
        if not hasattr(self, "columns_"):
            raise ValueError("FeatureEncoder must be fitted before transforming data.")


class LogisticRegressionClassifier:
    """Binary logistic regression trained with L2-regularized gradient descent."""

    def __init__(
        self,
        max_iter: int = 2000,
        learning_rate: float = 0.05,
        regularization_c: float = 1.0,
        class_weight: str | None = "balanced",
        random_state: int = 42,
    ) -> None:
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if regularization_c <= 0:
            raise ValueError("regularization_c must be positive.")
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be 'balanced' or None.")

        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.regularization_c = regularization_c
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, features: np.ndarray, labels: pd.Series | np.ndarray) -> LogisticRegressionClassifier:
        matrix = np.asarray(features, dtype=np.float64)
        normalized_labels = np.asarray(labels).astype(str)
        label_map = {"no": 0.0, "yes": 1.0}
        unknown = sorted(set(value.strip().lower() for value in normalized_labels) - set(label_map))
        if unknown:
            raise ValueError(f"Expected binary Yes/No labels, found: {unknown}")

        targets = np.asarray([label_map[value.strip().lower()] for value in normalized_labels])
        negative_count = int(np.sum(targets == 0))
        positive_count = int(np.sum(targets == 1))
        if negative_count == 0 or positive_count == 0:
            raise ValueError("Training labels must contain both Yes and No classes.")

        sample_weights = np.ones(len(targets), dtype=np.float64)
        if self.class_weight == "balanced":
            sample_weights[targets == 0] = len(targets) / (2 * negative_count)
            sample_weights[targets == 1] = len(targets) / (2 * positive_count)

        design = np.column_stack([np.ones(len(matrix)), matrix])
        rng = np.random.default_rng(self.random_state)
        self.coefficients_ = rng.normal(0.0, 0.01, size=design.shape[1])
        penalty = 1.0 / (self.regularization_c * len(targets))

        for iteration in range(self.max_iter):
            probabilities = self._sigmoid(design @ self.coefficients_)
            gradient = design.T @ (sample_weights * (probabilities - targets)) / len(targets)
            gradient[1:] += penalty * self.coefficients_[1:]
            self.coefficients_ -= self.learning_rate * gradient
            if np.max(np.abs(gradient)) < 1e-7:
                break

        self.iterations_ = iteration + 1
        self.feature_count_ = matrix.shape[1]
        self.classes_ = np.asarray(["No", "Yes"])
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self._check_fitted()
        matrix = np.asarray(features, dtype=np.float64)
        design = np.column_stack([np.ones(len(matrix)), matrix])
        positive_probability = self._sigmoid(design @ self.coefficients_)
        return np.column_stack([1.0 - positive_probability, positive_probability])

    def predict(self, features: np.ndarray) -> np.ndarray:
        probabilities = self.predict_proba(features)[:, 1]
        return np.where(probabilities >= 0.5, "Yes", "No")

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(values, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _check_fitted(self) -> None:
        if not hasattr(self, "coefficients_"):
            raise ValueError("LogisticRegressionClassifier must be fitted before prediction.")


class EmployeeAttritionModel:
    """Readable encoder/classifier composition with JSON model persistence."""

    def __init__(
        self,
        max_iter: int = 2000,
        learning_rate: float = 0.05,
        regularization_c: float = 1.0,
        class_weight: str | None = "balanced",
        random_state: int = 42,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.regularization_c = regularization_c
        self.class_weight = class_weight
        self.random_state = random_state
        self.encoder = FeatureEncoder()
        self.classifier = LogisticRegressionClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            regularization_c=regularization_c,
            class_weight=class_weight,
            random_state=random_state,
        )

    def fit(self, frame: pd.DataFrame, labels: pd.Series | np.ndarray) -> EmployeeAttritionModel:
        encoded = self.encoder.fit_transform(frame)
        self.classifier.fit(encoded, labels)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict(self.encoder.transform(frame))

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(self.encoder.transform(frame))

    def to_dict(self) -> dict[str, Any]:
        self.classifier._check_fitted()
        return {
            "model_type": "employee_attrition_logistic_regression",
            "hyperparameters": {
                "max_iter": self.max_iter,
                "learning_rate": self.learning_rate,
                "regularization_c": self.regularization_c,
                "class_weight": self.class_weight,
                "random_state": self.random_state,
            },
            "encoder": self.encoder.to_dict(),
            "coefficients": self.classifier.coefficients_.tolist(),
            "iterations": self.classifier.iterations_,
        }

    def save(self, path: str | Path) -> None:
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EmployeeAttritionModel:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state.get("model_type") != "employee_attrition_logistic_regression":
            raise ValueError("Unsupported serialized model type.")

        model = cls(**state["hyperparameters"])
        model.encoder = FeatureEncoder.from_dict(state["encoder"])
        model.classifier.coefficients_ = np.asarray(state["coefficients"], dtype=np.float64)
        model.classifier.iterations_ = state["iterations"]
        model.classifier.feature_count_ = len(state["encoder"]["feature_names_out"])
        model.classifier.classes_ = np.asarray(["No", "Yes"])
        return model