"""Feature encoding with scikit-learn logistic regression and JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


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


class LibraryLogisticRegression:
    """JSON-serializable adapter around scikit-learn's LogisticRegression estimator."""

    def __init__(
        self,
        max_iter: int = 2000,
        regularization_c: float = 1.0,
        class_weight: str | None = "balanced",
        random_state: int = 42,
    ) -> None:
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")
        if regularization_c <= 0:
            raise ValueError("regularization_c must be positive.")
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be 'balanced' or None.")

        self.max_iter = max_iter
        self.regularization_c = regularization_c
        self.class_weight = class_weight
        self.random_state = random_state
        self.estimator = LogisticRegression(
            C=regularization_c,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs",
        )

    def fit(self, features: np.ndarray, labels: pd.Series | np.ndarray) -> LibraryLogisticRegression:
        matrix = np.asarray(features, dtype=np.float64)
        normalized_labels = np.asarray(labels).astype(str)
        label_map = {"no": 0.0, "yes": 1.0}
        unknown = sorted(set(value.strip().lower() for value in normalized_labels) - set(label_map))
        if unknown:
            raise ValueError(f"Expected binary Yes/No labels, found: {unknown}")

        targets = np.asarray([value.strip().lower() for value in normalized_labels])
        negative_count = int(np.sum(targets == "no"))
        positive_count = int(np.sum(targets == "yes"))
        if negative_count == 0 or positive_count == 0:
            raise ValueError("Training labels must contain both Yes and No classes.")

        self.estimator.fit(matrix, normalized_labels)
        self.iterations_ = int(self.estimator.n_iter_[0])
        self.feature_count_ = matrix.shape[1]
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self._check_fitted()
        matrix = np.asarray(features, dtype=np.float64)
        return self.estimator.predict_proba(matrix)

    def predict(self, features: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.estimator.predict(np.asarray(features, dtype=np.float64))

    def _check_fitted(self) -> None:
        if not hasattr(self.estimator, "coef_"):
            raise ValueError("LogisticRegression must be fitted before prediction.")


class EmployeeAttritionModel:
    """Readable encoder/classifier composition with JSON model persistence."""

    def __init__(
        self,
        max_iter: int = 2000,
        regularization_c: float = 1.0,
        class_weight: str | None = "balanced",
        random_state: int = 42,
    ) -> None:
        self.max_iter = max_iter
        self.regularization_c = regularization_c
        self.class_weight = class_weight
        self.random_state = random_state
        self.encoder = FeatureEncoder()
        self.classifier = LibraryLogisticRegression(
            max_iter=max_iter,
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
        estimator = self.classifier.estimator
        return {
            "model_type": "employee_attrition_sklearn_logistic_regression",
            "hyperparameters": {
                "max_iter": self.max_iter,
                "regularization_c": self.regularization_c,
                "class_weight": self.class_weight,
                "random_state": self.random_state,
            },
            "encoder": self.encoder.to_dict(),
            "coefficients": estimator.coef_.tolist(),
            "intercept": estimator.intercept_.tolist(),
            "classes": estimator.classes_.tolist(),
            "iterations": self.classifier.iterations_,
        }

    def save(self, path: str | Path) -> None:
        model_path = Path(path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EmployeeAttritionModel:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state.get("model_type") != "employee_attrition_sklearn_logistic_regression":
            raise ValueError("Unsupported serialized model type.")

        model = cls(**state["hyperparameters"])
        model.encoder = FeatureEncoder.from_dict(state["encoder"])
        estimator = model.classifier.estimator
        estimator.coef_ = np.asarray(state["coefficients"], dtype=np.float64)
        estimator.intercept_ = np.asarray(state["intercept"], dtype=np.float64)
        estimator.classes_ = np.asarray(state["classes"])
        estimator.n_features_in_ = len(state["encoder"]["feature_names_out"])
        estimator.n_iter_ = np.asarray([state["iterations"]], dtype=np.int32)
        model.classifier.iterations_ = state["iterations"]
        model.classifier.feature_count_ = len(state["encoder"]["feature_names_out"])
        return model