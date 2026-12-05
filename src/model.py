"""Scikit-learn-compatible logistic regression estimators with JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression


class FeatureEncoder(BaseEstimator, TransformerMixin):
    """Impute and encode mixed numeric and categorical input features."""

    def fit(self, frame: pd.DataFrame, y: Any = None) -> FeatureEncoder:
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


class GradientDescentLogisticRegression(ClassifierMixin, BaseEstimator):
    """Binary logistic regression trained with L2-regularized gradient descent."""

    def __init__(
        self,
        max_iter: int = 2000,
        learning_rate: float = 0.05,
        regularization_c: float = 1.0,
        class_weight: str | None = "balanced",
        random_state: int = 42,
        tolerance: float = 1e-7,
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
        self.tolerance = tolerance

    def fit(
        self,
        features: np.ndarray,
        labels: pd.Series | np.ndarray,
    ) -> GradientDescentLogisticRegression:
        matrix = np.asarray(features, dtype=np.float64)
        target_labels = np.asarray(labels)
        if matrix.ndim != 2 or matrix.shape[0] != len(target_labels) or matrix.shape[0] == 0:
            raise ValueError("Features must be a non-empty 2D array aligned with labels.")

        self.classes_ = np.unique(target_labels)
        if len(self.classes_) != 2:
            raise ValueError("Training labels must contain exactly two classes.")
        targets = (target_labels == self.classes_[1]).astype(np.float64)

        sample_weights = np.ones(len(targets), dtype=np.float64)
        if self.class_weight == "balanced":
            class_counts = np.bincount(targets.astype(np.int64), minlength=2)
            sample_weights[targets == 0] = len(targets) / (2 * class_counts[0])
            sample_weights[targets == 1] = len(targets) / (2 * class_counts[1])

        self.coef_ = np.zeros((1, matrix.shape[1]), dtype=np.float64)
        self.intercept_ = np.zeros(1, dtype=np.float64)
        penalty = 1.0 / (self.regularization_c * len(targets))
        for iteration in range(self.max_iter):
            logits = matrix @ self.coef_[0] + self.intercept_[0]
            probabilities = self._sigmoid(logits)
            residuals = sample_weights * (probabilities - targets)
            coefficient_gradient = matrix.T @ residuals / len(targets)
            coefficient_gradient += penalty * self.coef_[0]
            intercept_gradient = residuals.mean()
            self.coef_[0] -= self.learning_rate * coefficient_gradient
            self.intercept_[0] -= self.learning_rate * intercept_gradient
            gradient_norm = max(
                float(np.max(np.abs(coefficient_gradient))),
                abs(float(intercept_gradient)),
            )
            if gradient_norm <= self.tolerance:
                break

        self.n_iter_ = np.asarray([iteration + 1], dtype=np.int32)
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        self._check_fitted()
        matrix = np.asarray(features, dtype=np.float64)
        probabilities = self._sigmoid(matrix @ self.coef_[0] + self.intercept_[0])
        return np.column_stack([1.0 - probabilities, probabilities])

    def predict(self, features: np.ndarray) -> np.ndarray:
        self._check_fitted()
        probabilities = self.predict_proba(features)[:, 1]
        return np.where(probabilities >= 0.5, self.classes_[1], self.classes_[0])

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -35.0, 35.0)))

    def _check_fitted(self) -> None:
        if not hasattr(self, "coef_"):
            raise ValueError("GradientDescentLogisticRegression must be fitted before prediction.")


class EmployeeAttritionModel:
    """Readable encoder/classifier composition with JSON model persistence."""

    def __init__(
        self,
        max_iter: int = 2000,
        learning_rate: float = 0.05,
        regularization_c: float = 1.0,
        class_weight: str | None = "balanced",
        random_state: int = 42,
        estimator_type: str = "gradient_descent",
        tolerance: float = 1e-7,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.regularization_c = regularization_c
        self.class_weight = class_weight
        self.random_state = random_state
        self.estimator_type = estimator_type
        self.tolerance = tolerance
        self.encoder = FeatureEncoder()
        if estimator_type == "gradient_descent":
            self.classifier = GradientDescentLogisticRegression(
                max_iter=max_iter,
                learning_rate=learning_rate,
                regularization_c=regularization_c,
                class_weight=class_weight,
                random_state=random_state,
                tolerance=tolerance,
            )
        elif estimator_type == "sklearn_logistic_regression":
            self.classifier = LogisticRegression(
                C=regularization_c,
                class_weight=class_weight,
                max_iter=max_iter,
                random_state=random_state,
                solver="lbfgs",
            )
        else:
            raise ValueError(f"Unsupported estimator_type: {estimator_type}")

    def fit(self, frame: pd.DataFrame, labels: pd.Series | np.ndarray) -> EmployeeAttritionModel:
        encoded = self.encoder.fit_transform(frame)
        self.classifier.fit(encoded, labels)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict(self.encoder.transform(frame))

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(self.encoder.transform(frame))

    def to_dict(self) -> dict[str, Any]:
        if not hasattr(self.classifier, "coef_"):
            raise ValueError("The classifier must be fitted before saving.")
        return {
            "model_type": "employee_attrition_logistic_regression",
            "hyperparameters": {
                "max_iter": self.max_iter,
                "learning_rate": self.learning_rate,
                "regularization_c": self.regularization_c,
                "class_weight": self.class_weight,
                "random_state": self.random_state,
                "estimator_type": self.estimator_type,
                "tolerance": self.tolerance,
            },
            "encoder": self.encoder.to_dict(),
            "coefficients": self.classifier.coef_.tolist(),
            "intercept": self.classifier.intercept_.tolist(),
            "classes": self.classifier.classes_.tolist(),
            "iterations": int(self.classifier.n_iter_[0]),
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
        model.classifier.coef_ = np.asarray(state["coefficients"], dtype=np.float64)
        model.classifier.intercept_ = np.asarray(state["intercept"], dtype=np.float64)
        model.classifier.classes_ = np.asarray(state["classes"])
        model.classifier.n_features_in_ = len(state["encoder"]["feature_names_out"])
        model.classifier.n_iter_ = np.asarray([state["iterations"]], dtype=np.int32)
        return model