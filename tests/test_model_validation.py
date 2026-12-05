from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.evaluate import evaluate_predictions
from src.model import EmployeeAttritionModel
from src.train import build_model


SAMPLE_PATH = Path(__file__).parent / "fixtures" / "sample_hr_attrition.csv"


@pytest.fixture(scope="module")
def fitted_sample_model():
    frame = pd.read_csv(SAMPLE_PATH)
    train, test = train_test_split(
        frame,
        test_size=0.25,
        random_state=42,
        stratify=frame["Attrition"],
    )
    model = build_model(train, "Attrition")
    model.fit(train.drop(columns="Attrition"), train["Attrition"])
    predictions = model.predict(test.drop(columns="Attrition"))
    return model, test, predictions


def test_model_predictions_have_expected_shape_and_type(fitted_sample_model):
    _, test, predictions = fitted_sample_model
    assert predictions.shape == (len(test),)
    assert all(isinstance(prediction, str) for prediction in predictions)
    assert set(predictions) <= {"Yes", "No"}


def test_model_meets_minimum_f1_on_known_holdout(fitted_sample_model):
    _, test, predictions = fitted_sample_model
    metrics = evaluate_predictions(test["Attrition"], predictions)
    assert metrics["f1"] >= 0.60


def test_model_json_round_trip_preserves_predictions(fitted_sample_model, tmp_path):
    model, test, predictions = fitted_sample_model
    model_path = tmp_path / "attrition_model.json"
    model.save(model_path)
    serialized = model_path.read_text(encoding="utf-8")
    restored = EmployeeAttritionModel.load(model_path)
    assert serialized.lstrip().startswith("{")
    assert (restored.predict(test.drop(columns="Attrition")) == predictions).all()