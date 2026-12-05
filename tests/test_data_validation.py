from pathlib import Path

import pandas as pd
import pytest

from src.preprocess import validate_input_frame

SAMPLE_PATH = Path(__file__).parent / "fixtures" / "sample_hr_attrition.csv"


@pytest.fixture
def sample_data() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def test_all_empty_feature_column_is_removed():
    data = pd.DataFrame({"Attrition": ["Yes", "No"], "empty": [None, None]})
    assert "empty" not in validate_input_frame(data, "Attrition").columns


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        validate_input_frame(pd.DataFrame(columns=["Attrition"]), "Attrition")


def test_binary_numeric_labels_are_normalized():
    data = pd.DataFrame({"Attrition": [1, 0]})
    assert validate_input_frame(data, "Attrition")["Attrition"].tolist() == ["Yes", "No"]


def test_sample_contains_expected_columns(sample_data):
    expected = {"Age", "Attrition", "Department", "MonthlyIncome", "OverTime", "YearsAtCompany"}
    assert expected <= set(sample_data.columns)


def test_sample_target_contains_only_expected_labels(sample_data):
    assert set(sample_data["Attrition"].unique()) == {"Yes", "No"}


def test_sample_numeric_features_are_in_expected_ranges(sample_data):
    assert sample_data["Age"].between(18, 100).all()
    assert (sample_data["MonthlyIncome"] > 0).all()
    assert (sample_data["YearsAtCompany"] >= 0).all()