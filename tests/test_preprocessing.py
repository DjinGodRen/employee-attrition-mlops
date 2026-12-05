import pandas as pd
import pytest

from src.preprocess import inject_missing_values, preprocess_data, validate_input_frame
from src.model import FeatureEncoder
from src.train import build_model


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": list(range(20, 32)),
            "Attrition": ["No", "Yes"] * 6,
            "Department": ["Sales", "R&D"] * 6,
        }
    )


def test_validation_removes_duplicates_and_normalizes_target(frame):
    frame.loc[0, "Attrition"] = " no "
    cleaned = validate_input_frame(pd.concat([frame, frame.iloc[[0]]]), "Attrition")
    assert len(cleaned) == len(frame)
    assert cleaned.loc[0, "Attrition"] == "No"


def test_validation_drops_rows_without_target(frame):
    frame.loc[0, "Attrition"] = None
    assert len(validate_input_frame(frame, "Attrition")) == len(frame) - 1


def test_validation_rejects_missing_target_column(frame):
    with pytest.raises(ValueError, match="Target column"):
        validate_input_frame(frame.drop(columns="Attrition"), "Attrition")


def test_validation_rejects_unknown_target_label(frame):
    frame.loc[0, "Attrition"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported target labels"):
        validate_input_frame(frame, "Attrition")


def test_missing_value_injection_is_deterministic_and_preserves_input(frame):
    injected = inject_missing_values(frame, "Attrition", fraction=0.25, random_state=7)
    repeated = inject_missing_values(frame, "Attrition", fraction=0.25, random_state=7)
    pd.testing.assert_frame_equal(injected, repeated)
    assert injected.drop(columns="Attrition").isna().any().any()
    assert not frame.isna().any().any()


def test_split_has_expected_sizes_and_keeps_target(frame):
    train, validation, test = preprocess_data(
        frame,
        "Attrition",
        test_size=0.25,
        validation_size=0.25,
        missing_fraction=0,
    )
    assert len(train) + len(validation) + len(test) == len(frame)
    assert len(validation) == 3
    assert len(test) == 3
    assert all("Attrition" in split for split in (train, validation, test))


def test_model_pipeline_one_hot_encodes_categorical_features(frame):
    encoder = FeatureEncoder()
    encoded = encoder.fit_transform(frame.drop(columns="Attrition"))
    assert "Department==R&D" in encoder.feature_names_out_
    assert "Department==Sales" in encoder.feature_names_out_
    assert encoded.shape[1] == len(encoder.feature_names_out_)