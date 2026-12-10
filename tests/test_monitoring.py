import pandas as pd
import pytest

from churn_ml.data import make_synthetic_churn_data
from churn_ml.monitoring import detect_feature_drift


def test_identical_reference_and_current_batches_are_stable():
    data = make_synthetic_churn_data(500, random_state=11)
    result = detect_feature_drift(data, data.copy())

    assert result["overall_status"] == "stable"
    assert result["reference_rows"] == 500
    assert all(item["status"] == "stable" for item in result["features"].values())


def test_shifted_numeric_feature_is_flagged_as_drift():
    reference = make_synthetic_churn_data(800, random_state=4)
    current = make_synthetic_churn_data(800, random_state=5)
    current["product_usage"] = 0.02

    result = detect_feature_drift(reference, current)

    assert result["features"]["product_usage"]["status"] in {"warning", "critical"}
    assert result["overall_status"] in {"warning", "critical"}


def test_shifted_categorical_feature_is_flagged():
    reference = make_synthetic_churn_data(600, random_state=3)
    current = make_synthetic_churn_data(600, random_state=8)
    current["contract_type"] = "annual"

    result = detect_feature_drift(reference, current)

    assert result["features"]["contract_type"]["status"] == "critical"


def test_monitoring_rejects_empty_or_incomplete_batches():
    data = make_synthetic_churn_data(200)
    with pytest.raises(ValueError, match="must not be empty"):
        detect_feature_drift(data, pd.DataFrame())
    with pytest.raises(ValueError, match="Missing required"):
        detect_feature_drift(data.drop(columns=["auto_pay"]), data)
