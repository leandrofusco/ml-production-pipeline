import numpy as np
import pandas as pd
import pytest

from churn_ml.train import subgroup_calibration_summary


def _segment_data():
    return pd.DataFrame(
        {
            "churned": [0, 1, 0, 1, 0, 1],
            "contract_type": ["annual", "annual", "monthly", "monthly", "annual", "monthly"],
            "product_usage": [0.1, 0.2, 0.4, 0.5, 0.8, 0.9],
        }
    )


def test_subgroup_calibration_reports_contract_and_usage_segments():
    result = subgroup_calibration_summary(
        _segment_data(),
        np.array([0.1, 0.8, 0.2, 0.7, 0.3, 0.9]),
        min_segment_size=2,
        n_bins=2,
    )

    assert set(result) == {"contract_type", "product_usage_band"}
    assert {row["segment"] for row in result["contract_type"]} == {
        "annual",
        "monthly",
    }
    assert {row["segment"] for row in result["product_usage_band"]} == {
        "low",
        "medium",
        "high",
    }
    assert {row["count"] for row in result["contract_type"]} == {3}
    assert {row["count"] for row in result["product_usage_band"]} == {2}
    assert all("expected_calibration_error" in row for rows in result.values() for row in rows)


def test_subgroup_calibration_omits_small_segments():
    result = subgroup_calibration_summary(
        _segment_data(),
        np.array([0.1, 0.8, 0.2, 0.7, 0.3, 0.9]),
        min_segment_size=4,
    )

    assert result == {"contract_type": [], "product_usage_band": []}


def test_subgroup_calibration_validates_input_lengths_and_minimum():
    with pytest.raises(ValueError, match="equal non-zero length"):
        subgroup_calibration_summary(_segment_data(), np.array([0.1]))

    with pytest.raises(ValueError, match="min_segment_size"):
        subgroup_calibration_summary(
            _segment_data(), np.full(6, 0.5), min_segment_size=0
        )
