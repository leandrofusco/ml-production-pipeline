import pandas as pd
import pytest

from churn_ml.data import make_synthetic_churn_data, make_synthetic_longitudinal_churn_data
from churn_ml.features import (
    FEATURE_COLUMNS,
    customer_group_train_validation_test_split,
    prepare_features,
    temporal_split,
    temporal_train_validation_test_split,
)
from churn_ml.train import calibration_summary, select_f1_threshold


def test_synthetic_data_is_reproducible():
    pd.testing.assert_frame_equal(
        make_synthetic_churn_data(200, 7),
        make_synthetic_churn_data(200, 7),
    )


def test_feature_preparation_excludes_target_and_date():
    features = prepare_features(make_synthetic_churn_data(200))
    assert list(features.columns) == FEATURE_COLUMNS
    assert "churned" not in features.columns
    assert "snapshot_date" not in features.columns


def test_temporal_split_keeps_future_data_out_of_training():
    train, test = temporal_split(make_synthetic_churn_data(200))
    assert train.snapshot_date.max() < test.snapshot_date.min()
    assert len(train) + len(test) == 200


def test_three_way_split_is_chronological_and_complete():
    train, validation, test = temporal_train_validation_test_split(
        make_synthetic_churn_data(500)
    )
    assert train.snapshot_date.max() < validation.snapshot_date.min()
    assert validation.snapshot_date.max() < test.snapshot_date.min()
    assert len(train) + len(validation) + len(test) == 500


def test_threshold_selector_returns_candidate_threshold():
    threshold = select_f1_threshold([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert 0.05 <= threshold <= 0.95
    assert round(threshold * 100) % 5 == 0


def test_threshold_selector_prefers_higher_threshold_on_f1_tie():
    threshold = select_f1_threshold([0, 0], [0.1, 0.2])
    assert threshold == 0.95


def test_temporal_split_rejects_empty_dataset():
    empty = pd.DataFrame(columns=["snapshot_date", "churned"])
    with pytest.raises(ValueError, match="empty dataset"):
        temporal_split(empty)


def test_missing_features_raise_error():
    with pytest.raises(ValueError):
        prepare_features(pd.DataFrame({"tenure_months": [1]}))


def test_temporal_split_keeps_identical_dates_in_one_partition():
    data = pd.DataFrame(
        {
            "snapshot_date": pd.to_datetime(
                ["2025-01-01"] * 4 + ["2025-01-02"] * 4
                + ["2025-01-03"] * 4 + ["2025-01-04"] * 4
            ),
            "churned": [0, 1] * 8,
        }
    )

    train, validation, test = temporal_train_validation_test_split(
        data,
        train_fraction=0.5,
        validation_fraction=0.25,
    )

    assert train.snapshot_date.max() < validation.snapshot_date.min()
    assert validation.snapshot_date.max() < test.snapshot_date.min()
    assert train.snapshot_date.nunique() == 2
    assert validation.snapshot_date.nunique() == 1
    assert test.snapshot_date.nunique() == 1



def test_longitudinal_data_has_repeated_stable_customer_ids_and_mature_labels():
    data = make_synthetic_longitudinal_churn_data(
        n_customers=100, n_months=18, random_state=11
    )
    counts = data.groupby("customer_id").size()
    assert counts.max() > 1
    assert data.customer_id.nunique() <= 100
    assert set(data.churned.unique()).issubset({0, 1})
    assert data.groupby("customer_id").snapshot_date.apply(
        lambda dates: dates.is_monotonic_increasing
    ).all()


def test_longitudinal_generator_is_reproducible():
    pd.testing.assert_frame_equal(
        make_synthetic_longitudinal_churn_data(50, 12, 60, 5),
        make_synthetic_longitudinal_churn_data(50, 12, 60, 5),
    )


def test_longitudinal_generator_rejects_invalid_customer_count():
    with pytest.raises(ValueError, match="n_customers"):
        make_synthetic_longitudinal_churn_data(n_customers=10)


def test_customer_group_split_has_no_customer_overlap():
    data = make_synthetic_longitudinal_churn_data(
        n_customers=120, n_months=12, random_state=19
    )
    train, validation, test = customer_group_train_validation_test_split(
        data, random_state=13
    )
    train_ids = set(train.customer_id)
    validation_ids = set(validation.customer_id)
    test_ids = set(test.customer_id)
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert len(train) + len(validation) + len(test) == len(data)


def test_customer_group_split_is_reproducible():
    data = make_synthetic_longitudinal_churn_data(
        n_customers=80, n_months=12, random_state=23
    )
    first = customer_group_train_validation_test_split(data, random_state=5)
    second = customer_group_train_validation_test_split(data, random_state=5)
    for left, right in zip(first, second):
        pd.testing.assert_frame_equal(left, right)


def test_customer_group_split_requires_customer_id():
    data = make_synthetic_churn_data(100).drop(columns=["customer_id"], errors="ignore")
    with pytest.raises(ValueError, match="customer grouping column"):
        customer_group_train_validation_test_split(data)



def test_calibration_summary_reports_bins_and_expected_calibration_error():
    result = calibration_summary(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        n_bins=5,
    )
    assert result["expected_calibration_error"] == pytest.approx(0.15)
    assert sum(item["count"] for item in result["bins"]) == 4
    assert result["bins"][0]["observed_event_rate"] == 0
    assert result["bins"][-1]["observed_event_rate"] == 1


def test_calibration_summary_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="between 0 and 1"):
        calibration_summary([0, 1], [0.2, 1.2])


def test_calibration_summary_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal non-zero length"):
        calibration_summary([0, 1], [0.2])
