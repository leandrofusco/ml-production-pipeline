import pandas as pd
import pytest

from churn_ml.data import make_synthetic_churn_data
from churn_ml.features import FEATURE_COLUMNS, prepare_features, temporal_split


def test_synthetic_data_is_reproducible():
    pd.testing.assert_frame_equal(make_synthetic_churn_data(200, 7), make_synthetic_churn_data(200, 7))


def test_feature_preparation_excludes_target_and_date():
    data = make_synthetic_churn_data(200)
    features = prepare_features(data)
    assert list(features.columns) == FEATURE_COLUMNS
    assert "churned" not in features.columns
    assert "snapshot_date" not in features.columns


def test_temporal_split_keeps_future_data_out_of_training():
    data = make_synthetic_churn_data(200)
    train, test = temporal_split(data)
    assert train.snapshot_date.max() <= test.snapshot_date.min()
    assert len(train) + len(test) == len(data)


def test_missing_features_raise_error():
    with pytest.raises(ValueError):
        prepare_features(pd.DataFrame({"tenure_months": [1]}))
