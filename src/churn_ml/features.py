"""Feature preparation and leakage-safe chronological data splitting."""
from __future__ import annotations

import pandas as pd

TARGET = "churned"
DATE_COLUMN = "snapshot_date"
CATEGORICAL_COLUMNS = ["contract_type"]
FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_fee",
    "support_tickets_90d",
    "late_payments_6m",
    "product_usage",
    "contract_type",
    "auto_pay",
]


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return only model inputs, excluding target and timestamp columns."""
    missing = set(FEATURE_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")

    features = data.loc[:, FEATURE_COLUMNS].copy()
    features["contract_type"] = features["contract_type"].astype("category")
    return features


def _validate_temporal_input(data: pd.DataFrame) -> None:
    required = {DATE_COLUMN, TARGET}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            f"Input must contain required columns: {sorted(missing)}"
        )
    if data.empty:
        raise ValueError("Cannot split an empty dataset")
    if data[DATE_COLUMN].isna().any():
        raise ValueError(f"{DATE_COLUMN!r} cannot contain missing values")


def _ordered_unique_dates(data: pd.DataFrame) -> pd.Series:
    """Return sorted distinct dates so one timestamp cannot cross partitions."""
    return data[DATE_COLUMN].drop_duplicates().sort_values().reset_index(drop=True)


def temporal_split(
    data: pd.DataFrame,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by distinct dates into earlier training and future test windows."""
    _validate_temporal_input(data)
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1.0)")

    ordered = data.sort_values(DATE_COLUMN).reset_index(drop=True)
    dates = _ordered_unique_dates(ordered)
    split_at = int(len(dates) * train_fraction)
    if split_at <= 0 or split_at >= len(dates):
        raise ValueError("Temporal split produced an empty partition")

    test_start = dates.iloc[split_at]
    train = ordered.loc[ordered[DATE_COLUMN] < test_start].copy()
    test = ordered.loc[ordered[DATE_COLUMN] >= test_start].copy()
    return train, test


def temporal_train_validation_test_split(
    data: pd.DataFrame,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create chronological train, validation, and test windows by date."""
    _validate_temporal_input(data)
    if (
        train_fraction <= 0
        or validation_fraction <= 0
        or train_fraction + validation_fraction >= 1
    ):
        raise ValueError(
            "Fractions must be positive and leave a non-empty test window"
        )

    ordered = data.sort_values(DATE_COLUMN).reset_index(drop=True)
    dates = _ordered_unique_dates(ordered)
    train_end = int(len(dates) * train_fraction)
    validation_end = int(
        len(dates) * (train_fraction + validation_fraction)
    )
    if (
        train_end == 0
        or validation_end <= train_end
        or validation_end >= len(dates)
    ):
        raise ValueError("Temporal split produced an empty partition")

    validation_start_date = dates.iloc[train_end]
    test_start_date = dates.iloc[validation_end]

    train = ordered.loc[
        ordered[DATE_COLUMN] < validation_start_date
    ].copy()
    validation = ordered.loc[
        (ordered[DATE_COLUMN] >= validation_start_date)
        & (ordered[DATE_COLUMN] < test_start_date)
    ].copy()
    test = ordered.loc[ordered[DATE_COLUMN] >= test_start_date].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Temporal split produced an empty partition")
    return train, validation, test
