"""Feature preparation and leakage-safe temporal splitting."""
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
    """Select only features assumed to be available at prediction time."""
    missing = set(FEATURE_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")
    features = data.loc[:, FEATURE_COLUMNS].copy()
    features["contract_type"] = features["contract_type"].astype("category")
    return features


def temporal_split(data: pd.DataFrame, train_fraction: float = 0.8):
    """Split chronologically; later observations are reserved for evaluation."""
    if DATE_COLUMN not in data or TARGET not in data:
        raise ValueError(f"Input must contain {DATE_COLUMN!r} and {TARGET!r}")
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1.0)")

    ordered = data.sort_values(DATE_COLUMN).reset_index(drop=True)
    split_at = int(len(ordered) * train_fraction)
    if split_at <= 0 or split_at >= len(ordered):
        raise ValueError("Temporal split produced an empty partition")
    train = ordered.iloc[:split_at].copy()
    test = ordered.iloc[split_at:].copy()
    return train, test
