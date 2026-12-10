"""Feature preparation and leakage-safe temporal splitting."""
from __future__ import annotations
import pandas as pd
TARGET="churned"
DATE_COLUMN="snapshot_date"
CATEGORICAL_COLUMNS=["contract_type"]
FEATURE_COLUMNS=["tenure_months","monthly_fee","support_tickets_90d","late_payments_6m","product_usage","contract_type","auto_pay"]

def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    missing=set(FEATURE_COLUMNS)-set(data.columns)
    if missing: raise ValueError(f"Missing required feature columns: {sorted(missing)}")
    features=data.loc[:,FEATURE_COLUMNS].copy()
    features["contract_type"]=features["contract_type"].astype("category")
    return features

def temporal_split(data: pd.DataFrame, train_fraction: float=0.8):
    if DATE_COLUMN not in data or TARGET not in data: raise ValueError(f"Input must contain {DATE_COLUMN!r} and {TARGET!r}")
    if not 0.5 <= train_fraction < 1.0: raise ValueError("train_fraction must be in [0.5, 1.0)")
    ordered=data.sort_values(DATE_COLUMN).reset_index(drop=True)
    split_at=int(len(ordered)*train_fraction)
    if split_at<=0 or split_at>=len(ordered): raise ValueError("Temporal split produced an empty partition")
    return ordered.iloc[:split_at].copy(),ordered.iloc[split_at:].copy()

def temporal_train_validation_test_split(data: pd.DataFrame, train_fraction: float=0.6, validation_fraction: float=0.2):
    """Create chronological train, validation and test windows (60/20/20 by default)."""
    if DATE_COLUMN not in data or TARGET not in data: raise ValueError(f"Input must contain {DATE_COLUMN!r} and {TARGET!r}")
    if train_fraction<=0 or validation_fraction<=0 or train_fraction+validation_fraction>=1: raise ValueError("Fractions must be positive and leave a non-empty test window")
    ordered=data.sort_values(DATE_COLUMN).reset_index(drop=True)
    train_end=int(len(ordered)*train_fraction)
    validation_end=int(len(ordered)*(train_fraction+validation_fraction))
    if train_end==0 or validation_end<=train_end or validation_end>=len(ordered): raise ValueError("Temporal split produced an empty partition")
    return ordered.iloc[:train_end].copy(),ordered.iloc[train_end:validation_end].copy(),ordered.iloc[validation_end:].copy()
