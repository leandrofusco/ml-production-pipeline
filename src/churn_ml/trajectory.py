"""Longitudinal customer risk trajectory utilities."""
from __future__ import annotations
import pandas as pd

def summarize_risk_trajectory(
    snapshots: pd.DataFrame,
    customer_id_col: str = "customer_id",
    timestamp_col: str = "snapshot_date",
    probability_col: str = "churn_probability",
    stable_tolerance: float = 0.05,
) -> dict:
    """Summarize a customer's point-in-time risk estimates chronologically."""
    required = {customer_id_col, timestamp_col, probability_col}
    missing = required - set(snapshots.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not 0 <= stable_tolerance < 1:
        raise ValueError("stable_tolerance must be in [0, 1)")
    if snapshots.empty:
        raise ValueError("snapshots must not be empty")
    if snapshots[customer_id_col].nunique(dropna=False) != 1:
        raise ValueError("snapshots must contain exactly one customer")
    probabilities = pd.to_numeric(snapshots[probability_col], errors="coerce")
    if probabilities.isna().any() or not probabilities.between(0, 1).all():
        raise ValueError("churn probabilities must be numeric values between 0 and 1")
    ordered = snapshots.assign(_probability=probabilities).sort_values(timestamp_col)
    values = ordered["_probability"].tolist()
    delta = float(values[-1] - values[0])
    if len(values) < 2:
        trend = "insufficient_history"
    elif delta > stable_tolerance:
        trend = "increasing"
    elif delta < -stable_tolerance:
        trend = "decreasing"
    else:
        trend = "stable"
    return {
        "customer_id": ordered[customer_id_col].iloc[0],
        "snapshots": len(values),
        "first_snapshot": str(ordered[timestamp_col].iloc[0]),
        "latest_snapshot": str(ordered[timestamp_col].iloc[-1]),
        "initial_probability": float(values[0]),
        "latest_probability": float(values[-1]),
        "absolute_change": delta,
        "trend": trend,
        "interpretation": (
            "Trend is based on the first and latest available estimates; "
            "it is descriptive and does not establish customer intent."
        ),
    }
