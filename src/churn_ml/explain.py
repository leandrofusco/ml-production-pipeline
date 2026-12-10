"""Customer-level model explanations using LightGBM TreeSHAP contributions."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

def explain_customer(model: Any, customer: pd.DataFrame, top_n: int = 5) -> list[dict]:
    """Return signed feature contributions for one customer.

    Positive values increase the raw churn score; negative values reduce it.
    Contributions are predictive associations, not causes.
    """
    if len(customer) != 1:
        raise ValueError("customer must contain exactly one row")
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    contributions = np.asarray(model.booster_.predict(customer, pred_contrib=True), dtype=float)
    if contributions.ndim != 2 or contributions.shape[0] != 1:
        raise ValueError("Unexpected contribution shape returned by LightGBM")
    values = contributions[0, :-1]  # final column is the expected value (bias)
    if len(values) != len(customer.columns):
        raise ValueError("Contribution count does not match customer features")
    rows = []
    for name, value, contribution in zip(customer.columns, customer.iloc[0].tolist(), values):
        score = float(contribution)
        rows.append({
            "feature": name,
            "value": value.item() if isinstance(value, np.generic) else value,
            "contribution": score,
            "direction": "increases" if score > 0 else "reduces" if score < 0 else "neutral",
        })
    return sorted(rows, key=lambda row: abs(row["contribution"]), reverse=True)[:top_n]
