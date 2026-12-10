"""Synthetic, privacy-safe customer data for the churn example."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_churn_data(n_rows: int = 6000, random_state: int = 42) -> pd.DataFrame:
    """Create reproducible subscription data with a temporal churn signal.

    The dataset is entirely synthetic and must not be interpreted as company data.
    """
    if n_rows < 100:
        raise ValueError("n_rows must be at least 100")

    rng = np.random.default_rng(random_state)
    start = pd.Timestamp("2023-01-01")
    days = rng.integers(0, 730, size=n_rows)
    snapshot_date = start + pd.to_timedelta(days, unit="D")

    tenure_months = rng.integers(1, 72, size=n_rows)
    monthly_fee = np.clip(rng.normal(180, 65, size=n_rows), 35, 600)
    support_tickets_90d = rng.poisson(1.2, size=n_rows)
    late_payments_6m = rng.poisson(0.7, size=n_rows)
    product_usage = np.clip(rng.beta(4, 2, size=n_rows), 0, 1)
    contract_type = rng.choice(["monthly", "annual"], size=n_rows, p=[0.68, 0.32])
    auto_pay = rng.binomial(1, 0.62, size=n_rows)

    logit = (
        -1.25
        + 0.42 * (contract_type == "monthly")
        - 0.035 * np.minimum(tenure_months, 48)
        + 0.48 * support_tickets_90d
        + 0.62 * late_payments_6m
        - 2.0 * product_usage
        + 0.003 * (monthly_fee - 180)
        - 0.55 * auto_pay
    )
    probability = 1 / (1 + np.exp(-logit))
    churned = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "snapshot_date": snapshot_date,
            "tenure_months": tenure_months,
            "monthly_fee": monthly_fee.round(2),
            "support_tickets_90d": support_tickets_90d,
            "late_payments_6m": late_payments_6m,
            "product_usage": product_usage.round(4),
            "contract_type": contract_type,
            "auto_pay": auto_pay,
            "churned": churned,
        }
    ).sort_values("snapshot_date").reset_index(drop=True)
