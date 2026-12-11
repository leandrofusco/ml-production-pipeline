"""Synthetic, privacy-safe customer data for the churn example."""
from __future__ import annotations

import numpy as np
import pandas as pd



def make_synthetic_longitudinal_churn_data(
    n_customers: int = 500,
    n_months: int = 24,
    horizon_days: int = 90,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create stable customer IDs, monthly snapshots, and forward churn labels."""
    if n_customers < 20:
        raise ValueError("n_customers must be at least 20")
    if n_months < 6:
        raise ValueError("n_months must be at least 6")
    if horizon_days < 1 or horizon_days >= 30 * (n_months - 2):
        raise ValueError("horizon_days must be positive and shorter than the observation window")

    rng = np.random.default_rng(random_state)
    start = pd.Timestamp("2023-01-01")
    observation_end = start + pd.Timedelta(days=30 * (n_months - 1))
    rows: list[dict] = []

    for customer_number in range(n_customers):
        customer_id = f"synthetic-{customer_number:05d}"
        contract_type = rng.choice(["monthly", "annual"], p=[0.68, 0.32])
        monthly_fee = float(np.clip(rng.normal(180, 65), 35, 600))
        auto_pay = int(rng.binomial(1, 0.62))
        tenure_start = int(rng.integers(1, 60))
        usage_baseline = float(rng.beta(4, 2))
        event_date = None
        snapshots = []

        for month in range(n_months):
            snapshot_date = start + pd.Timedelta(days=30 * month)
            usage = float(np.clip(
                usage_baseline - month * rng.uniform(0.002, 0.012)
                + rng.normal(0, 0.055), 0.01, 1.0
            ))
            support = int(rng.poisson(1.0 + 2.0 * (1 - usage)))
            late = int(rng.poisson(0.35 + 1.2 * (1 - usage)))
            tenure = tenure_start + month
            logit = (
                -3.0 + 0.45 * (contract_type == "monthly")
                - 0.018 * min(tenure, 48) + 0.32 * support
                + 0.48 * late - 1.7 * usage - 0.45 * auto_pay
            )
            hazard = 1 / (1 + np.exp(-logit))
            if event_date is None and month >= 2 and rng.random() < hazard:
                event_date = snapshot_date + pd.Timedelta(days=int(rng.integers(1, 30)))
            snapshots.append({
                "customer_id": customer_id,
                "snapshot_date": snapshot_date,
                "tenure_months": tenure,
                "monthly_fee": round(monthly_fee, 2),
                "support_tickets_90d": support,
                "late_payments_6m": late,
                "product_usage": round(usage, 4),
                "contract_type": contract_type,
                "auto_pay": auto_pay,
            })

        for snapshot in snapshots:
            date = snapshot["snapshot_date"]
            if date + pd.Timedelta(days=horizon_days) > observation_end:
                continue
            if event_date is not None and date >= event_date:
                continue
            label = int(
                event_date is not None and date < event_date
                and event_date <= date + pd.Timedelta(days=horizon_days)
            )
            rows.append({**snapshot, "churned": label})

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No mature customer snapshots were generated")
    return result.sort_values(["snapshot_date", "customer_id"]).reset_index(drop=True)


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
