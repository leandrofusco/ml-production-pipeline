"""Delayed-label model performance monitoring.

Metrics are computed only for predictions whose ground-truth outcome has matured.
This is intentionally separate from input feature-drift monitoring.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


REQUIRED_COLUMNS = {"prediction_date", "churn_probability", "actual_churn"}


def _binary_metrics(
    y_true: pd.Series, probabilities: pd.Series, threshold: float
) -> dict[str, Any]:
    y = y_true.astype(int).to_numpy()
    scores = probabilities.astype(float).to_numpy()
    predictions = (scores >= threshold).astype(int)
    has_both_classes = len(np.unique(y)) == 2

    return {
        "rows": int(len(y)),
        "churn_prevalence": float(np.mean(y)),
        "predicted_positive_rate": float(np.mean(predictions)),
        "roc_auc": float(roc_auc_score(y, scores)) if has_both_classes else None,
        "pr_auc": float(average_precision_score(y, scores)) if has_both_classes else None,
        "brier_score": float(brier_score_loss(y, scores)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "threshold": float(threshold),
        "roc_auc_status": "available" if has_both_classes else "requires_both_classes",
    }


def evaluate_delayed_performance(
    predictions: pd.DataFrame,
    *,
    threshold: float = 0.5,
    period: str = "M",
) -> dict[str, Any]:
    """Evaluate model performance by prediction period after labels are available.

    Expected columns: prediction_date, churn_probability, actual_churn.
    Rows without an observed label are excluded and counted. The prediction date,
    rather than label-arrival date, determines the reporting cohort.
    """
    if predictions.empty:
        raise ValueError("predictions must not be empty")
    missing = REQUIRED_COLUMNS - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    data = predictions.copy()
    data["prediction_date"] = pd.to_datetime(data["prediction_date"], errors="coerce")
    if data["prediction_date"].isna().any():
        raise ValueError("prediction_date must contain valid dates")

    labeled = data.dropna(subset=["actual_churn", "churn_probability"]).copy()
    if not labeled.empty:
        if not labeled["actual_churn"].isin([0, 1, False, True]).all():
            raise ValueError("actual_churn must contain only binary values 0 or 1")
        probabilities = pd.to_numeric(labeled["churn_probability"], errors="coerce")
        if probabilities.isna().any() or not probabilities.between(0, 1).all():
            raise ValueError("churn_probability must contain values between 0 and 1")
        labeled["churn_probability"] = probabilities
        labeled["actual_churn"] = labeled["actual_churn"].astype(int)

    periods = []
    if not labeled.empty:
        labeled["period"] = labeled["prediction_date"].dt.to_period(period).astype(str)
        for period_name, group in labeled.groupby("period", sort=True):
            periods.append(
                {"period": period_name, **_binary_metrics(
                    group["actual_churn"], group["churn_probability"], threshold
                )}
            )

    overall = (
        _binary_metrics(
            labeled["actual_churn"], labeled["churn_probability"], threshold
        )
        if not labeled.empty
        else None
    )
    return {
        "labeled_rows": int(len(labeled)),
        "unlabeled_rows": int(len(data) - len(labeled)),
        "overall": overall,
        "by_period": periods,
        "interpretation": (
            "Performance is measured only on predictions with observed outcomes. "
            "Periods are assigned by prediction date; recent cohorts may be incomplete "
            "because churn labels arrive after a maturity window."
        ),
    }
