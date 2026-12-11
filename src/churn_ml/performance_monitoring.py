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
    performance_change = compare_first_and_latest_periods(periods)
    return {
        "labeled_rows": int(len(labeled)),
        "unlabeled_rows": int(len(data) - len(labeled)),
        "overall": overall,
        "by_period": periods,
        "performance_change": performance_change,
        "interpretation": (
            "Performance is measured only on predictions with observed outcomes. "
            "Periods are assigned by prediction date; recent cohorts may be incomplete "
            "because churn labels arrive after a maturity window."
        ),
    }


def compare_first_and_latest_periods(
    periods: list[dict[str, Any]],
    *,
    min_rows: int = 30,
    roc_auc_drop_threshold: float = 0.05,
    brier_increase_threshold: float = 0.02,
    f1_drop_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare earliest and latest labeled cohorts as a performance-change signal.

    Thresholds are review heuristics, not statistical significance tests. A
    deterioration signal does not identify concept drift or establish causality.
    """
    if min_rows < 1:
        raise ValueError("min_rows must be positive")
    if not periods:
        return {"status": "insufficient_data", "reason": "no_labeled_periods"}

    reference, current = periods[0], periods[-1]
    result: dict[str, Any] = {
        "reference_period": reference["period"],
        "current_period": current["period"],
        "reference_rows": reference["rows"],
        "current_rows": current["rows"],
        "min_rows_per_period": min_rows,
        "thresholds": {
            "roc_auc_drop": roc_auc_drop_threshold,
            "brier_increase": brier_increase_threshold,
            "f1_drop": f1_drop_threshold,
        },
    }
    if reference["rows"] < min_rows or current["rows"] < min_rows:
        return {
            **result,
            "status": "insufficient_data",
            "reason": "period_below_minimum_sample_size",
            "deltas": {},
            "signals": [],
        }

    deltas = {
        metric: (
            current[metric] - reference[metric]
            if current.get(metric) is not None and reference.get(metric) is not None
            else None
        )
        for metric in ("roc_auc", "brier_score", "f1")
    }
    signals = []
    if deltas["roc_auc"] is not None and deltas["roc_auc"] <= -roc_auc_drop_threshold:
        signals.append("roc_auc_decreased")
    if deltas["brier_score"] is not None and deltas["brier_score"] >= brier_increase_threshold:
        signals.append("brier_score_increased")
    if deltas["f1"] is not None and deltas["f1"] <= -f1_drop_threshold:
        signals.append("f1_decreased")

    return {
        **result,
        "status": "review_required" if signals else "no_threshold_breach",
        "deltas": deltas,
        "signals": signals,
        "interpretation": (
            "Heuristic comparison of the earliest and latest labeled prediction "
            "cohorts. A performance change can be consistent with concept drift, "
            "but does not prove it; investigate data quality, seasonality, label "
            "maturity, population mix, and label-definition changes."
        ),
    }
