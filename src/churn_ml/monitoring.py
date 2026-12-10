"""Feature-distribution drift checks for reference and current customer batches.

This module monitors input data only. It does not measure model performance drift,
which requires delayed ground-truth outcomes.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from churn_ml.features import CATEGORICAL_COLUMNS, FEATURE_COLUMNS


def _psi(reference: pd.Series, current: pd.Series, categorical: bool) -> float:
    """Calculate population stability index using reference-defined bins."""
    if categorical:
        ref = reference.astype("string").fillna("__MISSING__")
        cur = current.astype("string").fillna("__MISSING__")
        categories = sorted(set(ref.unique()) | set(cur.unique()))
        ref_counts = ref.value_counts(normalize=True).reindex(categories, fill_value=0)
        cur_counts = cur.value_counts(normalize=True).reindex(categories, fill_value=0)
    else:
        ref_numeric = pd.to_numeric(reference, errors="coerce").dropna()
        cur_numeric = pd.to_numeric(current, errors="coerce").dropna()
        if ref_numeric.empty or cur_numeric.empty:
            return float("nan")
        quantiles = np.unique(np.quantile(ref_numeric, np.linspace(0, 1, 11)))
        if len(quantiles) < 2:
            low, high = float(ref_numeric.min()), float(ref_numeric.max())
            quantiles = np.array([low - 0.5, high + 0.5])
        else:
            quantiles[0] = -np.inf
            quantiles[-1] = np.inf
        ref_bins = pd.cut(ref_numeric, bins=quantiles, include_lowest=True)
        cur_bins = pd.cut(cur_numeric, bins=quantiles, include_lowest=True)
        bins = ref_bins.cat.categories
        ref_counts = ref_bins.value_counts(normalize=True).reindex(bins, fill_value=0)
        cur_counts = cur_bins.value_counts(normalize=True).reindex(bins, fill_value=0)

    epsilon = 1e-6
    ref_pct = np.clip(ref_counts.to_numpy(dtype=float), epsilon, None)
    cur_pct = np.clip(cur_counts.to_numpy(dtype=float), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
) -> dict[str, Any]:
    """Compare feature distributions and report per-feature PSI and missingness.

    PSI interpretation is a configurable operational heuristic, not a universal
    statistical test. Reference data should represent a validated baseline window.
    """
    if reference.empty or current.empty:
        raise ValueError("reference and current datasets must not be empty")
    if warning_threshold < 0 or critical_threshold <= warning_threshold:
        raise ValueError("thresholds must satisfy 0 <= warning < critical")
    missing = set(FEATURE_COLUMNS) - set(reference.columns) | (
        set(FEATURE_COLUMNS) - set(current.columns)
    )
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")

    results = {}
    for feature in FEATURE_COLUMNS:
        categorical = feature in CATEGORICAL_COLUMNS
        psi = _psi(reference[feature], current[feature], categorical)
        reference_missing = float(reference[feature].isna().mean())
        current_missing = float(current[feature].isna().mean())
        if np.isnan(psi):
            status = "insufficient_data"
        elif psi >= critical_threshold:
            status = "critical"
        elif psi >= warning_threshold:
            status = "warning"
        else:
            status = "stable"
        results[feature] = {
            "psi": psi,
            "reference_missing_rate": reference_missing,
            "current_missing_rate": current_missing,
            "missing_rate_delta": current_missing - reference_missing,
            "status": status,
        }

    statuses = [item["status"] for item in results.values()]
    overall = (
        "critical" if "critical" in statuses
        else "warning" if "warning" in statuses
        else "insufficient_data" if "insufficient_data" in statuses
        else "stable"
    )
    return {
        "overall_status": overall,
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "thresholds": {
            "warning": warning_threshold,
            "critical": critical_threshold,
        },
        "features": results,
        "interpretation": (
            "Input-distribution monitoring only; this result does not measure "
            "prediction quality or model performance drift."
        ),
    }
