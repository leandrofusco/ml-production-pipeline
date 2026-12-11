"""Train a leakage-safe temporal churn baseline and log its artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churn_ml.data import make_synthetic_longitudinal_churn_data
from churn_ml.features import (
    FEATURE_COLUMNS,
    TARGET,
    prepare_features,
    customer_group_train_validation_test_split,
    temporal_train_validation_test_split,
)


def select_f1_threshold(y_true, probabilities: np.ndarray) -> float:
    """Select the highest-F1 threshold on validation data only.

    When multiple thresholds produce the same F1, the higher threshold wins.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    candidates = [step / 100 for step in range(5, 96, 5)]
    scores = [
        (f1_score(y_true, probabilities >= threshold, zero_division=0), threshold)
        for threshold in candidates
    ]
    return float(max(scores, key=lambda item: (item[0], item[1]))[1])



def calibration_summary(y_true, probabilities: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Return equal-width reliability bins and expected calibration error."""
    probabilities = np.asarray(probabilities, dtype=float)
    outcomes = np.asarray(y_true, dtype=int)
    if len(outcomes) != len(probabilities) or len(outcomes) == 0:
        raise ValueError("y_true and probabilities must have equal non-zero length")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("probabilities must be finite values between 0 and 1")

    bin_ids = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    bins = []
    weighted_gap = 0.0
    for bin_index in range(n_bins):
        mask = bin_ids == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        mean_probability = float(probabilities[mask].mean())
        observed_rate = float(outcomes[mask].mean())
        weighted_gap += count / len(outcomes) * abs(mean_probability - observed_rate)
        bins.append({
            "bin_lower": bin_index / n_bins,
            "bin_upper": (bin_index + 1) / n_bins,
            "count": count,
            "mean_predicted_probability": mean_probability,
            "observed_event_rate": observed_rate,
        })
    return {"expected_calibration_error": float(weighted_gap), "bins": bins}


def subgroup_calibration_summary(
    test_data,
    probabilities: np.ndarray,
    min_segment_size: int = 30,
    n_bins: int = 5,
) -> dict[str, Any]:
    """Summarize calibration by contract type and fixed product-usage bands.

    Small segments are omitted to avoid presenting highly unstable estimates.
    Product-usage cutoffs are fixed, interpretable thresholds, not test-derived
    quantiles. These are diagnostic slices, not causal or fairness conclusions.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if len(test_data) != len(probabilities) or len(test_data) == 0:
        raise ValueError("test_data and probabilities must have equal non-zero length")
    if min_segment_size < 1:
        raise ValueError("min_segment_size must be positive")
    if "contract_type" not in test_data or "product_usage" not in test_data:
        raise ValueError("test_data must contain contract_type and product_usage")

    usage = test_data["product_usage"].astype(float)
    segments = {
        "contract_type": test_data["contract_type"].astype(str),
        "product_usage_band": pd.cut(
            usage,
            bins=[-np.inf, 0.33, 0.67, np.inf],
            labels=["low", "medium", "high"],
            right=False,
        ).astype(str),
    }
    outcomes = test_data[TARGET].to_numpy(dtype=int)
    summaries: dict[str, Any] = {}
    for dimension, labels in segments.items():
        rows = []
        for segment in sorted(labels.unique()):
            mask = labels.to_numpy() == segment
            count = int(mask.sum())
            if count < min_segment_size:
                continue
            y_segment = outcomes[mask]
            p_segment = probabilities[mask]
            rows.append({
                "segment": segment,
                "count": count,
                "churn_rate": float(y_segment.mean()),
                "brier_score": float(brier_score_loss(y_segment, p_segment)),
                **calibration_summary(y_segment, p_segment, n_bins=n_bins),
            })
        summaries[dimension] = rows
    return summaries


def _fit_and_evaluate(
    train_data,
    validation_data,
    test_data,
    random_state: int,
) -> tuple[LGBMClassifier, dict[str, float]]:
    """Fit one split strategy and evaluate only on its held-out test set."""
    x_train, x_validation, x_test = map(
        prepare_features,
        (train_data, validation_data, test_data),
    )
    y_train, y_validation, y_test = (
        part[TARGET] for part in (train_data, validation_data, test_data)
    )
    model = LGBMClassifier(
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=24,
        max_depth=-1,
        class_weight="balanced",
        random_state=random_state,
        verbosity=-1,
    )
    model.fit(x_train, y_train, categorical_feature=["contract_type"])
    validation_probabilities = model.predict_proba(x_validation)[:, 1]
    threshold = select_f1_threshold(y_validation, validation_probabilities)
    test_probabilities = model.predict_proba(x_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
        "pr_auc": float(average_precision_score(y_test, test_probabilities)),
        "brier_score": float(brier_score_loss(y_test, test_probabilities)),
        "calibration": calibration_summary(y_test, test_probabilities),
        "subgroup_calibration": subgroup_calibration_summary(
            test_data, test_probabilities
        ),
        "precision": float(
            precision_score(y_test, test_predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
        "f1": float(f1_score(y_test, test_predictions, zero_division=0)),
        "selected_threshold": threshold,
        "train_customers": int(train_data.customer_id.nunique()),
        "validation_customers": int(validation_data.customer_id.nunique()),
        "test_customers": int(test_data.customer_id.nunique()),
        "train_rows": int(len(train_data)),
        "validation_rows": int(len(validation_data)),
        "test_rows": int(len(test_data)),
    }
    return model, metrics


def train(
    output_dir: Path,
    n_customers: int = 1000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare future-period and unseen-customer holdout evaluations."""
    data = make_synthetic_longitudinal_churn_data(
        n_customers=n_customers,
        n_months=24,
        horizon_days=90,
        random_state=random_state,
    )
    temporal_parts = temporal_train_validation_test_split(data)
    temporal_model, temporal_metrics = _fit_and_evaluate(
        *temporal_parts, random_state=random_state
    )
    group_parts = customer_group_train_validation_test_split(
        data, random_state=random_state
    )
    _, unseen_customer_metrics = _fit_and_evaluate(
        *group_parts, random_state=random_state
    )

    train_data, validation_data, test_data = temporal_parts
    metrics: dict[str, Any] = {
        **temporal_metrics,
        "evaluation_strategy": "temporal",
        "unseen_customer_evaluation": unseen_customer_metrics,
        "customers": int(data.customer_id.nunique()),
        "train_end": str(train_data.snapshot_date.max().date()),
        "validation_start": str(validation_data.snapshot_date.min().date()),
        "validation_end": str(validation_data.snapshot_date.max().date()),
        "test_start": str(test_data.snapshot_date.min().date()),
        "test_end": str(test_data.snapshot_date.max().date()),
        "feature_columns": FEATURE_COLUMNS,
        "threshold_selection": (
            "max validation F1 over thresholds 0.05 to 0.95 "
            "in 0.05 increments, independently for each split strategy"
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "churn_model.joblib"
    metrics_path = output_dir / "metrics.json"
    joblib.dump(temporal_model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    mlflow.set_experiment("enterprise-churn-prediction")
    with mlflow.start_run(run_name="lightgbm-dual-evaluation"):
        mlflow.log_params(
            {
                "model": "LightGBM",
                "n_estimators": 350,
                "learning_rate": 0.04,
                "num_leaves": 24,
                "random_state": random_state,
                "n_customers": n_customers,
                "n_months": 24,
                "label_horizon_days": 90,
                "temporal_train_fraction": 0.6,
                "temporal_validation_fraction": 0.2,
                "group_split_random_state": random_state,
            }
        )
        logged_metrics = {
            f"temporal_{key}": value
            for key, value in temporal_metrics.items()
            if isinstance(value, (int, float))
        }
        logged_metrics["temporal_expected_calibration_error"] = (
            temporal_metrics["calibration"]["expected_calibration_error"]
        )
        logged_metrics.update({
            f"unseen_customer_{key}": value
            for key, value in unseen_customer_metrics.items()
            if isinstance(value, (int, float))
        })
        logged_metrics["unseen_customer_expected_calibration_error"] = (
            unseen_customer_metrics["calibration"]["expected_calibration_error"]
        )
        mlflow.log_metrics(logged_metrics)
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metrics_path))

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
    )
    parser.add_argument("--customers", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = train(args.output_dir, args.customers, args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
