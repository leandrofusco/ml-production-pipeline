"""Generate reproducible synthetic monitoring runs from a trained model.

Example:
  PYTHONPATH=src python scripts/run_monitoring_demo.py
  PYTHONPATH=src python scripts/run_monitoring_demo.py --db-path artifacts/monitoring_history.db
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from churn_ml.data import make_synthetic_longitudinal_churn_data
from churn_ml.features import TARGET, prepare_features, temporal_train_validation_test_split
from churn_ml.monitoring_service import (
    run_and_store_delayed_performance,
    run_and_store_feature_drift,
)


def run_demo(
    model_path: Path,
    *,
    db_path: Path,
    n_customers: int = 1000,
    random_state: int = 42,
) -> dict:
    """Create drift and delayed-performance records using synthetic holdout data."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run churn_ml.train first."
        )

    data = make_synthetic_longitudinal_churn_data(
        n_customers=n_customers, n_months=24, horizon_days=90,
        random_state=random_state,
    )
    train_data, _, test_data = temporal_train_validation_test_split(data)
    model = joblib.load(model_path)

    drift = run_and_store_feature_drift(
        prepare_features(train_data).to_dict(orient="records"),
        prepare_features(test_data).to_dict(orient="records"),
        db_path=db_path,
    )

    test_features = prepare_features(test_data)
    probabilities = model.predict_proba(test_features)[:, 1]
    prediction_rows = [
        {
            "prediction_date": row.snapshot_date.date().isoformat(),
            "churn_probability": float(probability),
            "actual_churn": int(actual),
        }
        for row, probability, actual in zip(
            test_data.itertuples(index=False),
            probabilities,
            test_data[TARGET].to_numpy(),
        )
    ]
    performance = run_and_store_delayed_performance(
        prediction_rows,
        db_path=db_path,
    )
    return {
        "database": str(db_path),
        "feature_drift": drift,
        "delayed_performance": performance,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/churn_model.joblib"))
    parser.add_argument("--db-path", type=Path, default=Path("artifacts/monitoring_history.db"))
    parser.add_argument("--customers", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_demo(
        args.model_path,
        db_path=args.db_path,
        n_customers=args.customers,
        random_state=args.seed,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
