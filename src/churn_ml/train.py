"""Train and evaluate a reproducible churn baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from churn_ml.data import make_synthetic_churn_data
from churn_ml.features import FEATURE_COLUMNS, TARGET, prepare_features, temporal_split


def train(output_dir: Path, n_rows: int = 6000, random_state: int = 42) -> dict:
    data = make_synthetic_churn_data(n_rows=n_rows, random_state=random_state)
    train_data, test_data = temporal_split(data)
    x_train = prepare_features(train_data)
    x_test = prepare_features(test_data)
    y_train = train_data[TARGET]
    y_test = test_data[TARGET]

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
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "precision_at_0_5": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_test, predictions, zero_division=0)),
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "test_start": str(test_data["snapshot_date"].min().date()),
        "test_end": str(test_data["snapshot_date"].max().date()),
        "threshold": 0.5,
        "feature_columns": FEATURE_COLUMNS,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "churn_model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--rows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(train(args.output_dir, args.rows, args.seed), indent=2))


if __name__ == "__main__":
    main()
