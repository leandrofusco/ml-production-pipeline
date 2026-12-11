"""Orchestration helpers that calculate and persist monitoring results."""
from __future__ import annotations

from typing import Any
from pathlib import Path

import pandas as pd

from churn_ml.monitoring import detect_feature_drift
from churn_ml.monitoring_store import save_monitoring_run
from churn_ml.notifications import dispatch_pending_alert_notifications
from churn_ml.performance_monitoring import evaluate_delayed_performance


def run_and_store_feature_drift(
    reference_rows: list[dict[str, Any]],
    current_rows: list[dict[str, Any]],
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    result = detect_feature_drift(
        pd.DataFrame(reference_rows),
        pd.DataFrame(current_rows),
    )
    run_id = (
        save_monitoring_run("feature_drift", result)
        if db_path is None
        else save_monitoring_run("feature_drift", result, db_path)
    )
    dispatch_pending_alert_notifications(Path("artifacts/monitoring_history.db") if db_path is None else db_path)
    return {"run_id": run_id, "monitor_type": "feature_drift", "result": result}


def run_and_store_delayed_performance(
    prediction_rows: list[dict[str, Any]],
    *,
    threshold: float = 0.5,
    period: str = "M",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    result = evaluate_delayed_performance(
        pd.DataFrame(prediction_rows),
        threshold=threshold,
        period=period,
    )
    run_id = (
        save_monitoring_run("delayed_performance", result)
        if db_path is None
        else save_monitoring_run("delayed_performance", result, db_path)
    )
    dispatch_pending_alert_notifications(Path("artifacts/monitoring_history.db") if db_path is None else db_path)
    return {
        "run_id": run_id,
        "monitor_type": "delayed_performance",
        "result": result,
    }
