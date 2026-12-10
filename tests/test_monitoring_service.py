import pandas as pd

from churn_ml import monitoring_service


def test_feature_drift_service_calculates_then_persists(monkeypatch):
    expected = {"overall_status": "stable", "features": {}}
    calls = []
    monkeypatch.setattr(
        monitoring_service,
        "detect_feature_drift",
        lambda reference, current: expected,
    )
    monkeypatch.setattr(
        monitoring_service,
        "save_monitoring_run",
        lambda monitor_type, result: calls.append((monitor_type, result)) or 23,
    )

    result = monitoring_service.run_and_store_feature_drift(
        [{"tenure_months": 10}],
        [{"tenure_months": 11}],
    )

    assert result == {
        "run_id": 23,
        "monitor_type": "feature_drift",
        "result": expected,
    }
    assert calls == [("feature_drift", expected)]


def test_performance_service_calculates_then_persists(monkeypatch):
    expected = {"labeled_rows": 10, "overall": {"roc_auc": 0.8}}
    calls = []
    monkeypatch.setattr(
        monitoring_service,
        "evaluate_delayed_performance",
        lambda predictions, threshold, period: expected,
    )
    monkeypatch.setattr(
        monitoring_service,
        "save_monitoring_run",
        lambda monitor_type, result: calls.append((monitor_type, result)) or 24,
    )

    result = monitoring_service.run_and_store_delayed_performance(
        [{"prediction_date": "2025-01-01", "churn_probability": 0.8, "actual_churn": 1}],
        threshold=0.6,
        period="M",
    )

    assert result["run_id"] == 24
    assert result["result"] == expected
    assert calls == [("delayed_performance", expected)]
