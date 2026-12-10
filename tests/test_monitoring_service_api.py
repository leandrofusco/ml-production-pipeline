from fastapi.testclient import TestClient

from churn_ml import api


client = TestClient(api.app)


def test_feature_drift_endpoint_calculates_and_persists(monkeypatch):
    expected = {"run_id": 31, "monitor_type": "feature_drift", "result": {"overall_status": "stable"}}
    monkeypatch.setattr(api, "run_and_store_feature_drift", lambda reference, current: expected)

    response = client.post(
        "/monitoring/feature-drift",
        json={
            "reference_rows": [{"tenure_months": 12}],
            "current_rows": [{"tenure_months": 13}],
        },
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_performance_endpoint_calculates_and_persists(monkeypatch):
    expected = {
        "run_id": 32,
        "monitor_type": "delayed_performance",
        "result": {"labeled_rows": 2, "overall": {"roc_auc": 1.0}},
    }
    monkeypatch.setattr(
        api,
        "run_and_store_delayed_performance",
        lambda rows, threshold, period: expected,
    )

    response = client.post(
        "/monitoring/performance",
        json={
            "prediction_rows": [
                {"prediction_date": "2025-01-01", "churn_probability": 0.1, "actual_churn": 0},
                {"prediction_date": "2025-01-02", "churn_probability": 0.9, "actual_churn": 1},
            ],
            "threshold": 0.6,
            "period": "M",
        },
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_performance_endpoint_rejects_invalid_threshold():
    response = client.post(
        "/monitoring/performance",
        json={"prediction_rows": [{"prediction_date": "2025-01-01"}], "threshold": 1.5},
    )
    assert response.status_code == 422
