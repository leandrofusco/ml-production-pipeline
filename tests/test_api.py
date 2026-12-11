from fastapi.testclient import TestClient
import pandas as pd

from churn_ml import api


client = TestClient(api.app)


def feature_payload():
    return {
        "tenure_months": 8,
        "monthly_fee": 220.0,
        "support_tickets_90d": 3,
        "late_payments_6m": 2,
        "product_usage": 0.28,
        "contract_type": "monthly",
        "auto_pay": 0,
    }


def test_health_endpoint_reports_artifact_availability(monkeypatch, tmp_path):
    model_path = tmp_path / "missing-model.joblib"
    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_available": False}


def test_predict_endpoint_returns_probability_and_risk_band(monkeypatch):
    monkeypatch.setattr(
        api,
        "_predict_features",
        lambda request: (object(), pd.DataFrame([feature_payload()]), 0.72),
    )

    response = client.post("/predict", json=feature_payload())

    assert response.status_code == 200
    assert response.json() == {"churn_probability": 0.72, "risk_band": "high"}


def test_predict_rejects_invalid_customer_features():
    payload = feature_payload()
    payload["product_usage"] = 1.5

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_report_keeps_qualitative_context_separate_from_prediction(monkeypatch):
    model = object()
    features = pd.DataFrame([feature_payload()])
    monkeypatch.setattr(api, "_predict_features", lambda request: (model, features, 0.62))
    monkeypatch.setattr(
        api,
        "explain_customer",
        lambda model, features, top_n: [
            {
                "feature": "product_usage",
                "contribution": 0.2,
                "value": 0.28,
                "direction": "increased",
            }
        ],
    )

    payload = {
        **feature_payload(),
        "customer_id": "synthetic-123",
        "context_events": [
            {
                "event_date": "2025-02-10",
                "source": "customer_meeting",
                "product_area": "ERP",
                "topic": "assembly_management",
                "summary": "Customer reported an unresolved workflow issue.",
                "resolution_status": "unresolved",
            }
        ],
    }
    response = client.post("/report", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["customer_id"] == "synthetic-123"
    assert body["churn_probability"] == 0.62
    assert body["qualitative_context"]["open_or_new_items"] == 1
    assert "Relationship context" in body["report_markdown"]
    assert "Model evidence" in body["report_markdown"]


def test_trajectory_endpoint_summarizes_customer_history():
    response = client.post(
        "/trajectory",
        json={
            "customer_id": "synthetic-123",
            "snapshots": [
                {"snapshot_date": "2025-01-01", "churn_probability": 0.2},
                {"snapshot_date": "2025-02-01", "churn_probability": 0.5},
                {"snapshot_date": "2025-03-01", "churn_probability": 0.8},
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["trend"] == "increasing"


def test_trajectory_rejects_probability_outside_valid_range():
    response = client.post(
        "/trajectory",
        json={
            "customer_id": "synthetic-123",
            "snapshots": [
                {"snapshot_date": "2025-01-01", "churn_probability": 1.2}
            ],
        },
    )

    assert response.status_code == 422


def test_predict_returns_service_unavailable_when_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing-model.joblib")

    response = client.post("/predict", json=feature_payload())

    assert response.status_code == 503
    assert "Train the model first" in response.json()["detail"]
