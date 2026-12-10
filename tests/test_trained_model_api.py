import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn_ml import api


MODEL_PATH = Path(os.getenv("CHURN_MODEL_PATH", "artifacts/churn_model.joblib"))
pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="A trained model artifact is required for this integration test.",
)


def test_trained_model_serves_prediction_and_customer_report(monkeypatch):
    monkeypatch.setattr(api, "MODEL_PATH", MODEL_PATH)
    client = TestClient(api.app)
    features = {
        "tenure_months": 8,
        "monthly_fee": 220.0,
        "support_tickets_90d": 3,
        "late_payments_6m": 2,
        "product_usage": 0.28,
        "contract_type": "monthly",
        "auto_pay": 0,
    }

    prediction = client.post("/predict", json=features)
    assert prediction.status_code == 200
    prediction_body = prediction.json()
    assert 0.0 <= prediction_body["churn_probability"] <= 1.0
    assert prediction_body["risk_band"] in {"low", "medium", "high"}

    report = client.post(
        "/report",
        json={
            **features,
            "customer_id": "synthetic-integration-001",
            "context_events": [
                {
                    "event_date": "2025-02-10",
                    "source": "customer_meeting",
                    "product_area": "ERP",
                    "topic": "workflow",
                    "summary": "A synthetic unresolved workflow issue.",
                    "resolution_status": "unresolved",
                }
            ],
        },
    )
    assert report.status_code == 200
    report_body = report.json()
    assert report_body["customer_id"] == "synthetic-integration-001"
    assert report_body["churn_probability"] == pytest.approx(
        prediction_body["churn_probability"]
    )
    assert report_body["feature_contributions"]
    assert "Model evidence" in report_body["report_markdown"]
    assert "Relationship context" in report_body["report_markdown"]
