from fastapi.testclient import TestClient

from churn_ml import api


client = TestClient(api.app)


def test_monitoring_run_endpoints_persist_and_filter_history(monkeypatch):
    saved = []

    def fake_save(monitor_type, result):
        saved.append({"monitor_type": monitor_type, "result": result})
        return 17

    def fake_load(monitor_type=None, limit=100):
        runs = [{"id": 17, **saved[0]}] if saved else []
        if monitor_type:
            runs = [run for run in runs if run["monitor_type"] == monitor_type]
        return runs[:limit]

    monkeypatch.setattr(api, "save_monitoring_run", fake_save)
    monkeypatch.setattr(api, "load_monitoring_runs", fake_load)

    response = client.post(
        "/monitoring/runs",
        json={
            "monitor_type": "delayed_performance",
            "result": {"labeled_rows": 80, "overall": {"roc_auc": 0.84}},
        },
    )
    assert response.status_code == 200
    assert response.json() == {"id": 17, "status": "recorded"}

    history = client.get("/monitoring/runs?monitor_type=delayed_performance")
    assert history.status_code == 200
    assert history.json()["runs"][0]["result"]["labeled_rows"] == 80


def test_monitoring_run_endpoint_rejects_unknown_type():
    response = client.post(
        "/monitoring/runs",
        json={"monitor_type": "unknown", "result": {}},
    )
    assert response.status_code == 422


def test_monitoring_alert_endpoint_filters_active_alerts(monkeypatch):
    expected = [{"alert_key": "feature_drift:usage", "status": "active"}]
    monkeypatch.setattr(api, "load_monitoring_alerts", lambda status=None, limit=100: expected)
    response = client.get("/monitoring/alerts?status=active")
    assert response.status_code == 200
    assert response.json() == {"alerts": expected}
