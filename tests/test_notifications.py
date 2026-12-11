import json

from churn_ml import notifications
from churn_ml.monitoring_store import (
    load_pending_notifications,
    save_monitoring_run,
)


def _raise_alert(db_path):
    save_monitoring_run(
        "feature_drift",
        {"features": {"product_usage": {"status": "warning"}}},
        db_path,
    )


def test_outbox_creates_one_event_only_when_alert_is_raised_or_reactivated(tmp_path):
    db = tmp_path / "monitoring.db"
    _raise_alert(db)
    _raise_alert(db)
    events = load_pending_notifications(db)
    assert len(events) == 1
    assert events[0]["payload"]["alert_key"] == "feature_drift:product_usage"

    save_monitoring_run("feature_drift", {"features": {"product_usage": {"status": "stable"}}}, db)
    _raise_alert(db)
    assert len(load_pending_notifications(db)) == 2


def test_dispatch_is_noop_without_slack_configuration(tmp_path):
    db = tmp_path / "monitoring.db"
    _raise_alert(db)
    result = notifications.dispatch_pending_alert_notifications(db, webhook_url="")
    assert result == {"configured": False, "sent": 0, "failed": 0, "pending": 1}


def test_dispatch_marks_success_and_does_not_repeat_sent_alert(tmp_path, monkeypatch):
    db = tmp_path / "monitoring.db"
    _raise_alert(db)
    calls = []

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False

    def fake_urlopen(request, timeout):
        calls.append(json.loads(request.data))
        return Response()

    monkeypatch.setattr(notifications, "urlopen", fake_urlopen)
    result = notifications.dispatch_pending_alert_notifications(
        db, webhook_url="https://hooks.slack.com/services/test", timeout=1
    )
    assert result == {"configured": True, "sent": 1, "failed": 0, "pending": 0}
    assert len(calls) == 1
    assert "WARNING" in calls[0]["text"]
    assert notifications.dispatch_pending_alert_notifications(
        db, webhook_url="https://hooks.slack.com/services/test"
    )["sent"] == 0
    assert len(calls) == 1


def test_failed_delivery_remains_pending_for_retry(tmp_path, monkeypatch):
    db = tmp_path / "monitoring.db"
    _raise_alert(db)
    monkeypatch.setattr(
        notifications, "urlopen",
        lambda request, timeout: (_ for _ in ()).throw(TimeoutError("network timeout")),
    )
    result = notifications.dispatch_pending_alert_notifications(
        db, webhook_url="https://hooks.slack.com/services/test"
    )
    assert result == {"configured": True, "sent": 0, "failed": 1, "pending": 1}
    event = load_pending_notifications(db)[0]
    assert event["attempts"] == 1
