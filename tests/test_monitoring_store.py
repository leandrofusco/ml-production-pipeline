import json

import pytest

from churn_ml.monitoring_store import load_monitoring_runs, save_monitoring_run


def test_monitoring_runs_are_persisted_and_loaded_in_reverse_chronological_order(tmp_path):
    db_path = tmp_path / "monitoring.db"
    first_id = save_monitoring_run(
        "feature_drift",
        {"overall_status": "warning", "features": {"usage": {"psi": 0.12}}},
        db_path,
    )
    second_id = save_monitoring_run(
        "delayed_performance",
        {"labeled_rows": 120, "overall": {"roc_auc": 0.81}},
        db_path,
    )

    runs = load_monitoring_runs(db_path)
    assert [run["id"] for run in runs] == [second_id, first_id]
    assert runs[0]["monitor_type"] == "delayed_performance"
    assert runs[1]["result"]["overall_status"] == "warning"


def test_monitoring_store_filters_by_type_and_handles_missing_database(tmp_path):
    db_path = tmp_path / "monitoring.db"
    save_monitoring_run("feature_drift", {"overall_status": "stable"}, db_path)

    assert len(load_monitoring_runs(db_path, monitor_type="feature_drift")) == 1
    assert load_monitoring_runs(db_path, monitor_type="delayed_performance") == []
    assert load_monitoring_runs(tmp_path / "missing.db") == []


def test_monitoring_store_rejects_invalid_type_and_limit(tmp_path):
    with pytest.raises(ValueError, match="monitor_type"):
        save_monitoring_run("unknown", {}, tmp_path / "monitoring.db")
    with pytest.raises(ValueError, match="limit"):
        load_monitoring_runs(tmp_path / "monitoring.db", limit=0)


def test_non_finite_metrics_are_serialized_as_null(tmp_path):
    db_path = tmp_path / "monitoring.db"
    save_monitoring_run(
        "feature_drift",
        {"overall_status": "insufficient_data", "psi": float("nan")},
        db_path,
    )
    run = load_monitoring_runs(db_path)[0]
    assert run["result"]["psi"] is None
    json.dumps(run["result"], allow_nan=False)


def test_repeated_drift_runs_update_one_active_alert_and_stable_run_resolves_it(tmp_path):
    from churn_ml.monitoring_store import load_monitoring_alerts

    db_path = tmp_path / "monitoring.db"
    warning = {
        "overall_status": "warning",
        "features": {"product_usage": {"status": "warning"}},
    }
    save_monitoring_run("feature_drift", warning, db_path)
    save_monitoring_run("feature_drift", warning, db_path)

    active = load_monitoring_alerts(db_path, status="active")
    assert len(active) == 1
    assert active[0]["alert_key"] == "feature_drift:product_usage"
    assert active[0]["occurrences"] == 2
    assert active[0]["severity"] == "warning"

    save_monitoring_run(
        "feature_drift",
        {"overall_status": "stable", "features": {"product_usage": {"status": "stable"}}},
        db_path,
    )
    assert load_monitoring_alerts(db_path, status="active") == []
    resolved = load_monitoring_alerts(db_path, status="resolved")
    assert len(resolved) == 1
    assert resolved[0]["occurrences"] == 2


def test_performance_alert_severity_and_reactivation(tmp_path):
    from churn_ml.monitoring_store import load_monitoring_alerts

    db_path = tmp_path / "monitoring.db"
    result = {
        "performance_change": {
            "status": "review_required",
            "signals": ["roc_auc_decreased", "brier_score_increased"],
        }
    }
    save_monitoring_run("delayed_performance", result, db_path)
    alert = load_monitoring_alerts(db_path, status="active")[0]
    assert alert["severity"] == "critical"

    save_monitoring_run(
        "delayed_performance",
        {"performance_change": {"status": "no_threshold_breach", "signals": []}},
        db_path,
    )
    assert load_monitoring_alerts(db_path, status="active") == []

    save_monitoring_run("delayed_performance", result, db_path)
    alert = load_monitoring_alerts(db_path, status="active")[0]
    assert alert["occurrences"] == 1
    assert alert["status"] == "active"


def test_alert_query_validates_status_and_limit(tmp_path):
    from churn_ml.monitoring_store import load_monitoring_alerts

    with pytest.raises(ValueError, match="status"):
        load_monitoring_alerts(tmp_path / "missing.db", status="unknown")
    with pytest.raises(ValueError, match="limit"):
        load_monitoring_alerts(tmp_path / "missing.db", limit=0)


def test_alert_reader_initializes_alert_table_for_legacy_database(tmp_path):
    import sqlite3
    from churn_ml.monitoring_store import load_monitoring_alerts

    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE monitoring_runs (id INTEGER PRIMARY KEY, created_at TEXT, "
            "monitor_type TEXT, status TEXT, labeled_rows INTEGER, payload_json TEXT)"
        )
    assert load_monitoring_alerts(db_path) == []
