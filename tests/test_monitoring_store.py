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
