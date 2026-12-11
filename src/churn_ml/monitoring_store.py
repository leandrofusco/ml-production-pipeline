"""SQLite persistence for monitoring snapshots.

The database is local to the deployment by default. Use a managed database and
appropriate access controls for shared or production environments.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_DB_PATH = Path("artifacts/monitoring_history.db")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


def initialize_monitoring_store(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                monitor_type TEXT NOT NULL,
                status TEXT NOT NULL,
                labeled_rows INTEGER,
                payload_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_monitoring_runs_created_at "
            "ON monitoring_runs(created_at)"
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS monitoring_alerts (
                alert_key TEXT PRIMARY KEY,
                monitor_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL,
                title TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                last_run_id INTEGER NOT NULL,
                occurrences INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_monitoring_alerts_status "
            "ON monitoring_alerts(status, severity)"
        )


def save_monitoring_run(
    monitor_type: str,
    result: dict[str, Any],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    if monitor_type not in {"feature_drift", "delayed_performance"}:
        raise ValueError("monitor_type must be feature_drift or delayed_performance")
    initialize_monitoring_store(db_path)
    safe_result = _json_safe(result)
    status = safe_result.get("overall_status", "recorded")
    labeled_rows = safe_result.get("labeled_rows")
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO monitoring_runs
                (created_at, monitor_type, status, labeled_rows, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                created_at,
                monitor_type,
                status,
                labeled_rows,
                json.dumps(safe_result, allow_nan=False),
            ),
        )
        run_id = int(cursor.lastrowid)
        _update_alerts(connection, monitor_type, safe_result, run_id, created_at)
        return run_id


def _derive_alerts(monitor_type: str, result: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Return active alert keys mapped to (severity, title) for one monitoring run."""
    alerts: dict[str, tuple[str, str]] = {}
    if monitor_type == "feature_drift":
        for feature, details in result.get("features", {}).items():
            status = details.get("status")
            if status in {"warning", "critical"}:
                alerts[f"feature_drift:{feature}"] = (
                    status, f"Feature drift: {feature} ({status})"
                )
    elif monitor_type == "delayed_performance":
        change = result.get("performance_change", {})
        if change.get("status") == "review_required":
            signals = change.get("signals", [])
            severity = "critical" if len(signals) >= 2 else "warning"
            alerts["delayed_performance:deterioration"] = (
                severity, "Delayed-label performance deterioration"
            )
    return alerts


def _update_alerts(
    connection: sqlite3.Connection,
    monitor_type: str,
    result: dict[str, Any],
    run_id: int,
    timestamp: str,
) -> None:
    """Upsert active alerts and resolve alerts absent from the latest same-type run."""
    current = _derive_alerts(monitor_type, result)
    existing = connection.execute(
        "SELECT alert_key FROM monitoring_alerts "
        "WHERE monitor_type = ? AND status = 'active'",
        (monitor_type,),
    ).fetchall()
    for (alert_key,) in existing:
        if alert_key not in current:
            connection.execute(
                "UPDATE monitoring_alerts SET status = 'resolved', last_seen = ?, "
                "last_run_id = ? WHERE alert_key = ?",
                (timestamp, run_id, alert_key),
            )
    for alert_key, (severity, title) in current.items():
        connection.execute(
            """
            INSERT INTO monitoring_alerts
                (alert_key, monitor_type, severity, status, title,
                 first_seen, last_seen, last_run_id, occurrences)
            VALUES (?, ?, ?, 'active', ?, ?, ?, ?, 1)
            ON CONFLICT(alert_key) DO UPDATE SET
                severity = excluded.severity,
                status = 'active',
                title = excluded.title,
                last_seen = excluded.last_seen,
                last_run_id = excluded.last_run_id,
                occurrences = CASE
                    WHEN monitoring_alerts.status = 'active'
                    THEN monitoring_alerts.occurrences + 1
                    ELSE 1
                END
            """,
            (alert_key, monitor_type, severity, title, timestamp, timestamp, run_id),
        )


def load_monitoring_alerts(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    status: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Load active or resolved alert records, newest activity first."""
    if limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000")
    if status is not None and status not in {"active", "resolved"}:
        raise ValueError("status must be active or resolved")
    path = Path(db_path)
    if not path.exists():
        return []
    initialize_monitoring_store(path)  # Creates the alert table for pre-alert databases.
    query = (
        "SELECT alert_key, monitor_type, severity, status, title, first_seen, "
        "last_seen, last_run_id, occurrences FROM monitoring_alerts"
    )
    parameters: tuple[Any, ...] = ()
    if status is not None:
        query += " WHERE status = ?"
        parameters = (status,)
    query += (
        " ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, last_seen DESC LIMIT ?"
    )
    parameters += (limit,)
    with sqlite3.connect(path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    keys = (
        "alert_key", "monitor_type", "severity", "status", "title",
        "first_seen", "last_seen", "last_run_id", "occurrences",
    )
    return [dict(zip(keys, row)) for row in rows]


def load_monitoring_runs(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    monitor_type: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    if limit < 1 or limit > 1000:
        raise ValueError("limit must be between 1 and 1000")
    path = Path(db_path)
    if not path.exists():
        return []
    query = (
        "SELECT id, created_at, monitor_type, status, labeled_rows, payload_json "
        "FROM monitoring_runs"
    )
    parameters: tuple[Any, ...] = ()
    if monitor_type is not None:
        query += " WHERE monitor_type = ?"
        parameters = (monitor_type,)
    query += " ORDER BY created_at DESC, id DESC LIMIT ?"
    parameters += (limit,)
    with sqlite3.connect(path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [
        {
            "id": row[0],
            "created_at": row[1],
            "monitor_type": row[2],
            "status": row[3],
            "labeled_rows": row[4],
            "result": json.loads(row[5]),
        }
        for row in rows
    ]
