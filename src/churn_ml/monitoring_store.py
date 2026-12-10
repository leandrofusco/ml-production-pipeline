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
        return int(cursor.lastrowid)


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
