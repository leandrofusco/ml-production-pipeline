"""Optional Slack delivery for newly raised monitoring alerts.

Webhook URLs are read from the environment and are never persisted. Failed
deliveries remain in the SQLite outbox for a later retry.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from churn_ml.monitoring_store import (
    DEFAULT_DB_PATH,
    load_pending_notifications,
    update_notification_delivery,
)


def dispatch_pending_alert_notifications(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    webhook_url: str | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Send pending alert-transition events to Slack; no-op when unconfigured."""
    url = webhook_url or os.getenv("SLACK_WEBHOOK_URL")
    if not url:
        return {"configured": False, "sent": 0, "failed": 0, "pending": len(load_pending_notifications(db_path))}
    if not url.startswith("https://hooks.slack.com/"):
        raise ValueError("SLACK_WEBHOOK_URL must be a Slack HTTPS incoming-webhook URL")

    sent = failed = 0
    for event in load_pending_notifications(db_path):
        payload = event["payload"]
        message = {
            "text": (
                f"[{payload['severity'].upper()}] {payload['title']} "
                f"(alert: {payload['alert_key']}, run: {payload['run_id']})"
            )
        }
        request = Request(
            url,
            data=json.dumps(message).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                if not 200 <= response.status < 300:
                    raise RuntimeError(f"Slack returned HTTP {response.status}")
            update_notification_delivery(event["id"], db_path=db_path)
            sent += 1
        except Exception as exc:  # Keep the event pending; retry on a later monitoring run.
            update_notification_delivery(
                event["id"], db_path=db_path, error=f"{type(exc).__name__}: {exc}"
            )
            failed += 1
    return {
        "configured": True,
        "sent": sent,
        "failed": failed,
        "pending": len(load_pending_notifications(db_path)),
    }
