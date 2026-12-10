"""Structured qualitative customer context, kept separate from model features."""
from __future__ import annotations
from typing import Any
import pandas as pd

ALLOWED_RESOLUTION_STATUSES = {"resolved", "unresolved", "partially_resolved", "new_finding", "monitoring"}

def summarize_customer_context(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize meeting/customer-success events without treating them as model inputs.

    Expected fields: event_date, source, product_area, topic, summary,
    resolution_status, follow_up_required.
    """
    required = {"event_date", "source", "product_area", "topic", "summary", "resolution_status"}
    normalized = []
    for index, event in enumerate(events):
        missing = required - set(event)
        if missing:
            raise ValueError(f"Context event {index} missing fields: {sorted(missing)}")
        status = event["resolution_status"]
        if status not in ALLOWED_RESOLUTION_STATUSES:
            raise ValueError(f"Unsupported resolution_status: {status}")
        normalized.append({
            **event,
            "follow_up_required": (\n                status in {"unresolved", "partially_resolved", "new_finding"}\n                if event.get("follow_up_required") is None else bool(event["follow_up_required"])\n            ),
        })
    if not normalized:
        return {
            "event_count": 0,
            "open_or_new_items": 0,
            "events": [],
            "note": "No qualitative customer context was supplied.",
        }
    ordered = sorted(normalized, key=lambda item: str(item["event_date"]), reverse=True)
    open_items = [
        item for item in ordered
        if item["follow_up_required"] or item["resolution_status"] in {"unresolved", "partially_resolved", "new_finding"}
    ]
    return {
        "event_count": len(ordered),
        "open_or_new_items": len(open_items),
        "events": ordered,
        "note": (
            "These meeting and relationship records provide complementary business context. "
            "They were not used to calculate the model probability unless explicitly engineered "
            "as model features in a separately documented training pipeline."
        ),
    }
