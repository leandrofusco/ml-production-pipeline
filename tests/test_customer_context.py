import pytest
from churn_ml.context import summarize_customer_context

def test_context_separates_open_items_from_resolved_items():
    events = [
        {"event_date": "2025-01-01", "source": "meeting", "product_area": "ERP",
         "topic": "reporting", "summary": "Requested report adjustment",
         "resolution_status": "unresolved"},
        {"event_date": "2025-01-02", "source": "assembly", "product_area": "CRM",
         "topic": "training", "summary": "Training completed",
         "resolution_status": "resolved"},
    ]
    result = summarize_customer_context(events)
    assert result["event_count"] == 2
    assert result["open_or_new_items"] == 1
    assert "not used to calculate" in result["note"]

def test_context_defaults_follow_up_for_new_finding():
    event = {"event_date": "2025-02-01", "source": "meeting", "product_area": "ERP",
             "topic": "integration", "summary": "New integration dependency found",
             "resolution_status": "new_finding"}
    assert summarize_customer_context([event])["events"][0]["follow_up_required"] is True

def test_context_rejects_unknown_status():
    event = {"event_date": "2025-02-01", "source": "meeting", "product_area": "ERP",
             "topic": "issue", "summary": "Something happened",
             "resolution_status": "maybe"}
    with pytest.raises(ValueError):
        summarize_customer_context([event])

from churn_ml.report import build_customer_report

def test_report_displays_qualitative_context_separately_from_model_features():
    context = summarize_customer_context([{
        "event_date": "2025-02-10",
        "source": "customer_meeting",
        "product_area": "ERP",
        "topic": "assembly_management",
        "summary": "Customer reported an unresolved workflow issue.",
        "resolution_status": "unresolved",
    }])
    report = build_customer_report(0.61, [], customer_id="synthetic-42", context_summary=context)
    assert "Model evidence" in report
    assert "Relationship context" in report
    assert "unresolved workflow issue" in report
    assert "not automatically model features" in report
