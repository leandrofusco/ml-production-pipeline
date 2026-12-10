"""Business-readable per-customer churn intelligence report."""
from __future__ import annotations
from typing import Any

FEATURE_LABELS = {
    "tenure_months": "customer tenure (months)",
    "monthly_fee": "monthly fee",
    "support_tickets_90d": "support tickets in the last 90 days",
    "late_payments_6m": "late payments in the last 6 months",
    "product_usage": "product usage",
    "contract_type": "contract type",
    "auto_pay": "automatic payment",
}

def build_customer_report(churn_probability: float, explanations: list[dict[str, Any]], customer_id: str = "Not provided", context_summary: dict[str, Any] | None = None) -> str:
    """Build a deterministic Markdown report from model output and contributions."""
    if not 0 <= churn_probability <= 1:
        raise ValueError("churn_probability must be between 0 and 1")
    if churn_probability >= 0.7:
        band = "Elevated estimated risk"
    elif churn_probability >= 0.4:
        band = "Moderate estimated risk"
    else:
        band = "Lower estimated risk"
    lines = [
        f"# Customer health report — {customer_id}",
        "",
        f"**Estimated churn probability:** {churn_probability:.1%}",
        f"**Illustrative risk band:** {band}",
        "",
        "## Most relevant model signals",
        "",
    ]
    if not explanations:
        lines.append("No feature contributions were provided.")
    else:
        for item in explanations:
            feature = FEATURE_LABELS.get(item["feature"], item["feature"])
            lines.append(
                f"- **{feature}** (observed value: {item['value']}): "
                f"{item['direction']} the model's churn score "
                f"(contribution: {item['contribution']:+.4f})."
            )
    lines.extend([
        "",
        "## Business context",
        "",
        "These signals describe patterns used by the predictive model. They do not establish "
        "the customer's intention to leave or prove that any feature caused the estimated risk.",
        "",
        "## Suggested review",
        "",
        "Use the signals as a starting point for a human review. Validate the customer's context "
        "before choosing a retention, support, adoption, or relationship-strengthening action.",
        "",
        "_This is a decision-support estimate, not an automated decision._",
    ])
    return "\n".join(lines)
