"""Local Streamlit dashboard for calibration and persisted model monitoring.

Run with: streamlit run dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from churn_ml.monitoring_store import (
    DEFAULT_DB_PATH,
    load_monitoring_alerts,
    load_monitoring_runs,
)


st.set_page_config(page_title="Churn Model Monitoring", layout="wide")
st.title("Customer Health & Churn — Model Monitoring")

# Training writes this artifact alongside the serialized model. Keeping the
# calibration view independent of the monitoring database lets users inspect
# the latest offline evaluation before any monitoring runs have been recorded.
metrics_path = Path("artifacts/metrics.json")
st.subheader("Probability calibration")
if metrics_path.is_file():
    try:
        training_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        evaluations = {"Temporal holdout": training_metrics.get("calibration")}
        unseen = training_metrics.get("unseen_customer_evaluation", {})
        if unseen.get("calibration"):
            evaluations["Unseen-customer holdout"] = unseen["calibration"]
        evaluations = {
            label: result
            for label, result in evaluations.items()
            if isinstance(result, dict) and result.get("bins")
        }
        if evaluations:
            selected_evaluation = st.selectbox(
                "Evaluation strategy", list(evaluations)
            )
            calibration = evaluations[selected_evaluation]
            bins = pd.DataFrame(calibration["bins"])
            chart = bins.rename(
                columns={
                    "mean_predicted_probability": "Mean predicted probability",
                    "observed_event_rate": "Observed event rate",
                }
            )
            chart["Perfect calibration"] = chart[
                "Mean predicted probability"
            ]
            st.metric(
                "Expected calibration error (ECE)",
                f"{calibration['expected_calibration_error']:.4f}",
            )
            st.line_chart(
                chart,
                x="Mean predicted probability",
                y=["Observed event rate", "Perfect calibration"],
            )
            st.caption(
                "Each point represents a non-empty equal-width probability bin. "
                "Closer alignment with the diagonal indicates better agreement "
                "between predicted probabilities and observed event rates. "
                "Interpret alongside bin counts and sample size."
            )
            st.dataframe(
                bins.rename(
                    columns={
                        "bin_lower": "Bin lower bound",
                        "bin_upper": "Bin upper bound",
                        "count": "Rows",
                        "mean_predicted_probability": "Mean predicted probability",
                        "observed_event_rate": "Observed event rate",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("The metrics artifact does not contain calibration bins.")
    except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
        st.warning(f"Could not read calibration metrics from {metrics_path}: {exc}")
else:
    st.info(
        "No training metrics found. Run the training command to create "
        "artifacts/metrics.json and populate this calibration view."
    )

st.divider()
st.subheader("Calibration by customer segment")
segment_evaluations = {
    "Temporal holdout": training_metrics.get("subgroup_calibration")
    if "training_metrics" in locals() else None,
    "Unseen-customer holdout": training_metrics.get(
        "unseen_customer_evaluation", {}
    ).get("subgroup_calibration")
    if "training_metrics" in locals() else None,
}
available_segment_evaluations = {
    label: result
    for label, result in segment_evaluations.items()
    if isinstance(result, dict)
    and any(isinstance(rows, list) and rows for rows in result.values())
}
if available_segment_evaluations:
    segment_strategy = st.selectbox(
        "Segment evaluation", list(available_segment_evaluations)
    )
    selected_segments = available_segment_evaluations[segment_strategy]
    segment_dimension = st.selectbox(
        "Segment dimension",
        [dimension for dimension, rows in selected_segments.items() if rows],
    )
    segment_rows = selected_segments[segment_dimension]
    segment_table = pd.DataFrame(
        [
            {
                "Segment": row["segment"],
                "Rows": row["count"],
                "Churn rate": row["churn_rate"],
                "Brier score": row["brier_score"],
                "ECE": row["expected_calibration_error"],
            }
            for row in segment_rows
        ]
    )
    st.dataframe(segment_table, use_container_width=True, hide_index=True)
    chosen_segment = st.selectbox(
        "Segment reliability detail",
        [row["segment"] for row in segment_rows],
    )
    selected_row = next(
        row for row in segment_rows if row["segment"] == chosen_segment
    )
    reliability = pd.DataFrame(selected_row["bins"]).rename(
        columns={
            "mean_predicted_probability": "Mean predicted probability",
            "observed_event_rate": "Observed event rate",
        }
    )
    reliability["Perfect calibration"] = reliability[
        "Mean predicted probability"
    ]
    st.metric(
        "Segment ECE",
        f"{selected_row['expected_calibration_error']:.4f}",
    )
    st.line_chart(
        reliability,
        x="Mean predicted probability",
        y=["Observed event rate", "Perfect calibration"],
    )
    st.caption(
        "Segments below 30 observations are omitted. Small subgroup estimates "
        "can still be noisy; these diagnostics do not establish causality or "
        "prove fairness. Review sample counts and uncertainty before acting."
    )
else:
    st.info(
        "No sufficiently large customer segments are available in the metrics artifact."
    )

st.divider()
st.subheader("Monitoring history")
st.caption(f"Monitoring history: {DEFAULT_DB_PATH}")
runs = load_monitoring_runs(DEFAULT_DB_PATH, limit=500)
alerts = load_monitoring_alerts(DEFAULT_DB_PATH, limit=200)
st.subheader("Alert center")
active_alerts = [alert for alert in alerts if alert["status"] == "active"]
if active_alerts:
    alert_table = pd.DataFrame(
        [
            {
                "Severity": alert["severity"].upper(),
                "Alert": alert["title"],
                "Occurrences": alert["occurrences"],
                "First seen": alert["first_seen"],
                "Last seen": alert["last_seen"],
                "Last run": alert["last_run_id"],
            }
            for alert in active_alerts
        ]
    )
    st.dataframe(alert_table, use_container_width=True, hide_index=True)
else:
    st.success("No active monitoring alerts.")

with st.expander("Resolved alert history"):
    resolved_alerts = [alert for alert in alerts if alert["status"] == "resolved"]
    if resolved_alerts:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Severity": alert["severity"].upper(),
                        "Alert": alert["title"],
                        "Occurrences": alert["occurrences"],
                        "First seen": alert["first_seen"],
                        "Last seen": alert["last_seen"],
                    }
                    for alert in resolved_alerts
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No resolved alerts recorded yet.")
if not runs:
    st.info(
        "No monitoring runs have been persisted yet. Record feature-drift or "
        "delayed-performance results with the monitoring_store module, then refresh."
    )
    st.stop()

history = pd.DataFrame(
    [
        {
            "Run": run["id"],
            "Date (UTC)": run["created_at"],
            "Type": run["monitor_type"],
            "Status": run["status"],
            "Labeled rows": run["labeled_rows"],
        }
        for run in runs
    ]
)
selected_type = st.selectbox(
    "Monitoring type", ["all", "feature_drift", "delayed_performance"]
)
if selected_type != "all":
    runs = [run for run in runs if run["monitor_type"] == selected_type]
    history = history[history["Type"] == selected_type]

st.subheader("Run history")
st.dataframe(history, use_container_width=True, hide_index=True)

performance_runs = [
    run for run in runs
    if run["monitor_type"] == "delayed_performance"
    and run["result"].get("overall") is not None
]
if performance_runs:
    st.subheader("Delayed-label model performance")
    metrics = pd.DataFrame(
        [
            {
                "Date (UTC)": run["created_at"],
                "ROC-AUC": run["result"]["overall"].get("roc_auc"),
                "PR-AUC": run["result"]["overall"].get("pr_auc"),
                "Brier": run["result"]["overall"].get("brier_score"),
                "Precision": run["result"]["overall"].get("precision"),
                "Recall": run["result"]["overall"].get("recall"),
                "F1": run["result"]["overall"].get("f1"),
                "Labeled rows": run["labeled_rows"],
            }
            for run in reversed(performance_runs)
        ]
    )
    st.line_chart(metrics.set_index("Date (UTC)")[["ROC-AUC", "PR-AUC", "F1"]])
    st.dataframe(metrics, use_container_width=True, hide_index=True)

    latest_change = performance_runs[0]["result"].get("performance_change", {})
    st.subheader("Earliest vs. latest labeled cohort")
    change_status = latest_change.get("status", "not_available")
    st.write(f"Comparison status: **{change_status}**")
    if change_status == "insufficient_data":
        st.info(
            "At least 30 labeled predictions are required in both endpoint "
            "periods. This comparison is withheld when either cohort is too small."
        )
    elif latest_change.get("deltas"):
        delta = latest_change["deltas"]
        change_cols = st.columns(3)
        for column, metric, label in zip(
            change_cols,
            ("roc_auc", "brier_score", "f1"),
            ("ROC-AUC change", "Brier change", "F1 change"),
        ):
            value = delta.get(metric)
            column.metric(label, "N/A" if value is None else f"{value:+.3f}")
        st.caption(
            f"Reference: {latest_change.get('reference_period')} "
            f"({latest_change.get('reference_rows')} rows) · "
            f"Latest: {latest_change.get('current_period')} "
            f"({latest_change.get('current_rows')} rows). "
            "Thresholds are operational review heuristics, not significance tests."
        )
        if change_status == "review_required":
            st.warning(
                "A performance deterioration signal does not prove concept drift. "
                "Investigate input/data quality, seasonality, cohort composition, "
                "label maturity and changes to the churn definition."
            )
        else:
            st.info(
                "No configured deterioration threshold was breached; this does not "
                "guarantee stable performance."
            )

drift_runs = [run for run in runs if run["monitor_type"] == "feature_drift"]
if drift_runs:
    st.subheader("Latest feature drift details")
    latest = drift_runs[0]
    st.markdown(
    f"Latest status: **{latest['status']}** · "
    f"Recorded at {latest['created_at']}"
)
    feature_rows = [
        {"Feature": feature, **details}
        for feature, details in latest["result"].get("features", {}).items()
    ]
    if feature_rows:
        st.dataframe(pd.DataFrame(feature_rows), use_container_width=True, hide_index=True)

with st.expander("Latest stored result (JSON)"):
    st.json(runs[0]["result"])
