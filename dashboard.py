"""Local Streamlit dashboard for persisted model-monitoring runs.

Run with: streamlit run dashboard.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from churn_ml.monitoring_store import DEFAULT_DB_PATH, load_monitoring_runs


st.set_page_config(page_title="Churn Model Monitoring", layout="wide")
st.title("Customer Health & Churn — Model Monitoring")
st.caption(f"Monitoring history: {DEFAULT_DB_PATH}")

runs = load_monitoring_runs(DEFAULT_DB_PATH, limit=500)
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

drift_runs = [run for run in runs if run["monitor_type"] == "feature_drift"]
if drift_runs:
    st.subheader("Latest feature drift details")
    latest = drift_runs[0]
    st.write(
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
