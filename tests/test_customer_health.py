import pandas as pd
import pytest
from churn_ml.trajectory import summarize_risk_trajectory
from churn_ml.cohorts import find_similar_customers

def test_risk_trajectory_detects_increasing_risk():
    data = pd.DataFrame({
        "customer_id": ["a", "a", "a"],
        "snapshot_date": pd.to_datetime(["2025-03-01", "2025-01-01", "2025-02-01"]),
        "churn_probability": [0.8, 0.2, 0.5],
    })
    result = summarize_risk_trajectory(data)
    assert result["trend"] == "increasing"
    assert result["initial_probability"] == 0.2
    assert result["latest_probability"] == 0.8

def test_single_snapshot_has_insufficient_history():
    data = pd.DataFrame({"customer_id": ["a"], "snapshot_date": ["2025-01-01"], "churn_probability": [0.4]})
    assert summarize_risk_trajectory(data)["trend"] == "insufficient_history"

def test_trajectory_rejects_multiple_customers():
    data = pd.DataFrame({"customer_id": ["a", "b"], "snapshot_date": [1, 2], "churn_probability": [0.2, 0.3]})
    with pytest.raises(ValueError):
        summarize_risk_trajectory(data)

def test_similar_customer_lookup_returns_neighbors_and_outcomes():
    reference = pd.DataFrame({
        "tenure_months": [10, 11, 50],
        "product_usage": [0.2, 0.25, 0.9],
        "contract_type": ["monthly", "monthly", "annual"],
        "churned": [1, 0, 0],
    })
    target = pd.DataFrame({"tenure_months": [10], "product_usage": [0.22], "contract_type": ["monthly"]})
    peers = find_similar_customers(
        reference, target,
        ["tenure_months", "product_usage", "contract_type"],
        categorical_columns=["contract_type"], outcome_column="churned", n_neighbors=2,
    )
    assert len(peers) == 2
    assert "historical_outcome" in peers[0]
    assert 0 < peers[0]["similarity_score"] <= 1

def test_similar_customer_lookup_rejects_multiple_targets():
    reference = pd.DataFrame({"x": [1, 2]})
    with pytest.raises(ValueError):
        find_similar_customers(reference, reference, ["x"])
