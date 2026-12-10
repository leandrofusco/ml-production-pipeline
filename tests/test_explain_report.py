import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from churn_ml.data import make_synthetic_churn_data
from churn_ml.features import prepare_features, temporal_split
from churn_ml.explain import explain_customer
from churn_ml.report import build_customer_report

def _trained_model():
    data = make_synthetic_churn_data(300)
    train, _ = temporal_split(data)
    x = prepare_features(train)
    model = LGBMClassifier(n_estimators=20, verbosity=-1, random_state=7)
    model.fit(x, train["churned"], categorical_feature=["contract_type"])
    return model, x.iloc[[0]]

def test_explanation_returns_ranked_signed_contributions():
    model, customer = _trained_model()
    result = explain_customer(model, customer, top_n=3)
    assert len(result) == 3
    assert all("feature" in row and "contribution" in row for row in result)
    scores = [abs(row["contribution"]) for row in result]
    assert scores == sorted(scores, reverse=True)

def test_explanation_requires_one_customer():
    model, customer = _trained_model()
    with pytest.raises(ValueError):
        explain_customer(model, pd.concat([customer, customer]))

def test_customer_report_contains_probability_and_interpretation():
    report = build_customer_report(0.76, [{
        "feature": "product_usage", "value": 0.2,
        "contribution": 0.8, "direction": "increases"
    }], customer_id="demo-001")
    assert "76.0%" in report
    assert "product usage" in report
    assert "do not establish" in report

def test_report_rejects_invalid_probability():
    with pytest.raises(ValueError):
        build_customer_report(1.2, [])
