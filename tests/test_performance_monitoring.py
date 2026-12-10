import pandas as pd
import pytest

from churn_ml.performance_monitoring import evaluate_delayed_performance


def sample_predictions():
    return pd.DataFrame(
        {
            "prediction_date": [
                "2025-01-02", "2025-01-12", "2025-02-03", "2025-02-17",
                "2025-02-20", "2025-03-01",
            ],
            "churn_probability": [0.1, 0.8, 0.2, 0.7, 0.9, 0.4],
            "actual_churn": [0, 1, 0, 1, None, 0],
        }
    )


def test_delayed_performance_excludes_unlabeled_rows_and_groups_by_prediction_month():
    result = evaluate_delayed_performance(sample_predictions(), threshold=0.5)

    assert result["labeled_rows"] == 5
    assert result["unlabeled_rows"] == 1
    assert len(result["by_period"]) == 3
    assert result["overall"]["rows"] == 5
    assert result["overall"]["roc_auc"] == pytest.approx(1.0)


def test_single_class_period_reports_auc_as_unavailable():
    data = pd.DataFrame(
        {
            "prediction_date": ["2025-01-02", "2025-01-03"],
            "churn_probability": [0.1, 0.2],
            "actual_churn": [0, 0],
        }
    )
    result = evaluate_delayed_performance(data)

    assert result["overall"]["roc_auc"] is None
    assert result["overall"]["roc_auc_status"] == "requires_both_classes"


def test_invalid_probability_or_label_is_rejected():
    data = sample_predictions()
    data.loc[0, "churn_probability"] = 1.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_delayed_performance(data)

    data = sample_predictions()
    data.loc[0, "actual_churn"] = 2
    with pytest.raises(ValueError, match="binary values"):
        evaluate_delayed_performance(data)


def test_empty_or_missing_columns_are_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_delayed_performance(pd.DataFrame())
    with pytest.raises(ValueError, match="Missing required"):
        evaluate_delayed_performance(pd.DataFrame({"actual_churn": [0]}))
