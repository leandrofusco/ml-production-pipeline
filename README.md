# Customer Health & Churn Intelligence

A privacy-safe reference implementation for estimating customer churn risk from behavioral patterns and translating model signals into proactive customer-success actions. Uses **synthetic data only**; it contains no company code, customer data, credentials, or proprietary business rules.

## Product concept

The model learns relationships between customer behavior and historical churn outcomes. For a given customer snapshot, it estimates how strongly that customer's observed behavior resembles patterns associated with churn in the historical population.

This is **not a direct measurement of customer intent**. The output is a probabilistic risk estimate based on available behavioral evidence. It should support, not replace, customer-success judgment and direct customer conversations.

The intended operating loop has three parts:

1. **Behavioral patterns:** learn from historical customers who churned and customers who stayed, considering signals such as product usage, payment behavior, support interactions, tenure, and contract characteristics.
2. **Customer health trajectory:** compare repeated snapshots for the same customer to understand whether their estimated risk is increasing, stable, or decreasing. A single prediction is a point-in-time estimate; trend analysis requires longitudinal customer snapshots.
3. **Proactive customer success:** prioritize appropriate retention interventions for customers whose risk is rising, while also identifying healthy customers who may benefit from relationship-strengthening, adoption, education, or preventive care.

The long-term vision is broader than a binary churn classifier: it is a **Customer Health & Churn Intelligence** workflow that helps teams decide whom to contact, why, and with what kind of action.

## Current capabilities

- Reproducible synthetic subscription data and explicit feature selection.
- Chronological train / validation / test windows (60 / 20 / 20 by default).
- LightGBM binary classifier and validation-only operating-threshold selection.
- Future test evaluation: ROC-AUC, PR-AUC, Brier score, precision, recall, and F1.
- MLflow tracking for parameters, metrics, and artifacts.
- FastAPI inference, request validation, unit tests, Docker, and GitHub Actions CI.

## Current prototype vs. target capability

The current baseline learns population-level behavioral associations and returns a churn probability for a customer snapshot. It does **not yet** implement nearest-neighbor customer similarity, repeated customer-level trajectories, health-state transitions, or a retention recommendation engine. Those are explicit next steps, not claims about existing functionality.

## Architecture

```text
Historical behavioral patterns -> Feature preparation -> Temporal train/validation/test
                                                        |
                                                     LightGBM
                                                        |
                                            Customer churn-risk estimate
                                                        |
                                      (planned) longitudinal risk trajectory
                                                        |
                                      (planned) customer-success action policy
```

## Quickstart

Python 3.11+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m churn_ml.train
PYTHONPATH=src uvicorn churn_ml.api:app --reload
```

Training writes `artifacts/churn_model.joblib` and `artifacts/metrics.json`, and creates a local MLflow run. Start the experiment UI with `mlflow ui`. API documentation: http://127.0.0.1:8000/docs.

## Evaluation methodology

- The earliest 60% is training, the next 20% validation, and the latest 20% is held out for final testing.
- The classification threshold is selected using validation F1 only; test metrics are calculated on the later holdout.
- This F1-based threshold is an explicit baseline, not necessarily the right business objective. A real retention policy should consider intervention capacity, calibration, expected value, and false-positive / false-negative costs.
- Brier score is a probability-quality metric, but does not replace a full calibration study.
- Feature availability must be defined at prediction time to avoid temporal leakage.
- Churn risk is a model estimate, not proof that a customer intends to leave. Human review and customer context remain essential.

## API example

POST `/predict`:

```json
{
  "tenure_months": 8, "monthly_fee": 220.0, "support_tickets_90d": 3,
  "late_payments_6m": 2, "product_usage": 0.28,
  "contract_type": "monthly", "auto_pay": 0
}
```

Risk bands are illustrative defaults, not business-approved intervention thresholds.

## Roadmap

- [x] Synthetic data, leakage-aware features, and temporal splits.
- [x] Validation-only threshold selection and future-window evaluation.
- [x] LightGBM baseline and MLflow tracking.
- [x] FastAPI, tests, Docker, and CI.
- [ ] SHAP explanations and segment-level error analysis.
- [ ] Longitudinal customer snapshots and risk trajectory (increasing / stable / decreasing).
- [ ] Similar-customer cohort analysis to contextualize behavioral patterns.
- [ ] Customer-health states and proactive playbooks for both at-risk and healthy customers.
- [ ] Data drift and delayed performance monitoring.
- [ ] Calibration study, business-value intervention policy, Airflow, and dashboard.

## Responsible use

Educational reference implementation, not a production-ready customer decision system. Operational use requires authentication, authorization, observability, privacy/security review, governance, monitoring, and human oversight for consequential customer actions. Avoid treating a risk score as a statement of customer intent or using it as the sole basis for customer treatment.
