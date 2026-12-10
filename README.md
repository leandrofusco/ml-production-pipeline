# Enterprise Churn Prediction Platform

A privacy-safe, reproducible customer churn prediction reference implementation using **synthetic data only**. This is an independent portfolio project; it contains no company code, customer data, credentials, or proprietary business rules.

## Current capabilities

- Reproducible synthetic subscription data and explicit feature selection.
- Chronological train / validation / test windows (60 / 20 / 20 by default).
- LightGBM binary classifier and validation-only operating-threshold selection.
- Future test evaluation: ROC-AUC, PR-AUC, Brier score, precision, recall, and F1.
- MLflow tracking for parameters, metrics, and artifacts.
- FastAPI inference, request validation, unit tests, Docker, and GitHub Actions CI.

## Architecture

```text
Synthetic data -> Feature selection -> Chronological 60/20/20 split
                                      |          |           |
                                    Train    Validation     Test
                                      |          |           ^
                                   LightGBM  Threshold       |
                                      +----------+-----------+
                                                 |
                                      Future-window evaluation
                                          |             |
                                        MLflow      Model artifact
                                                       |
                                                   FastAPI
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
- [ ] Data drift and delayed performance monitoring.
- [ ] Calibration study, business-value threshold policy, Airflow, and dashboard.

## Responsible use

Educational reference implementation, not a production-ready customer decision system. Operational use requires authentication, authorization, observability, privacy/security review, governance, monitoring, and human oversight for consequential customer actions.
