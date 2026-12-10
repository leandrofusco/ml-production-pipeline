# Enterprise Churn Prediction Platform

A privacy-safe, reproducible reference implementation of a customer churn prediction workflow. The repository uses **synthetic data only** and is designed to demonstrate the modeling and engineering lifecycle behind a practical ML service.

> This is an independent portfolio project. It does not contain company code, customer data, credentials, or proprietary business rules.

## Project scope

The first iteration includes:

- Reproducible synthetic subscription data generation.
- Explicit feature selection to keep the target and snapshot date out of model inputs.
- Chronological train/test split to simulate evaluation on future observations.
- LightGBM binary classification baseline.
- ROC-AUC, PR-AUC, precision, recall, and F1 reporting.
- Persisted model artifact and metrics.
- FastAPI inference endpoint with request validation.
- Unit tests and GitHub Actions CI.

## Architecture

```text
Synthetic subscription data
          |
          v
Feature selection and validation
          |
          v
Chronological train / test split
          |
          v
LightGBM training and evaluation
          |
          +------> metrics.json
          |
          v
Model artifact (joblib)
          |
          v
FastAPI /predict
```

## Repository structure

```text
.
├── .github/workflows/ci.yml
├── src/churn_ml/
│   ├── api.py
│   ├── data.py
│   ├── features.py
│   └── train.py
├── tests/test_features.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quickstart

Use Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train and save artifacts under ./artifacts
PYTHONPATH=src python -m churn_ml.train

# Run the API after training
PYTHONPATH=src uvicorn churn_ml.api:app --reload
```

Open the interactive API documentation at http://127.0.0.1:8000/docs.

### Example prediction

Send a POST request to `/predict`:

```json
{
  "tenure_months": 8,
  "monthly_fee": 220.0,
  "support_tickets_90d": 3,
  "late_payments_6m": 2,
  "product_usage": 0.28,
  "contract_type": "monthly",
  "auto_pay": 0
}
```

The response contains a churn probability and a simple illustrative risk band. The 0.4 and 0.7 risk cutoffs are demonstration defaults, not business-approved intervention thresholds.

## Docker

Train the model locally first so that `artifacts/churn_model.joblib` exists. Then build and run:

```bash
docker build -t churn-prediction-api .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/artifacts:/app/artifacts" churn-prediction-api
```

## Evaluation notes

- The split is chronological, not random. This better represents a future-facing prediction scenario.
- The synthetic target is generated from known simulated relationships. Metrics are useful for validating the pipeline, not for claiming real-world business performance.
- The default classification threshold is 0.5. In a real retention program, the threshold should be selected using intervention capacity, calibration, and the relative costs of false positives and false negatives.
- ROC-AUC and PR-AUC should be reviewed together, especially when churn is relatively infrequent.
- Feature availability must be defined as of the prediction timestamp to prevent temporal leakage.

## Engineering roadmap

- [x] Synthetic data generation.
- [x] Leakage-aware feature selection and temporal split.
- [x] LightGBM baseline and evaluation metrics.
- [x] FastAPI inference endpoint.
- [x] Unit tests and CI workflow.
- [ ] Add experiment tracking with MLflow.
- [ ] Add data and model validation checks.
- [ ] Add calibration and business-driven threshold selection.
- [ ] Add explainability with SHAP.
- [ ] Add monitoring for data drift and delayed model performance.
- [ ] Add an Airflow training pipeline.

## Responsible use

This project is educational and demonstrative. It is not a production-ready retention decision system. Before operational use, add access controls, authentication, observability, model governance, privacy review, monitoring, and human oversight for consequential customer actions.
