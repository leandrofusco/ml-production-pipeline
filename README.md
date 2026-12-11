# Customer Health & Churn Intelligence

[![CI](https://github.com/leandrofusco/ml-production-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/leandrofusco/ml-production-pipeline/actions/workflows/ci.yml)

> Synthetic-data portfolio project demonstrating temporal churn modeling, explainable customer reports, and model monitoring.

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

- Reproducible synthetic subscription records and explicit feature selection. The training generator now creates repeated monthly snapshots with stable synthetic customer IDs. The target `churned` is a forward-looking label: a simulated churn event within 90 days after each snapshot. Snapshots after churn and snapshots without a fully matured 90-day outcome window are excluded.
- Chronological train / validation / test windows (60 / 20 / 20 by default).
- LightGBM binary classifier and validation-only operating-threshold selection.
- Future-period evaluation and a separate unseen-customer evaluation, each with an independently fitted model and validation-selected threshold. Both report ROC-AUC, PR-AUC, Brier score, expected calibration error (ECE) with reliability-bin details, precision, recall, and F1; the serialized API model remains the temporal model.
- MLflow tracking for parameters, metrics, and artifacts.
- FastAPI inference and a per-customer report endpoint with signed LightGBM TreeSHAP contributions.
- Deterministic Markdown report with probability, key signals, observed values, and business-review guidance.
- Longitudinal risk trajectory utility (increasing / stable / decreasing) across customer snapshots.
- Behavioral peer lookup using scaled numeric and one-hot categorical features, with optional historical outcomes.
- Input feature-distribution drift monitoring using PSI, with configurable warning/critical thresholds and missingness tracking.
- Delayed-label performance monitoring by prediction cohort: ROC-AUC, PR-AUC, Brier score, precision, recall, F1, churn prevalence, and prediction rate. The earliest-versus-latest labeled cohort comparison flags configurable metric deterioration heuristics only when both endpoint periods meet a 30-row minimum.
- Optional Slack incoming-webhook notifications for newly raised or reactivated alerts, backed by a SQLite outbox with retryable failed deliveries. Configure `SLACK_WEBHOOK_URL`; without it, events remain pending and monitoring continues normally. The notification payload contains alert metadata only, not customer records.
- SQLite persistence for monitoring snapshots and a deduplicated alert lifecycle: feature-level drift alerts and delayed-performance deterioration alerts have warning/critical severity, occurrence counts, first/last-seen timestamps, and automatic resolution when the next run of the same monitor type no longer reports the condition. API endpoints expose run and alert history.
- Streamlit dashboard for overall and subgroup probability calibration (contract type and fixed product-usage bands), temporal and unseen-customer reliability curves, active/resolved alert center, monitoring run history, delayed-label performance trends and endpoint-cohort deterioration signals, and latest feature-drift details.
- Request validation, unit tests, Docker, and GitHub Actions CI.

## Per-customer intelligence report

A probability alone is not a sufficient business deliverable. The intended output includes an automatically generated report for each customer, highlighting the most relevant and informative features behind that customer's estimate and translating them into a concise behavioral context.

A useful report should answer:

- **What is the estimated risk?** Show the probability and an appropriately calibrated/validated risk band.
- **Why did the model estimate this?** Surface the strongest customer-level feature contributions, their direction, the observed values, and an understandable description.
- **What does it mean in context?** Explain the combination of signals without presenting predictive associations as causal explanations or claiming to know customer intent.
- **What should the business consider?** Suggest review questions or possible next steps for customer success, with human judgment retained.

For healthy customers, the report should also make positive signals visible and support ongoing adoption and relationship-strengthening actions—not only flag customers who may churn.

The current prototype generates per-customer reports and feature contributions. Longitudinal trajectory, nearest-peer comparison, and structured qualitative-context utilities are also implemented as reusable modules. The synthetic training dataset contains stable customer IDs and repeated monthly snapshots. The trajectory utility remains a separate component that consumes dated risk-probability snapshots; it is not automatically computed as part of training. A complete operational workflow still needs persistent customer history, cohort governance, validated thresholds, and integration with the organization's intervention-outcome measurement process. The reference implementation keeps qualitative records separate from model features unless a separately documented feature-engineering decision promotes selected structured signals into training.

## Current prototype vs. target capability

The baseline includes population-level behavioral prediction, customer-level explanations, reusable trajectory and peer-comparison utilities, and a structured qualitative-context section for reports. It does not claim to reproduce any proprietary workflow, transcript classifier, or retention measurement process.

## Architecture

See [Architecture and design decisions](docs/architecture.md) for the detailed flow, monitoring boundaries, and deployment limitations. For interview preparation, see the [Technical interview guide](docs/interview-guide.md).

```text
Historical behavioral patterns -> Feature preparation -> Temporal train/validation/test
                                                        |
                                                     LightGBM
                                                        |
                                            Customer churn-risk estimate
                                                        |
                                      Customer-risk trajectory and customer context
                                                        |
                                      Human-reviewed customer-success actions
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

Training writes `artifacts/churn_model.joblib` and `artifacts/metrics.json`, and creates a local MLflow run. Start the experiment UI with `mlflow ui`. The dashboard also reads `artifacts/metrics.json` to show reliability curves and ECE for temporal and unseen-customer holdouts, plus segment-level ECE/Brier diagnostics for contract type and fixed product-usage bands. Segments below 30 rows are omitted by default; these are diagnostic slices, not fairness or causal conclusions. Generate reproducible drift and delayed-performance monitoring records from the trained model with `PYTHONPATH=src python scripts/run_monitoring_demo.py`; this writes two monitoring runs to `artifacts/monitoring_history.db`. API documentation: http://127.0.0.1:8000/docs. In a second terminal, launch the local monitoring dashboard with `PYTHONPATH=src streamlit run dashboard.py`.

## Evaluation methodology

- Distinct snapshot dates are ordered chronologically: the earliest 60% is training, the next 20% validation, and the latest 20% is held out for final testing. All records sharing a date remain in the same partition.
- The classification threshold is selected using validation F1 only; test metrics are calculated on the later holdout.
- Brier score, equal-width reliability bins, and expected calibration error (ECE) provide initial probability-calibration diagnostics. ECE depends on binning and sample size; these diagnostics do not replace calibration plots, confidence intervals, subgroup analysis, or evaluation on representative real-world data.
- A separate customer-group split is available to keep every customer in exactly one partition. It estimates generalization to unseen customers, a different question from future-period performance for an evolving population. The two split strategies should not be conflated; the group split does not enforce chronological separation.
## API example

POST `/predict` returns a churn probability and illustrative risk band. POST `/report` accepts the customer feature payload plus optional `customer_id` and `context_events`. It returns the estimate, top five signed feature contributions, a structured qualitative-context summary, and a business-readable Markdown report. Context events are kept separate from the model input and do not alter the probability. POST `/trajectory` accepts a customer ID and dated churn-probability snapshots, then summarizes whether estimated risk is increasing, stable, or decreasing. POST `/monitoring/feature-drift` accepts non-empty `reference_rows` and `current_rows`, calculates PSI/missingness, and persists the result automatically. POST `/monitoring/performance` accepts `prediction_rows` with prediction dates, probabilities, and observed binary outcomes, calculates delayed-label metrics plus an earliest-versus-latest cohort comparison, and persists the result automatically. The comparison requires at least 30 labeled rows in each endpoint period and uses review heuristics (ROC-AUC drop >= 0.05, Brier increase >= 0.02, F1 drop >= 0.05), not statistical significance tests. POST `/monitoring/runs` remains available to store an already-computed result; GET `/monitoring/runs` retrieves recent records, optionally filtered by monitor type. GET `/monitoring/alerts` retrieves active or resolved alert records; repeated conditions update one alert record rather than creating a new alert on every run. An alert is resolved when a subsequent run of that monitor type no longer reports the condition. Newly raised or reactivated alerts create one outbox event; repeated detections do not send repeated Slack messages. Set `SLACK_WEBHOOK_URL` to a Slack incoming-webhook URL to enable delivery. Failed deliveries remain pending for retry on a later monitoring run; without the variable, monitoring is unaffected and events remain pending.

Example request body:

```json
{
  "tenure_months": 8, "monthly_fee": 220.0, "support_tickets_90d": 3,
  "late_payments_6m": 2, "product_usage": 0.28,
  "contract_type": "monthly", "auto_pay": 0
}
```

Risk bands are illustrative defaults, not business-approved intervention thresholds.

## Roadmap

- [x] Longitudinal synthetic subscription snapshots with stable customer IDs, forward 90-day churn labels, and date-disjoint temporal splits.
- [x] Validation-only threshold selection and future-window evaluation.
- [x] LightGBM baseline and MLflow tracking.
- [x] FastAPI, tests, Docker, and CI.
- [x] Per-customer report with LightGBM TreeSHAP contributions, observed values, and business-readable context.
- [x] Longitudinal risk trajectory utility (increasing / stable / decreasing); persistence and orchestration remain future work.
- [x] Nearest behavioral peers using scaled numeric and categorical features; cohort validation and business interpretation remain future work.
- [ ] Customer-health states and proactive playbooks for both at-risk and healthy customers.
- [ ] Optional, validated feature engineering from structured meeting signals with point-in-time leakage controls.
- [x] Initial input data-drift monitoring using PSI and missingness rates.
- [x] Delayed performance monitoring using matured ground-truth outcomes, grouped by prediction month, with heuristic earliest-versus-latest cohort deterioration signals (not a concept-drift proof).
- [x] Local SQLite persistence, API endpoints for monitoring history, and deduplicated alert lifecycle with severity, occurrence counts, and automatic resolution.
- [x] Streamlit dashboard with temporal and unseen-customer reliability curves, ECE, subgroup calibration diagnostics by contract type and product-usage band, monitoring history, performance trends, and latest drift details.
- [x] Reproducible synthetic monitoring demo that calculates and persists feature drift and delayed-label performance from a trained model.
- [ ] Automated scheduling/data ingestion, operational alerting, and production-grade shared persistence.
- [x] Initial probability-calibration diagnostics (Brier score, reliability bins, and ECE); a full calibration study and business-value intervention policy remain future work.
- [ ] Airflow, and production-grade operational dashboard.

## Responsible use

Educational reference implementation, not a production-ready customer decision system. The local monitoring API and SQLite store are an educational prototype and are not authenticated or designed for concurrent multi-instance production use. Operational use requires authentication, authorization, managed persistence, observability, privacy/security review, governance, monitoring, and human oversight for consequential customer actions. Avoid treating a risk score as a statement of customer intent or using it as the sole basis for customer treatment.
