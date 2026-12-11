# Technical interview guide

Use this document to explain the project accurately in a Senior Data Scientist or ML Engineer interview. The repository uses synthetic data, so describe it as a portfolio reference implementation—not as the production system of an employer.

## 60-second project overview

"I built a privacy-safe customer churn and health reference pipeline using synthetic subscription data. It covers chronological model development with LightGBM, validation-only threshold selection, future-window evaluation, per-customer TreeSHAP explanations, a FastAPI inference layer, and monitoring for both input drift and delayed-label performance. Monitoring results are persisted in SQLite and exposed in a Streamlit dashboard. A key design choice is separating predictive features from complementary qualitative relationship context, so the report can provide business context without implying that the context changed the model probability."

## Likely technical questions

### Why use a chronological split instead of a random split?

Customer churn is time-dependent. A chronological split better approximates the deployment question: train on information available earlier, tune on a later validation period, and evaluate on a still-later holdout. A random split can mix temporal regimes and overstate generalization when behavior or population changes over time.

### Why select the threshold on validation data?

The probability threshold changes precision, recall, and F1. Selecting it on the test set leaks test information into model selection. This project searches a fixed threshold grid on validation data and reports final metrics on the later holdout. The grid and F1 objective are illustrative; a business threshold should reflect contact capacity and the relative cost of missed churn versus unnecessary intervention.

### What is the difference between ROC-AUC, PR-AUC, and Brier score?

- ROC-AUC measures ranking across false-positive and true-positive tradeoffs.
- PR-AUC summarizes the precision-recall curve and is often informative when churn is relatively infrequent.
- Brier score measures squared error of predicted probabilities and therefore reflects probability quality, not just ranking.

No single metric is sufficient. Calibration and decision utility need separate evaluation.

### What does PSI tell you—and what does it not tell you?

PSI flags a change in feature distributions relative to a reference population. It does not establish why the distribution changed, whether the change is harmful, or whether predictive performance declined. That requires matured outcome labels and performance monitoring.

### Why monitor delayed labels by prediction cohort?

The prediction cohort answers how the model performed on customers scored in a given period. Labels can arrive later, so recent cohorts may be incomplete. The monitor excludes unlabeled rows, reports their count, and assigns labeled cases to periods using prediction date.

### Why keep qualitative context separate from model features?

The report can include meeting or relationship context that helps a human understand a customer without silently changing the score. A contextual field should only be called a model feature if it was explicitly engineered, made available at prediction time, and included in training and inference. This separation also helps prevent temporal leakage.

### Why use SQLite and Streamlit?

They provide a lightweight, reproducible local demonstration of persistence and monitoring visualization. They are not presented as a distributed production architecture. A production deployment would need managed persistence, access control, alerting, scheduling, observability, and operational ownership.

## Be ready to discuss limitations

- The synthetic generator creates repeated monthly snapshots for stable customer IDs and a forward 90-day churn label. It excludes snapshots after churn and snapshots whose 90-day outcome window is not fully observed. The chronological split can place the same customer in earlier and later partitions; this estimates future-period performance for an evolving customer population, not performance on entirely unseen customers. A separate group-based holdout would be needed for that question.

- The data-generating process is synthetic and cannot establish real-world model performance.
- The risk bands and PSI thresholds are illustrative.
- F1 threshold selection is not necessarily aligned with retention economics.
- The dashboard displays recorded runs; scheduling and production ingestion are not implemented.
- SQLite is local demonstration storage, not a shared production database.
- SHAP contributions describe model attribution, not causality or customer intent.

## Suggested live demonstration

1. Train the model: `PYTHONPATH=src python -m churn_ml.train`.
2. Generate monitoring records: `PYTHONPATH=src python scripts/run_monitoring_demo.py`.
3. Start the API: `PYTHONPATH=src uvicorn churn_ml.api:app --reload`.
4. Start the dashboard in another terminal: `PYTHONPATH=src streamlit run dashboard.py`.
5. Open the API docs at `http://127.0.0.1:8000/docs` and the Streamlit local URL.

Explain that the monitoring demo uses synthetic labels and is intended to validate the mechanics, not to represent observed customer outcomes.
