# Architecture and design decisions

## Scope

This repository is a privacy-safe reference implementation of a customer churn and health workflow. All generated records are synthetic. It demonstrates engineering patterns and model-monitoring mechanics; it does not reproduce any employer's production system or claim production readiness.

## End-to-end flow

```mermaid
flowchart TD
    A[Synthetic historical snapshots] --> B[Schema and feature preparation]
    B --> C[Chronological train / validation / test split]
    C --> D[LightGBM training]
    D --> E[Validation-only threshold selection]
    E --> F[Future-window evaluation]
    D --> G[Serialized model artifact]
    G --> H[FastAPI inference]
    H --> I[Customer probability and risk band]
    H --> J[TreeSHAP explanation]
    J --> K[Customer report]
    L[Reference and current feature batches] --> M[PSI and missingness checks]
    N[Predictions with matured outcomes] --> O[Delayed-label metrics]
    M --> P[Monitoring service]
    O --> P
    P --> Q[SQLite monitoring history]
    Q --> R[Streamlit dashboard]
```

## Model development

- The synthetic generator creates repeated monthly snapshots for stable customer IDs. The target marks whether a simulated churn event occurs within 90 days after the snapshot. Snapshots after a churn event and snapshots without a fully matured outcome window are excluded. Records are ordered by distinct snapshot date and split into chronological 60% training, 20% validation, and 20% test windows; records sharing a date stay together. Customers may appear in more than one temporal partition, which evaluates future predictions for an evolving observed customer population rather than generalization to entirely unseen customers.
- Training now fits and evaluates two independent models: one with chronological windows for future-period performance, and one with customer-group partitions for unseen-customer generalization. Each model selects its own F1 threshold on its validation partition and reports metrics only on its corresponding test partition. The serialized inference artifact is the temporal model; the group model is an evaluation comparator, not the deployed artifact.
## Two distinct monitoring questions

### Input data drift

The feature monitor compares reference and current feature distributions using PSI. Numeric features use bins defined from reference quantiles; categorical features compare category frequencies. Missingness rates are reported separately.

The default warning (0.10) and critical (0.25) thresholds are operational heuristics, not universal significance thresholds. PSI is a distribution-shift signal, not evidence that predictive quality has degraded. Feature-level warning/critical states are converted into persistent alerts.

### Delayed-label performance

Performance monitoring joins predictions to observed binary churn outcomes once labels are available. Unlabeled records are excluded and counted. Metrics are grouped by prediction date, so recently scored cohorts may be incomplete until the outcome window matures.

ROC-AUC and PR-AUC are unavailable for a period containing only one outcome class. They are represented as null rather than zero.\n\nThe delayed-performance result also compares the earliest and latest labeled prediction cohorts. It reports absolute metric deltas for ROC-AUC, Brier score, and F1, and flags a review signal when configured heuristic thresholds are crossed (ROC-AUC decrease of at least 0.05, Brier increase of at least 0.02, or F1 decrease of at least 0.05). Both endpoint cohorts must contain at least 30 labeled rows; otherwise the comparison is marked insufficient. These defaults are operational triage rules, not statistical tests or universal limits.\n\n### Interpreting the signals together\n\n- **Feature PSI elevated, performance stable:** input distributions changed, but the available labeled evaluation has not shown the configured performance deterioration. Continue investigation; stable aggregate metrics do not prove the model is unaffected.\n- **Feature PSI stable, performance deteriorated:** investigate changes in the relationship between inputs and outcomes, but also data quality, label maturity, seasonality, population mix, threshold policy, and churn-definition changes.\n- **Both elevated:** there is evidence of input-distribution change and a separate performance deterioration signal; neither result alone establishes the cause.\n- **Insufficient labels:** performance change cannot be assessed reliably by this prototype.\n\nA performance decline can be consistent with concept drift (a change in the relationship between features and outcome), but this implementation does not statistically identify or prove concept drift. It deliberately labels the result as a performance-change signal. A review-required comparison becomes a persistent delayed-performance alert: one breached metric is warning severity; two or more breached metrics are critical severity. This severity mapping is a simple operational convention, not a calibrated risk score.

## Alert lifecycle\n\nThe SQLite store maintains one alert record per stable alert key. Repeated detections update the same record and increment its occurrence count rather than creating duplicate alert rows. The record retains first-seen and last-seen timestamps, last run ID, severity, and active/resolved status. A subsequent run of the same monitor type that no longer reports the condition resolves the active alert. A later recurrence reactivates the record and starts a new occurrence count while retaining its original first-seen timestamp. The API exposes `/monitoring/alerts`; the dashboard shows active alerts and resolved history. New alert transitions (first raise or reactivation) are written to a SQLite notification outbox. The optional Slack dispatcher sends one message per transition using `SLACK_WEBHOOK_URL`; repeated detections while an alert remains active do not enqueue additional messages. Failed deliveries remain pending with an attempt count and are retried on a later monitoring run. The webhook URL is read from the environment and is never stored in the database. Payloads contain alert metadata only, not customer-level records. Without a configured webhook, events remain pending and the monitoring workflow continues. This prototype does not implement ownership, acknowledgements, escalation policies, or scheduled retries independent of monitoring runs.\n\n## Synthetic-data and longitudinal limitations

The synthetic training generator creates a customer-level panel with stable IDs and monthly snapshots. Its binary target represents a simulated churn event within the next 90 days. A snapshot is retained only when its outcome window is fully observable, and observations at or after the customer's churn event are removed. This is a simplified synthetic label-maturity and censoring policy; real data would require explicit event definitions, competing-risk decisions, and point-in-time feature governance. The temporal split permits customer overlap across partitions, so its estimate is about future periods for a population that can include previously observed customers. A separate customer-group holdout would be needed to estimate performance on entirely unseen customers.

## Information boundaries in customer reporting

The report distinguishes:
1. **Predictive features:** variables passed to the model and used to calculate the probability.
2. **Complementary relationship context:** structured event summaries displayed separately; they do not change the model score.
3. **Observed outcomes:** matured churn labels used for retrospective performance measurement.

This prevents qualitative context from being misrepresented as a model feature or a causal explanation.

## Persistence and deployment boundary

SQLite is used to make local demonstrations reproducible. The API endpoints and Streamlit dashboard share the local monitoring history file. This setup is not suitable for multi-instance deployment, concurrent high-volume writes, or untrusted public access without additional controls.

Before production use, add authentication and authorization, managed transactional storage, data-retention controls, schema/version governance, scheduled ingestion, alert routing, observability, and operational ownership.


## Subgroup probability calibration

Training computes diagnostic calibration summaries on each held-out test partition for contract type and fixed product-usage bands (low < 0.33, medium 0.33–0.67, high >= 0.67). Each reported segment includes sample count, churn prevalence, Brier score, ECE, and reliability bins. Segments below 30 rows are omitted by default. The dashboard exposes segment tables and a selected-segment reliability curve. These slices can reveal aggregate differences worth investigating, but they are not a fairness assessment, causal analysis, or proof of statistically significant differences; small samples and subgroup uncertainty must be considered.
