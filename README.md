# ML Production Pipeline

A production-oriented reference project for a customer churn prediction workflow, emphasizing reproducibility, reliable validation, explainability, and operational readiness.

## Problem framing

Customer churn prediction is useful only when predictions arrive early enough to support retention actions. This project uses churn as the motivating use case and documents the main engineering and modeling concerns.

## Design principles

- **Time-aware validation:** split data by time to reduce temporal leakage.
- **Leakage control:** define feature availability relative to the prediction date.
- **Reproducibility:** track experiments, parameters, metrics, and model artifacts.
- **Explainability:** inspect global feature importance and local explanations where implemented.
- **Operational readiness:** separate training from inference and design for repeatable deployments.
- **Monitoring:** consider data quality, feature drift, prediction behavior, and delayed model performance.

## Intended lifecycle

```text
Raw data
   |
   v
Data validation and feature engineering
   |
   v
Time-based train / validation split
   |
   v
Model training and evaluation
   +----> Experiment tracking (MLflow)
   |
   v
Model artifact
   +----> Batch inference
   +----> API inference (FastAPI)
   |
   v
Monitoring and feedback
```

## Technology choices

| Component | Technology | Rationale |
|---|---|---|
| Feature engineering | Polars | Efficient tabular transformations |
| Model | LightGBM | Strong performance on tabular data |
| Experiment tracking | MLflow | Reproducibility and artifact tracking |
| API layer | FastAPI | Typed HTTP inference interface |
| Packaging | Docker | Consistent runtime environment |

> The table documents the intended architecture and technology choices. Consult the source code to distinguish implemented components from design-level components.

## Repository structure

The repository is evolving. The current source files and diagrams are the source of truth for implementation details.

## Validation checklist

Before using a model operationally, evaluate:

- Temporal split strategy and leakage risks.
- Precision, recall, F1, ROC-AUC and PR-AUC, as appropriate to class imbalance.
- Calibration and decision thresholds based on business costs.
- Stability across time periods and relevant customer segments.
- Inference latency, failure handling, and input schema validation.
- Data quality, drift, and delayed performance monitoring.

## Running locally

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The exact execution commands depend on the available scripts and data files in the repository. Do not commit datasets, credentials, model secrets, or private customer information.

## Next engineering steps

1. Add a small, documented sample dataset or a synthetic-data generator.
2. Separate reusable code into source modules for features, training, inference, and monitoring.
3. Add unit tests for feature transformations and API schemas.
4. Add a reproducible training entry point and MLflow configuration.
5. Add a Dockerfile and CI checks once the application entry points are established.