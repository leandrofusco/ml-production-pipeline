# ml-production-pipeline
End-to-end production-ready machine learning pipeline with feature engineering, training, deployment and monitoring

# ML Production Pipeline

This project demonstrates how to design, build and deploy a production-ready
machine learning system, focusing on reliability, explainability and business impact.

---

## Business Problem
The goal is to predict customer churn in a regulated environment, where incorrect
predictions have direct operational and financial costs.

---

## Constraints
- Time-dependent data with strong leakage risk
- Highly imbalanced target
- Requirement for explainable and stable models
- Need for monitoring data and model behavior over time

---

## Technical Decisions
- **Polars** for high-performance feature engineering
- **LightGBM** with interpretable constraints
- **Time-based validation** to avoid leakage
- **MLflow** for experiment tracking and reproducibility
- **FastAPI** for real-time inference
- **Docker** for deployment consistency

---

## System Architecture
The system is composed of:
1. Feature engineering pipeline
2. Model training and evaluation
3. Batch and real-time inference
4. Data and performance monitoring

See `/diagrams/architecture.png`.

---

## Results
- Stable performance across time-based validation
- Clear feature importance and local explanations
- Monitoring-ready artifacts for production usage

---

## Trade-offs
- Simpler model chosen over deep learning to ensure explainability
- Slight performance loss accepted in exchange for governance and stability
