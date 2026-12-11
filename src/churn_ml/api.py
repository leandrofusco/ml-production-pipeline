"""HTTP inference, customer-report, and monitoring API."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_ml.context import summarize_customer_context
from churn_ml.explain import explain_customer
from churn_ml.features import prepare_features
from churn_ml.monitoring_service import (
    run_and_store_delayed_performance,
    run_and_store_feature_drift,
)
from churn_ml.monitoring_store import (
    load_monitoring_alerts,
    load_monitoring_runs,
    save_monitoring_run,
)
from churn_ml.report import build_customer_report
from churn_ml.trajectory import summarize_risk_trajectory


MODEL_PATH = Path(os.getenv("CHURN_MODEL_PATH", "artifacts/churn_model.joblib"))
app = FastAPI(
    title="Customer Health & Churn Intelligence API",
    version="0.2.0",
)


class PredictionRequest(BaseModel):
    tenure_months: int = Field(ge=0, le=120)
    monthly_fee: float = Field(gt=0, le=10000)
    support_tickets_90d: int = Field(ge=0, le=100)
    late_payments_6m: int = Field(ge=0, le=100)
    product_usage: float = Field(ge=0, le=1)
    contract_type: str = Field(pattern="^(monthly|annual)$")
    auto_pay: int = Field(ge=0, le=1)


class CustomerContextEvent(BaseModel):
    event_date: str
    source: str
    product_area: str
    topic: str
    summary: str
    resolution_status: str
    follow_up_required: bool | None = None


class ReportRequest(PredictionRequest):
    customer_id: str = "Not provided"
    context_events: list[CustomerContextEvent] = Field(default_factory=list)


class FeatureDriftRequest(BaseModel):
    reference_rows: list[dict] = Field(min_length=1)
    current_rows: list[dict] = Field(min_length=1)


class DelayedPerformanceRequest(BaseModel):
    prediction_rows: list[dict] = Field(min_length=1)
    threshold: float = Field(default=0.5, ge=0, le=1)
    period: str = "M"


class MonitoringRunRequest(BaseModel):
    monitor_type: Literal["feature_drift", "delayed_performance"]
    result: dict


class RiskSnapshot(BaseModel):
    snapshot_date: str
    churn_probability: float = Field(ge=0, le=1)


class TrajectoryRequest(BaseModel):
    customer_id: str
    snapshots: list[RiskSnapshot] = Field(min_length=1)


def _load_model():
    """Load the trained model artifact or return a service-unavailable error."""
    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found. Train the model first.",
        )
    return joblib.load(MODEL_PATH)


def _predict_features(request: PredictionRequest):
    features = prepare_features(pd.DataFrame([request.model_dump()]))
    model = _load_model()
    probability = float(model.predict_proba(features)[0, 1])
    return model, features, probability


def _risk_band(probability: float) -> str:
    """Return the prototype's illustrative risk band."""
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


@app.get("/health")
def health():
    # This checks artifact availability, not whether a model is held in memory.
    return {"status": "ok", "model_available": MODEL_PATH.is_file()}


@app.post("/predict")
def predict(request: PredictionRequest):
    _, _, probability = _predict_features(request)
    return {
        "churn_probability": probability,
        "risk_band": _risk_band(probability),
    }


@app.post("/report")
def customer_report(request: ReportRequest):
    model, features, probability = _predict_features(request)
    explanations = explain_customer(model, features, top_n=5)
    context = summarize_customer_context(
        [event.model_dump() for event in request.context_events]
    )
    report = build_customer_report(
        probability,
        explanations,
        customer_id=request.customer_id,
        context_summary=context,
    )
    return {
        "customer_id": request.customer_id,
        "qualitative_context": context,
        "churn_probability": probability,
        "risk_band": _risk_band(probability),
        "feature_contributions": explanations,
        "report_markdown": report,
    }


@app.post("/trajectory")
def customer_trajectory(request: TrajectoryRequest):
    history = pd.DataFrame(
        [
            {"customer_id": request.customer_id, **snapshot.model_dump()}
            for snapshot in request.snapshots
        ]
    )
    try:
        return summarize_risk_trajectory(history)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/monitoring/feature-drift")
def calculate_and_record_feature_drift(request: FeatureDriftRequest):
    try:
        return run_and_store_feature_drift(
            request.reference_rows,
            request.current_rows,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/monitoring/performance")
def calculate_and_record_performance(request: DelayedPerformanceRequest):
    try:
        return run_and_store_delayed_performance(
            request.prediction_rows,
            threshold=request.threshold,
            period=request.period,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/monitoring/runs")
def record_monitoring_run(request: MonitoringRunRequest):
    try:
        run_id = save_monitoring_run(request.monitor_type, request.result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"id": run_id, "status": "recorded"}


@app.get("/monitoring/runs")
def monitoring_history(
    monitor_type: Literal["feature_drift", "delayed_performance"] | None = None,
    limit: int = 100,
):
    try:
        return {
            "runs": load_monitoring_runs(
                monitor_type=monitor_type,
                limit=limit,
            )
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc



@app.get("/monitoring/alerts")
def monitoring_alerts(
    status: Literal["active", "resolved"] | None = None,
    limit: int = 100,
):
    try:
        return {"alerts": load_monitoring_alerts(status=status, limit=limit)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
