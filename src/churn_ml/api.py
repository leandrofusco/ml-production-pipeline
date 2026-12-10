"""Minimal HTTP inference API for the trained model."""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from churn_ml.features import prepare_features

MODEL_PATH = Path(os.getenv("CHURN_MODEL_PATH", "artifacts/churn_model.joblib"))
app = FastAPI(title="Churn Prediction API", version="0.1.0")


class PredictionRequest(BaseModel):
    tenure_months: int = Field(ge=0, le=120)
    monthly_fee: float = Field(gt=0, le=10000)
    support_tickets_90d: int = Field(ge=0, le=100)
    late_payments_6m: int = Field(ge=0, le=100)
    product_usage: float = Field(ge=0, le=1)
    contract_type: str = Field(pattern="^(monthly|annual)$")
    auto_pay: int = Field(ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict(request: PredictionRequest):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found. Train the model first.")
    model = joblib.load(MODEL_PATH)
    payload = pd.DataFrame([request.model_dump()])
    features = prepare_features(payload)
    probability = float(model.predict_proba(features)[0, 1])
    return {"churn_probability": probability, "risk_band": "high" if probability >= 0.7 else "medium" if probability >= 0.4 else "low"}
