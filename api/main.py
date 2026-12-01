"""
Production FastAPI service for Customer Churn & Revenue-at-Risk Engine.
Endpoints:
- GET  /health: System status, loaded model metadata, and calibrated threshold
- POST /predict: Batch & single scoring with churn probability and revenue-at-risk
- POST /explain: Individual customer SHAP contribution breakdown and business reasons
- POST /threshold-simulation: Dynamic profit curve optimization for custom cost parameters
"""

import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure repository root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.explain import ChurnExplainer  # noqa: E402

load_dotenv()


def resolve_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


# Load configuration
CONFIG_PATH = resolve_path(os.getenv("CONFIG_PATH", "config.yaml"))
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

# Startup artifacts cache
ARTIFACTS: Dict[str, Any] = {}

def get_artifacts():
    if not ARTIFACTS:
        best_model_path = resolve_path(config["paths"]["best_model_path"])
        preprocessor_path = resolve_path(config["paths"]["preprocessor_path"])
        threshold_path = resolve_path(config["paths"]["threshold_config_path"])
        explainer_path = os.path.join(resolve_path(config["paths"]["models_dir"]), "shap_explainer.joblib")

        if not os.path.exists(best_model_path) or not os.path.exists(preprocessor_path):
            raise RuntimeError("Model artifacts not found. Please run training pipeline first.")

        ARTIFACTS["model_bundle"] = joblib.load(best_model_path)
        ARTIFACTS["preprocessor_bundle"] = joblib.load(preprocessor_path)

        if os.path.exists(threshold_path):
            with open(threshold_path, "r") as f:
                ARTIFACTS["threshold_config"] = json.load(f)
        else:
            ARTIFACTS["threshold_config"] = {"optimal_threshold": 0.35, "economic_assumptions": config["business_economics"]}

        if os.path.exists(explainer_path):
            exp_data = joblib.load(explainer_path)
            explainer_inst = ChurnExplainer(
                model=exp_data["model"],
                feature_names=exp_data["feature_names"],
                background_data=exp_data.get("background_sample")
            )
            ARTIFACTS["explainer_bundle"] = {
                "explainer": explainer_inst,
                "global_importance": exp_data.get("global_importance")
            }
        else:
            ARTIFACTS["explainer_bundle"] = None

        ARTIFACTS["start_time"] = datetime.now()

    return ARTIFACTS

@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_artifacts()
    yield


# Initialize FastAPI application
app = FastAPI(
    title=config["api"]["title"],
    version=config["api"]["version"],
    description="Enterprise Machine Learning service for Customer Churn Prediction, Financial ROI Optimization, and SHAP Explainability.",
    lifespan=lifespan,
)

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials="*" not in cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- Request & Response Schemas -----------------

class CustomerInput(BaseModel):
    customer_id: str = Field("CUST-99999", description="Unique identifier")
    contract_type: str = Field("Month-to-month", description="Month-to-month, One year, Two year")
    payment_method: str = Field("Electronic check", description="Electronic check, Mailed check, Bank transfer, Credit card")
    paperless_billing: str = Field("Yes", description="Yes or No")
    partner: str = Field("No", description="Yes or No")
    dependents: str = Field("No", description="Yes or No")
    internet_service: str = Field("Fiber optic", description="DSL, Fiber optic, No")
    tech_support: str = Field("No", description="Yes, No, No internet service")
    tenure_months: float = Field(4.0, ge=0.0, description="Customer tenure in months")
    monthly_charges: float = Field(85.0, ge=0.0, description="Latest monthly billed amount")
    total_spend: float = Field(340.0, ge=0.0, description="Cumulative lifetime spend")
    rolling_spend_3m_avg: float = Field(82.0, ge=0.0, description="Rolling 3-month average monthly spend")
    spend_velocity_3m: float = Field(0.12, description="3-month spend change ratio (current - lag3m) / lag3m")
    late_payment_count_6m: float = Field(1.0, ge=0.0, description="Count of late payments in past 6 cycles")
    tickets_last_30d: float = Field(2.0, ge=0.0, description="Support tickets logged in last 30 days")
    tickets_last_90d: float = Field(3.0, ge=0.0, description="Support tickets logged in last 90 days")
    avg_resolution_hours_90d: float = Field(36.0, ge=0.0, description="Average ticket resolution time in hours")
    billing_tickets_ratio: float = Field(0.67, ge=0.0, le=1.0, description="Ratio of billing disputes to all 90d tickets")
    charge_to_spend_ratio: float = Field(0.25, ge=0.0, description="Latest monthly charge / total spend")

class BatchPredictionRequest(BaseModel):
    customers: List[CustomerInput]
    threshold: Optional[float] = Field(None, ge=0.01, le=0.99, description="Optional custom decision threshold override")
    customer_ltv: Optional[float] = Field(None, ge=0.0, description="Custom LTV for revenue-at-risk evaluation")

class PredictionResult(BaseModel):
    customer_id: str
    churn_probability: float
    predicted_churn: int
    operating_threshold: float
    revenue_at_risk: float
    intervention_recommended: bool
    risk_tier: str

class BatchPredictionResponse(BaseModel):
    total_records: int
    predicted_churners: int
    total_revenue_at_risk: float
    operating_threshold: float
    predictions: List[PredictionResult]

class ShapDriver(BaseModel):
    feature: str
    shap_value: float
    direction: str

class ExplanationResponse(BaseModel):
    customer_id: str
    churn_probability: float
    predicted_churn: int
    operating_threshold: float
    top_drivers: List[ShapDriver]
    risk_narratives: List[str]

class SimulationRequest(BaseModel):
    avg_customer_ltv: float = Field(1200.0, ge=10.0)
    retention_offer_cost: float = Field(150.0, ge=1.0)
    retention_success_rate: float = Field(0.35, ge=0.01, le=1.0)

class SimulationPoint(BaseModel):
    threshold: float
    precision: float
    recall: float
    f1: float
    targeted_customers: int
    total_campaign_cost: float
    net_revenue_saved: float
    roi_percent: float

class SimulationResponse(BaseModel):
    optimal_threshold: float
    max_net_revenue_saved: float
    optimal_point: SimulationPoint
    curve_sample: List[SimulationPoint]

# ----------------- API Endpoints -----------------

@app.get("/health", tags=["Monitoring"])
def health_check():
    arts = get_artifacts()
    uptime_seconds = (datetime.now() - arts["start_time"]).total_seconds()
    opt_t = arts["threshold_config"].get("optimal_threshold", 0.35)
    return {
        "status": "healthy",
        "service": config["project"]["name"],
        "version": config["project"]["version"],
        "model_name": arts["model_bundle"]["model_name"],
        "validation_pr_auc": arts["model_bundle"]["val_metrics"]["pr_auc"],
        "optimal_threshold": opt_t,
        "database_configured": bool(os.getenv("DATABASE_URL") or os.getenv("POSTGRES_HOST")),
        "uptime_seconds": round(uptime_seconds, 1)
    }

@app.post("/predict", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_churn(request: BatchPredictionRequest):
    arts = get_artifacts()
    model = arts["model_bundle"]["model"]
    preprocessor = arts["preprocessor_bundle"]["preprocessor"]
    cat_cols = arts["preprocessor_bundle"]["categorical_cols"]
    num_cols = arts["preprocessor_bundle"]["numerical_cols"]

    # Threshold & LTV fallback
    default_threshold = arts["threshold_config"].get("optimal_threshold", 0.35)
    threshold = request.threshold if request.threshold is not None else default_threshold
    default_ltv = config["business_economics"]["avg_customer_ltv"]
    ltv = request.customer_ltv if request.customer_ltv is not None else default_ltv

    records = [c.model_dump() for c in request.customers]
    df_raw = pd.DataFrame(records)

    # Transform using preprocessor
    X_trans = preprocessor.transform(df_raw[cat_cols + num_cols])
    probs = model.predict_proba(X_trans)[:, 1]

    predictions = []
    total_at_risk = 0.0
    churn_count = 0

    for i, row in enumerate(records):
        prob = float(probs[i])
        is_churn = int(prob >= threshold)
        rev_risk = round(prob * ltv, 2)

        if is_churn:
            churn_count += 1
            total_at_risk += rev_risk

        tier = "Critical" if prob >= 0.70 else ("High" if prob >= threshold else ("Medium" if prob >= 0.20 else "Low"))

        predictions.append(PredictionResult(
            customer_id=row["customer_id"],
            churn_probability=round(prob, 4),
            predicted_churn=is_churn,
            operating_threshold=threshold,
            revenue_at_risk=rev_risk,
            intervention_recommended=bool(is_churn),
            risk_tier=tier
        ))

    return BatchPredictionResponse(
        total_records=len(records),
        predicted_churners=churn_count,
        total_revenue_at_risk=round(total_at_risk, 2),
        operating_threshold=threshold,
        predictions=predictions
    )

@app.post("/explain", response_model=ExplanationResponse, tags=["Explainability"])
def explain_customer(customer: CustomerInput, threshold: Optional[float] = None):
    arts = get_artifacts()
    explainer_bundle = arts.get("explainer_bundle")
    if not explainer_bundle:
        raise HTTPException(status_code=500, detail="SHAP Explainer bundle not loaded.")

    preprocessor = arts["preprocessor_bundle"]["preprocessor"]
    cat_cols = arts["preprocessor_bundle"]["categorical_cols"]
    num_cols = arts["preprocessor_bundle"]["numerical_cols"]
    explainer = explainer_bundle["explainer"]

    default_threshold = arts["threshold_config"].get("optimal_threshold", 0.35)
    active_threshold = threshold if threshold is not None else default_threshold

    raw_dict = customer.model_dump()
    df_single = pd.DataFrame([raw_dict])
    X_trans = preprocessor.transform(df_single[cat_cols + num_cols])

    explanation = explainer.explain_single_customer(X_trans, raw_dict, top_n_reasons=5)
    prob = explanation["churn_probability"]

    return ExplanationResponse(
        customer_id=customer.customer_id,
        churn_probability=prob,
        predicted_churn=int(prob >= active_threshold),
        operating_threshold=active_threshold,
        top_drivers=[ShapDriver(**d) for d in explanation["top_drivers"]],
        risk_narratives=explanation["risk_narratives"]
    )

@app.post("/threshold-simulation", response_model=SimulationResponse, tags=["Economics"])
def simulate_threshold(params: SimulationRequest):
    from src.evaluate import optimize_threshold

    arts = get_artifacts()
    model = arts["model_bundle"]["model"]
    feature_cols = arts["model_bundle"]["feature_names"]

    test_path = resolve_path(config["paths"]["processed_test_parquet"])
    if not os.path.exists(test_path):
        raise HTTPException(status_code=404, detail="Test parquet not found.")

    test_df = pd.read_parquet(test_path)
    X_test = test_df[feature_cols].values
    y_test = test_df[config["features"]["target_column"]].values
    y_prob = model.predict_proba(X_test)[:, 1]

    optimal_t, curve_df, best_pt = optimize_threshold(
        y_test, y_prob,
        ltv=params.avg_customer_ltv,
        offer_cost=params.retention_offer_cost,
        success_rate=params.retention_success_rate
    )

    # Sample 15 points along the curve for client graphing
    sample_steps = np.linspace(0, len(curve_df) - 1, 15, dtype=int)
    sample_records = [
        SimulationPoint(**curve_df.iloc[i].to_dict()) for i in sample_steps
    ]

    opt_point = SimulationPoint(**best_pt)

    return SimulationResponse(
        optimal_threshold=optimal_t,
        max_net_revenue_saved=float(best_pt["net_revenue_saved"]),
        optimal_point=opt_point,
        curve_sample=sample_records
    )

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("api.main:app", host=host, port=port, reload=True)
