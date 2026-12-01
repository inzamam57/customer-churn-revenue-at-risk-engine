"""
Comprehensive automated unit and regression test suite (PostgreSQL Backend).
Covers:
1. PostgreSQL connection, credentials, and schema verification.
2. Feature pipeline transformation, non-leakage, and shape validation.
3. Financial ROI calculation and threshold optimization arithmetic.
4. FastAPI endpoint contract responses: /health, /predict, /explain, /threshold-simulation.
"""

import pytest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.db import (
    get_connection_url,
    get_db_config,
    init_schema,
    test_connection as check_postgres_connection,
)
from src.features import load_preprocessor
from src.evaluate import compute_financial_outcomes, optimize_threshold
from api.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture(scope="module")
def sample_customer_dict():
    return {
        "customer_id": "CUST-TEST-001",
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "partner": "No",
        "dependents": "No",
        "internet_service": "Fiber optic",
        "tech_support": "No",
        "tenure_months": 3.0,
        "monthly_charges": 89.5,
        "total_spend": 268.5,
        "rolling_spend_3m_avg": 85.0,
        "spend_velocity_3m": 0.15,
        "late_payment_count_6m": 1.0,
        "tickets_last_30d": 2.0,
        "tickets_last_90d": 4.0,
        "avg_resolution_hours_90d": 42.0,
        "billing_tickets_ratio": 0.50,
        "charge_to_spend_ratio": 0.33
    }

# ----------------- 1. PostgreSQL Database & Connection Tests -----------------

def test_postgres_credentials_and_connection_handling():
    """Verify PostgreSQL credentials resolve from environment and connection status is handled properly."""
    c = get_db_config()
    assert c["host"] is not None
    assert c["port"] == 5432
    assert c["database"] is not None
    assert c["user"] is not None
    
    is_alive, err = check_postgres_connection()
    if is_alive:
        # If PostgreSQL container or server is active, test schema init
        assert init_schema() is True
    else:
        # If offline, ensure error message is informative and properly surfaced
        assert isinstance(err, str) and len(err) > 0


def test_database_url_parsing_with_sslmode(monkeypatch):
    """Verify DATABASE_URL parsing for Neon/Supabase cloud PostgreSQL strings."""
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgres://cloud_user:s3cr3t@ep-cool-host.us-east-2.aws.neon.tech:5432/prod_churn?sslmode=require",
    )
    cfg = get_db_config()
    assert cfg["host"] == "ep-cool-host.us-east-2.aws.neon.tech"
    assert cfg["port"] == 5432
    assert cfg["database"] == "prod_churn"
    assert cfg["user"] == "cloud_user"
    assert cfg["sslmode"] == "require"
    url = get_connection_url(for_sqlalchemy=True)
    assert url.startswith("postgresql+psycopg://cloud_user:")
    assert "sslmode=require" in url

# ----------------- 2. Leakage & Feature Pipeline Tests -----------------

def test_feature_pipeline_no_target_leakage():
    """Verify that fitted preprocessor does not include target or ID columns."""
    preproc_dict = load_preprocessor("models/preprocessor.joblib")
    feature_names = preproc_dict["feature_names"]
    
    assert "is_churn" not in feature_names, "Target column leaked into feature matrix!"
    assert "customer_id" not in feature_names, "Customer ID leaked into feature matrix!"
    assert len(feature_names) >= 15, "Expected at least 15 encoded features."

def test_preprocessor_transformation_invariance(sample_customer_dict):
    """Verify that transforming unseen inference data produces valid numerical output without NaNs."""
    preproc_dict = load_preprocessor("models/preprocessor.joblib")
    preprocessor = preproc_dict["preprocessor"]
    cat_cols = preproc_dict["categorical_cols"]
    num_cols = preproc_dict["numerical_cols"]
    
    df = pd.DataFrame([sample_customer_dict])
    transformed = preprocessor.transform(df[cat_cols + num_cols])
    
    assert transformed.shape[0] == 1
    assert transformed.shape[1] == len(preproc_dict["feature_names"])
    assert not np.isnan(transformed).any(), "Transformed feature vector contains NaN values!"
    assert not np.isinf(transformed).any(), "Transformed feature vector contains infinite values!"

# ----------------- 3. Financial Economics & Threshold Math Tests -----------------

def test_financial_outcomes_arithmetic():
    """Verify mathematical correctness of expected revenue saved."""
    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.1])
    threshold = 0.75  # Targets indices 0 and 1 (both TP)
    
    ltv = 1000.0
    offer_cost = 100.0
    success_rate = 0.50
    
    outcomes = compute_financial_outcomes(y_true, y_prob, threshold, ltv, offer_cost, success_rate)
    
    assert outcomes["tp"] == 2
    assert outcomes["fp"] == 0
    assert outcomes["fn"] == 0
    assert outcomes["tn"] == 2
    
    # Expected gain per TP: (0.50 * 1000) - 100 = 400. Total saved = 2 * 400 = 800.
    assert outcomes["net_revenue_saved"] == 800.0
    assert outcomes["total_campaign_cost"] == 200.0
    assert outcomes["precision"] == 1.0
    assert outcomes["recall"] == 1.0

def test_threshold_optimization_range():
    """Verify optimal threshold search returns values strictly within [0.01, 0.99]."""
    np.random.seed(42)
    y_true = np.random.choice([0, 1], size=200, p=[0.7, 0.3])
    y_prob = np.clip(y_true * 0.6 + np.random.uniform(0, 0.4, size=200), 0.01, 0.99)
    
    opt_t, curve_df, best_pt = optimize_threshold(y_true, y_prob, ltv=1200.0, offer_cost=150.0, success_rate=0.35)
    
    assert 0.01 <= opt_t <= 0.99
    assert not curve_df.empty
    assert "net_revenue_saved" in best_pt

# ----------------- 4. FastAPI Endpoint Tests -----------------

def test_api_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_name" in data
    assert "optimal_threshold" in data
    assert data["optimal_threshold"] > 0

def test_api_predict_endpoint(client, sample_customer_dict):
    payload = {
        "customers": [sample_customer_dict],
        "threshold": 0.40,
        "customer_ltv": 1200.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["total_records"] == 1
    pred = data["predictions"][0]
    assert pred["customer_id"] == "CUST-TEST-001"
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert pred["predicted_churn"] in [0, 1]
    assert pred["revenue_at_risk"] >= 0.0
    assert pred["risk_tier"] in ["Critical", "High", "Medium", "Low"]

def test_api_explain_endpoint(client, sample_customer_dict):
    response = client.post("/explain", json=sample_customer_dict)
    assert response.status_code == 200
    data = response.json()
    
    assert data["customer_id"] == "CUST-TEST-001"
    assert "top_drivers" in data
    assert len(data["top_drivers"]) >= 1
    assert "risk_narratives" in data
    assert len(data["risk_narratives"]) >= 1
    assert isinstance(data["risk_narratives"][0], str)

def test_api_threshold_simulation_endpoint(client):
    payload = {
        "avg_customer_ltv": 1500.0,
        "retention_offer_cost": 120.0,
        "retention_success_rate": 0.40
    }
    response = client.post("/threshold-simulation", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert "optimal_threshold" in data
    assert "max_net_revenue_saved" in data
    assert "curve_sample" in data
    assert len(data["curve_sample"]) > 0
