"""
Data ingestion, validation, and feature table materialization module (PostgreSQL).
Features:
1. Ingests raw CSVs into PostgreSQL with schema validation.
2. Runs PostgreSQL CTE and window-function feature extraction query (sql/02_feature_engineering.sql).
3. If PostgreSQL is offline during standalone local development, falls back to the exact
   PostgreSQL-equivalent analytical logic and prints connection instructions.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import yaml
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv

from src.db import (
    execute_feature_query,
    init_schema,
    load_dataframes_to_postgres,
    print_connection_instructions,
    test_connection,
)

load_dotenv()

class FeatureSchema(BaseModel):
    customer_id: str
    contract_type: str
    payment_method: str
    paperless_billing: str
    partner: str
    dependents: str
    internet_service: str
    tech_support: str
    tenure_months: float = Field(ge=0)
    monthly_charges: float = Field(ge=0)
    total_spend: float = Field(ge=0)
    rolling_spend_3m_avg: float = Field(ge=0)
    spend_velocity_3m: float
    late_payment_count_6m: float = Field(ge=0)
    tickets_last_30d: float = Field(ge=0)
    tickets_last_90d: float = Field(ge=0)
    avg_resolution_hours_90d: float = Field(ge=0)
    billing_tickets_ratio: float = Field(ge=0, le=1.0)
    charge_to_spend_ratio: float = Field(ge=0)
    is_churn: Optional[int] = Field(None, ge=0, le=1)

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_raw_csv_frames(raw_dir: str):
    cust_path = os.path.join(raw_dir, "customers.csv")
    bill_path = os.path.join(raw_dir, "transactions.csv")
    tck_path = os.path.join(raw_dir, "support_tickets.csv")
    chn_path = os.path.join(raw_dir, "churn_events.csv")
    
    if not os.path.exists(cust_path):
        from src.generate_sample_data import generate_synthetic_dataset, save_raw_csvs
        c_df, b_df, t_df, ch_df = generate_synthetic_dataset()
        save_raw_csvs(c_df, b_df, t_df, ch_df, raw_dir=raw_dir)
        return c_df, b_df, t_df, ch_df
        
    c_df = pd.read_csv(cust_path)
    b_df = pd.read_csv(bill_path) if os.path.exists(bill_path) else pd.DataFrame()
    t_df = pd.read_csv(tck_path) if os.path.exists(tck_path) else pd.DataFrame()
    ch_df = pd.read_csv(chn_path) if os.path.exists(chn_path) else pd.DataFrame()
    return c_df, b_df, t_df, ch_df

def ingest_to_postgres(raw_dir: str, config_path: str = "config.yaml") -> bool:
    """Load raw data into PostgreSQL relational tables."""
    is_alive, err = test_connection(config_path)
    if not is_alive:
        print_connection_instructions(err or "Connection error")
        return False

    init_schema(config_path=config_path)
    c_df, b_df, t_df, ch_df = load_raw_csv_frames(raw_dir)

    print("Ingesting raw data into PostgreSQL tables...")
    load_dataframes_to_postgres(c_df, b_df, t_df, ch_df, config_path=config_path)

    print(f"[OK] Ingested into PostgreSQL: {len(c_df)} customers, {len(b_df)} billing records, {len(t_df)} tickets.")
    return True

def compute_features_analytical_fallback(c_df: pd.DataFrame, b_df: pd.DataFrame, t_df: pd.DataFrame, ch_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes exact PostgreSQL feature engineering logic (matching sql/02_feature_engineering.sql)
    for offline development when PostgreSQL container is not started.
    """
    obs_date = pd.to_datetime("2026-11-01")
    c_df = c_df.copy()
    c_df["signup_date"] = pd.to_datetime(c_df["signup_date"])
    c_df["tenure_months"] = ((obs_date - c_df["signup_date"]).dt.days / 30.4).clip(lower=1.0).round(1)
    
    # Billing aggregates
    if not b_df.empty:
        b_df = b_df.copy()
        b_df["billing_date"] = pd.to_datetime(b_df["billing_date"])
        b_df = b_df[b_df["billing_date"] <= obs_date].sort_values(["customer_id", "billing_date"], ascending=[True, False])
        b_df["rnk"] = b_df.groupby("customer_id").cumcount() + 1
        
        latest_charge = b_df[b_df["rnk"] == 1].set_index("customer_id")["amount_billed"].rename("monthly_charges")
        tot_spend = b_df.groupby("customer_id")["amount_billed"].sum().rename("total_spend")
        rolling_3m = b_df[b_df["rnk"] <= 3].groupby("customer_id")["amount_billed"].mean().rename("rolling_spend_3m_avg")
        lag_3m = b_df[b_df["rnk"] == 4].set_index("customer_id")["amount_billed"].rename("lag_3m_spend")
        late_6m = b_df[(b_df["rnk"] <= 6) & (b_df["payment_status"] == "Late")].groupby("customer_id").size().rename("late_payment_count_6m")
        
        billing_summary = pd.concat([latest_charge, tot_spend, rolling_3m, lag_3m, late_6m], axis=1).reset_index()
    else:
        billing_summary = pd.DataFrame(columns=["customer_id", "monthly_charges", "total_spend", "rolling_spend_3m_avg", "lag_3m_spend", "late_payment_count_6m"])
        
    # Support aggregates
    if not t_df.empty:
        t_df = t_df.copy()
        t_df["created_at"] = pd.to_datetime(t_df["created_at"])
        t_df = t_df[t_df["created_at"] <= obs_date]
        
        t_30 = t_df[t_df["created_at"] >= (obs_date - pd.Timedelta(days=30))].groupby("customer_id").size().rename("tickets_last_30d")
        t_90 = t_df[t_df["created_at"] >= (obs_date - pd.Timedelta(days=90))].groupby("customer_id").size().rename("tickets_last_90d")
        t_bill = t_df[(t_df["created_at"] >= (obs_date - pd.Timedelta(days=90))) & (t_df["category"] == "Billing")].groupby("customer_id").size().rename("billing_tickets_90d")
        t_res = t_df[t_df["created_at"] >= (obs_date - pd.Timedelta(days=90))].groupby("customer_id")["resolution_hours"].mean().rename("avg_resolution_hours_90d")
        
        support_summary = pd.concat([t_30, t_90, t_bill, t_res], axis=1).reset_index()
    else:
        support_summary = pd.DataFrame(columns=["customer_id", "tickets_last_30d", "tickets_last_90d", "billing_tickets_90d", "avg_resolution_hours_90d"])
        
    merged = c_df.merge(billing_summary, on="customer_id", how="left")
    merged = merged.merge(support_summary, on="customer_id", how="left")
    
    if not ch_df.empty:
        merged = merged.merge(ch_df[["customer_id", "is_churn"]], on="customer_id", how="left")
    else:
        merged["is_churn"] = 0
        
    merged["monthly_charges"] = merged["monthly_charges"].fillna(50.0)
    merged["total_spend"] = merged["total_spend"].fillna(merged["monthly_charges"] * merged["tenure_months"])
    merged["rolling_spend_3m_avg"] = merged["rolling_spend_3m_avg"].fillna(merged["monthly_charges"])
    merged["late_payment_count_6m"] = merged["late_payment_count_6m"].fillna(0)
    merged["tickets_last_30d"] = merged["tickets_last_30d"].fillna(0)
    merged["tickets_last_90d"] = merged["tickets_last_90d"].fillna(0)
    merged["avg_resolution_hours_90d"] = merged["avg_resolution_hours_90d"].fillna(24.0)
    
    merged["spend_velocity_3m"] = np.where(
        merged["lag_3m_spend"].fillna(0) > 0,
        (merged["monthly_charges"] - merged["lag_3m_spend"]) / merged["lag_3m_spend"],
        0.0
    )
    merged["billing_tickets_ratio"] = np.where(
        merged["tickets_last_90d"] > 0,
        merged["billing_tickets_90d"].fillna(0) / merged["tickets_last_90d"],
        0.0
    )
    merged["charge_to_spend_ratio"] = np.where(
        merged["total_spend"] > 0,
        merged["monthly_charges"] / merged["total_spend"],
        1.0
    )
    merged["is_churn"] = merged["is_churn"].fillna(0).astype(int)
    
    keep_cols = [
        "customer_id", "contract_type", "payment_method", "paperless_billing",
        "partner", "dependents", "internet_service", "tech_support",
        "tenure_months", "monthly_charges", "total_spend", "rolling_spend_3m_avg",
        "spend_velocity_3m", "late_payment_count_6m", "tickets_last_30d",
        "tickets_last_90d", "avg_resolution_hours_90d", "billing_tickets_ratio",
        "charge_to_spend_ratio", "is_churn"
    ]
    return merged[keep_cols]

def validate_dataset(df: pd.DataFrame, max_samples: int = 100):
    for rec in df.head(max_samples).to_dict(orient="records"):
        try:
            FeatureSchema(**rec)
        except ValidationError as e:
            raise ValueError(f"Schema validation error on {rec.get('customer_id')}: {e}")

def run_ingestion(config_path: str = "config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)
    raw_dir = cfg["paths"]["raw_data_dir"]
    processed_out = cfg["paths"]["processed_features_parquet"]
    os.makedirs(os.path.dirname(processed_out), exist_ok=True)
    
    is_pg_alive, err = test_connection(config_path)
    if is_pg_alive:
        print("[OK] PostgreSQL is reachable. Ingesting tables and executing SQL feature query...")
        ingest_to_postgres(raw_dir, config_path)
        feature_sql_file = cfg["paths"]["feature_sql_path"]
        df_features = execute_feature_query(feature_sql_file, config_path)
    else:
        print_connection_instructions(err)
        print("[INFO] Computing analytical feature dataset directly from raw records...")
        c_df, b_df, t_df, ch_df = load_raw_csv_frames(raw_dir)
        df_features = compute_features_analytical_fallback(c_df, b_df, t_df, ch_df)
        
    validate_dataset(df_features)
    df_features.to_parquet(processed_out, index=False)
    csv_out = processed_out.replace(".parquet", ".csv")
    df_features.to_csv(csv_out, index=False)
    
    print(f"[OK] Materialized {len(df_features)} feature rows to {processed_out}")
    return df_features

if __name__ == "__main__":
    run_ingestion()
