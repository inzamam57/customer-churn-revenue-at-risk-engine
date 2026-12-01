"""
Realistic synthetic customer data generator for Churn & Revenue-at-Risk Engine.
Generates:
1. Core customer demographics & subscription details
2. Longitudinal billing records with spend volatility
3. Multi-tier customer support ticket histories
4. Ground-truth churn flags correlated with realistic behavioral drivers
Saves to raw CSV files and attempts direct seed into PostgreSQL when online.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import yaml
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def generate_synthetic_dataset(num_customers=5000, random_seed=42):
    np.random.seed(random_seed)
    observation_date = datetime(2026, 11, 1)
    
    # 1. Customers
    customer_ids = [f"CUST-{100000 + i}" for i in range(num_customers)]
    contract_types = np.random.choice(["Month-to-month", "One year", "Two year"], size=num_customers, p=[0.55, 0.25, 0.20])
    payment_methods = np.random.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], size=num_customers, p=[0.35, 0.15, 0.25, 0.25])
    paperless = np.random.choice(["Yes", "No"], size=num_customers, p=[0.60, 0.40])
    partner = np.random.choice(["Yes", "No"], size=num_customers, p=[0.48, 0.52])
    dependents = np.where(partner == "Yes", np.random.choice(["Yes", "No"], size=num_customers, p=[0.45, 0.55]), "No")
    internet_service = np.random.choice(["Fiber optic", "DSL", "No"], size=num_customers, p=[0.45, 0.35, 0.20])
    tech_support = []
    for net in internet_service:
        if net == "No":
            tech_support.append("No internet service")
        else:
            tech_support.append(np.random.choice(["Yes", "No"], p=[0.30, 0.70]))
    tech_support = np.array(tech_support)
    
    # Tenure in months (1 to 72 months)
    tenure_months = []
    for contract in contract_types:
        if contract == "Month-to-month":
            tenure_months.append(int(np.clip(np.random.exponential(scale=14) + 1, 1, 72)))
        elif contract == "One year":
            tenure_months.append(int(np.clip(np.random.normal(loc=30, scale=12), 12, 72)))
        else:
            tenure_months.append(int(np.clip(np.random.normal(loc=50, scale=14), 24, 72)))
    tenure_months = np.array(tenure_months)
    
    signup_dates = [observation_date - timedelta(days=int(t * 30.4)) for t in tenure_months]
    signup_date_strs = [d.strftime("%Y-%m-%d") for d in signup_dates]
    
    customers_df = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_date_strs,
        "contract_type": contract_types,
        "payment_method": payment_methods,
        "paperless_billing": paperless,
        "partner": partner,
        "dependents": dependents,
        "internet_service": internet_service,
        "tech_support": tech_support
    })
    
    # 2. Monthly Charges & Transactions
    billing_rows = []
    billing_counter = 1
    
    for i in range(num_customers):
        cid = customer_ids[i]
        t = tenure_months[i]
        contract = contract_types[i]
        net = internet_service[i]
        
        base_fee = 25.0 if net == "No" else (75.0 if net == "Fiber optic" else 50.0)
        if tech_support[i] == "Yes":
            base_fee += 15.0
            
        cycles = min(t, 24)
        for m in range(cycles, 0, -1):
            inv_date = observation_date - timedelta(days=int(m * 30))
            noise = np.random.normal(0, 3.0)
            creep = (24 - m) * 0.4 if contract == "Month-to-month" else 0.0
            amount = max(18.0, round(base_fee + noise + creep, 2))
            
            is_late_prob = 0.15 if payment_methods[i] == "Electronic check" else 0.04
            if contract == "Month-to-month" and m <= 3:
                is_late_prob += 0.10
            is_late = np.random.rand() < is_late_prob
            
            p_status = "Late" if is_late else "Paid"
            late_fee = 15.0 if is_late else 0.0
            amount_paid = amount if not is_late else (amount * 0.5)
            
            billing_rows.append({
                "billing_id": f"BILL-{billing_counter:07d}",
                "customer_id": cid,
                "billing_date": inv_date.strftime("%Y-%m-%d"),
                "amount_billed": amount,
                "amount_paid": amount_paid,
                "payment_status": p_status,
                "late_fee": late_fee
            })
            billing_counter += 1
            
    billing_df = pd.DataFrame(billing_rows)
    
    # 3. Support Tickets
    ticket_rows = []
    ticket_counter = 1
    
    for i in range(num_customers):
        cid = customer_ids[i]
        t = tenure_months[i]
        net = internet_service[i]
        support = tech_support[i]
        
        rate_30d = 0.1
        if net == "Fiber optic" and support == "No":
            rate_30d += 0.4
        if payment_methods[i] == "Electronic check":
            rate_30d += 0.2
            
        num_recent_tickets = np.random.poisson(lam=rate_30d * 3)
        for _ in range(num_recent_tickets):
            days_ago = np.random.randint(1, 90)
            ticket_date = observation_date - timedelta(days=days_ago)
            cat = np.random.choice(["Technical", "Billing", "Account", "Cancellation Request", "General"], 
                                   p=[0.40, 0.30, 0.15, 0.05, 0.10])
            prio = np.random.choice(["Low", "Medium", "High", "Critical"], p=[0.3, 0.4, 0.2, 0.1])
            res_hours = round(float(np.random.exponential(scale=18 if prio in ["High", "Critical"] else 36) + 2), 1)
            ticket_rows.append({
                "ticket_id": f"TCK-{ticket_counter:06d}",
                "customer_id": cid,
                "created_at": ticket_date.strftime("%Y-%m-%d %H:%M:%S"),
                "category": cat,
                "priority": prio,
                "resolution_hours": res_hours,
                "status": "Closed"
            })
            ticket_counter += 1
            
    tickets_df = pd.DataFrame(ticket_rows)
    
    # 4. Realistic Churn Ground Truth
    churn_labels = []
    churn_reasons = []
    
    ticket_counts_per_cust = tickets_df.groupby("customer_id").size().to_dict() if not tickets_df.empty else {}
    
    for i in range(num_customers):
        cid = customer_ids[i]
        t = tenure_months[i]
        contract = contract_types[i]
        net = internet_service[i]
        support = tech_support[i]
        pm = payment_methods[i]
        num_tix = ticket_counts_per_cust.get(cid, 0)
        
        logit = -1.8
        if contract == "Month-to-month":
            logit += 1.4
        elif contract == "Two year":
            logit -= 1.8
        elif contract == "One year":
            logit -= 0.6
            
        if net == "Fiber optic":
            logit += 0.8
        if support == "No":
            logit += 0.5
        elif support == "Yes":
            logit -= 0.4
            
        if pm == "Electronic check":
            logit += 0.6
            
        if t < 12:
            logit += 0.8
        elif t > 40:
            logit -= 1.1
            
        logit += num_tix * 0.35
        
        prob = 1.0 / (1.0 + np.exp(-logit))
        churned = int(np.random.rand() < prob)
        churn_labels.append(churned)
        
        if churned:
            if contract == "Month-to-month" and num_tix >= 2:
                churn_reasons.append("High service friction on flexible contract")
            elif net == "Fiber optic" and support == "No":
                churn_reasons.append("Unresolved fiber reliability complaints")
            elif pm == "Electronic check":
                churn_reasons.append("Billing confusion / payment friction")
            else:
                churn_reasons.append("Competitor offer / price sensitivity")
        else:
            churn_reasons.append("Active retained")
            
    churn_df = pd.DataFrame({
        "churn_id": [f"CHURN-{100000 + i}" for i in range(num_customers)],
        "customer_id": customer_ids,
        "churn_date": [observation_date.strftime("%Y-%m-%d") if c == 1 else "" for c in churn_labels],
        "churn_reason": churn_reasons,
        "is_churn": churn_labels
    })
    
    return customers_df, billing_df, tickets_df, churn_df

def save_raw_csvs(customers_df, billing_df, tickets_df, churn_df, raw_dir="data/raw"):
    os.makedirs(raw_dir, exist_ok=True)
    customers_df.to_csv(os.path.join(raw_dir, "customers.csv"), index=False)
    billing_df.to_csv(os.path.join(raw_dir, "transactions.csv"), index=False)
    tickets_df.to_csv(os.path.join(raw_dir, "support_tickets.csv"), index=False)
    churn_df.to_csv(os.path.join(raw_dir, "churn_events.csv"), index=False)
    print(f"[OK] Saved raw CSVs to {raw_dir}")

def seed_postgresql_if_available(customers_df, billing_df, tickets_df, churn_df):
    from src.db import init_schema, load_dataframes_to_postgres, test_connection

    is_alive, _ = test_connection()
    if not is_alive:
        print("[INFO] PostgreSQL is currently offline; raw CSVs saved for immediate ingestion once database starts.")
        return False

    print("[OK] PostgreSQL is reachable. Initializing schema and loading tables...")
    init_schema()
    load_dataframes_to_postgres(customers_df, billing_df, tickets_df, churn_df)
    print("[OK] Seeded PostgreSQL tables successfully.")
    return True

if __name__ == "__main__":
    cfg = load_config()
    print("Generating synthetic dataset with realistic churn correlations...")
    cust_df, bill_df, tck_df, chn_df = generate_synthetic_dataset(num_customers=5000, random_seed=42)
    save_raw_csvs(cust_df, bill_df, tck_df, chn_df, raw_dir=cfg["paths"]["raw_data_dir"])
    seed_postgresql_if_available(cust_df, bill_df, tck_df, chn_df)
    print(f"Dataset generated: Customers={len(cust_df)}, Billing={len(bill_df)}, Tickets={len(tck_df)}, Churn={chn_df['is_churn'].mean():.2%}")
