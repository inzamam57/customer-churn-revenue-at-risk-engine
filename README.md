# 🛡️ Customer Churn & Revenue-at-Risk Prediction Engine (PostgreSQL)

A production-grade, enterprise Machine Learning system backed by **PostgreSQL** that transforms relational billing, customer support, and subscription logs into **calibrated churn probabilities, explainable SHAP diagnostic root causes, and profit-maximizing retention interventions**.

Designed for Senior AI & Machine Learning Engineering portfolio standards: pure PostgreSQL relational storage, strict zero-leakage pre-split transformations, Bayesian/financial expected value decisioning over vanity metrics, local experiment tracking via MLflow, containerization, and interactive serving via FastAPI and Streamlit.

---

## 🏗️ Architecture & Pipeline Flow

```mermaid
flowchart TD
    subgraph PostgreSQL Relational Layer
        A[Raw Sources: customers, monthly_charges, support_tickets, churn_events] --> B[(PostgreSQL Database: churn_db)]
        B --> C[PostgreSQL CTE & Window Feature Query: sql/02_feature_engineering.sql]
        C --> D[data/processed/features.parquet]
    end

    subgraph Feature Engineering & Zero-Leakage
        D --> E[Stratified Split: Train / Val / Test]
        E --> F[Fit Preprocessor Strictly on Train Split]
        F --> G[models/preprocessor.joblib]
        F --> H[Transformed Train / Val / Test Partitions]
    end

    subgraph Experimentation & MLflow Tracking
        H --> I[Model Candidates: LogReg Baseline, XGBoost, LightGBM]
        I --> J[5-Fold Stratified Cross-Validation]
        I --> K[MLflow Tracking: ./mlruns]
        K --> L[Leaderboard Selection: Winner based on PR-AUC]
        L --> M[models/best_model.joblib]
    end

    subgraph Decision Intelligence & Explainability
        M --> N[Financial ROI Threshold Optimizer: max Net Revenue Saved]
        M --> O[SHAP Diagnostics: Local/Global Feature Attribution]
        N --> P[models/threshold_config.json]
        O --> Q[Natural Language Risk Narratives]
    end

    subgraph Microservice Serving & UI
        M & P & Q --> R[FastAPI Microservice :8000]
        M & P & Q --> S[Interactive Streamlit Dashboard :8501]
    end
```

---

## 🐘 PostgreSQL Relational Storage Design

Relational data is stored strictly in **PostgreSQL** across normalized tables with integrity constraints, foreign keys, and indexes:

1. **`customers` (Dimension Table):** Primary key `customer_id`, contract type, payment method, paperless billing, partner, dependents, internet service, tech support.
2. **`monthly_charges` (Fact Table):** Foreign key `customer_id REFERENCES customers(customer_id) ON DELETE CASCADE`, billing date, amount billed, amount paid, payment status (`Paid`, `Late`, `Defaulted`, `Pending`), late fee.
3. **`support_tickets` (Fact Table):** Foreign key `customer_id REFERENCES customers(customer_id) ON DELETE CASCADE`, created timestamp, category (`Technical`, `Billing`, `Cancellation Request`, etc.), priority, resolution hours, status.
4. **`churn_events` (Ground Truth Table):** Unique foreign key `customer_id REFERENCES customers(customer_id)`, churn date, churn reason, target flag `is_churn` (0 or 1).

### Pure PostgreSQL Feature Engineering (`sql/02_feature_engineering.sql`)
- Uses Common Table Expressions (CTEs) anchored by a strict observation date (`2026-11-01`).
- Rolling 3-month average spend calculated via window functions:
  ```sql
  AVG(amount_billed) OVER (
      PARTITION BY customer_id 
      ORDER BY billing_date 
      ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
  ) AS rolling_3m_avg_spend
  ```
- Spend velocity / delta computed using `LAG(amount_billed, 3)` without row-duplicating cross joins.
- Friction features aggregate support tickets by time horizon (`INTERVAL '30 days'` and `INTERVAL '90 days'`).

---

## 💼 Business ROI Formulation Over Vanity Metrics

In production customer retention, default 0.50 thresholding and standard accuracy/F1-score fail because **the cost of a False Negative (losing an enterprise account) vastly exceeds the cost of a False Positive (sending an unnecessary discount offer)**.

### Financial Utility Function
For any candidate threshold $\tau \in [0.01, 0.99]$:
$$\text{Net Revenue Saved}(\tau) = \text{TP}(\tau) \times (r \times \text{LTV} - C_{\text{offer}}) - \text{FP}(\tau) \times C_{\text{offer}}$$

Where:
- $\text{LTV}$: Customer Lifetime Value (Default: **\$1,200**)
- $C_{\text{offer}}$: Proactive retention outreach cost (Default: **\$150**)
- $r$: Win-back success rate of outreach (Default: **35%**)
- $\text{TP}$: Churners successfully identified and targeted
- $\text{FP}$: Loyal customers incorrectly targeted (wasted offer cost)
- $\text{FN}$: Missed churners who leave undetected

### Empirical Test Set Results (1,000 Customers, 45% Churn Rate)

| Decision Policy | Threshold $\tau$ | Recall (Churners Saved) | Precision | Campaign Cost | Net Revenue Saved | Business Lift |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **No Intervention** | — | 0.00% | 0.00% | \$0 | \$0.00 | Baseline |
| **Target All Customers** | 0.00 | 100.00% | 45.00% | \$150,000 | \$39,000.00 | Inefficient |
| **Standard Default** | 0.50 | 85.11% | 71.72% | \$80,100 | \$80,760.00 | Misses 67 churners |
| **Calibrated Optimal** | **0.33** | **93.33%** | 67.74% | \$93,000 | **\$83,400.00** | **+\$2,640 net lift (+\$44,400 vs Target All)** |

---

## 📊 Model Leaderboard & Engineering Trade-offs

Candidate models were trained using 5-Fold Stratified Cross-Validation on the training set (3,250 samples) and evaluated on the held-out validation set (750 samples) with MLflow tracking:

| Model Name | 5-Fold CV PR-AUC | 5-Fold CV ROC-AUC | Val PR-AUC | Val ROC-AUC | Val Brier Score | Val F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression (Champion)** | **0.8138 ± 0.0198** | **0.8561** | **0.8480** | **0.8780** | **0.1438** | **0.7901** |
| **XGBoost Classifier** | 0.8076 ± 0.0209 | 0.8491 | 0.8308 | 0.8699 | 0.1455 | 0.7674 |
| **LightGBM Classifier** | 0.8063 ± 0.0179 | 0.8485 | 0.8271 | 0.8638 | 0.1493 | 0.7668 |

### Trade-off Analysis: Why Logistic Regression Emerged as Champion
1. **Calibration & Brier Score:** Logistic Regression produced the lowest Brier score (**0.1438** vs 0.1493 for LightGBM). In financial threshold optimization, well-calibrated posterior probabilities are essential to prevent over-estimating expected value $\mathbb{E}[\text{loss}] = P(\text{churn}) \times \text{LTV}$.
2. **Feature Linearity in Telecom Subscriptions:** Logit response curves map cleanly to tenure decay and spend delta ratios once categorical interactions are one-hot encoded.
3. **Inference Latency & Explaining Efficiency:** Linear explainability executes in sub-millisecond latency for real-time API transactions without needing heavy sampling approximations.

---

## ⚠️ Edge Cases & Error Analysis

A thorough error analysis on false positives and false negatives reveals specific operational boundary conditions:

### 1. The Short-Tenure Dilemma (< 3 Months)
- **Symptom:** High false positive rate among customers with tenure $\le 2$ months.
- **Root Cause:** In the initial 60 days, rolling metrics (`rolling_spend_3m_avg`, `spend_velocity_3m`) have insufficient transaction history and default to imputed or first-month charges.
- **Production Safeguard:** In `src/explain.py` and `app/streamlit_app.py`, short tenure customers are flagged with an `"Onboarding drop-off window"` diagnostic rather than standard pricing churn, routing them to onboarding success rather than financial discounts.

### 2. Noisy Support Tickets vs. Catastrophic Escalations
- **Symptom:** Customers with multiple closed "General" tickets do not churn, but standard ticket counts treat all inquiries uniformly.
- **Production Safeguard:** SQL feature pipeline (`sql/02_feature_engineering.sql`) computes `billing_tickets_ratio` and `avg_resolution_hours_90d` to isolate billing disputes and slow resolutions from benign routine questions.

### 3. Payment Method Confounding
- **Symptom:** Customers using Electronic Check show high churn rates even with long tenure.
- **Root Cause:** Electronic check users experience higher payment failure rates and billing friction rather than explicit product dissatisfaction.
- **Production Safeguard:** Model diagnostic flags these cases for automated auto-pay migration incentives.

---

## 🚀 Quickstart & Execution Guide

### 1. Environment & PostgreSQL Setup

Copy `.env.example` to `.env` and verify credentials:
```powershell
cp .env.example .env
python -m pip install -r requirements.txt
```

To start PostgreSQL:
- **Using Docker Compose (Recommended):**
  ```bash
  docker compose up db -d
  ```
- **Using Docker Run:**
  ```bash
  docker run -d --name churn-postgres -p 5432:5432 -e POSTGRES_DB=churn_db -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres postgres:17
  ```
- **Using Native Local PostgreSQL:**
  Ensure the service is running and database exists (`CREATE DATABASE churn_db;`).

### 2. End-to-End Pipeline Execution
Run the complete pipeline from scratch:
```powershell
# 1. Generate synthetic data & attempt PostgreSQL seed
python src/generate_sample_data.py

# 2. Ingest raw CSVs into PostgreSQL tables & materialize features
python src/ingest.py

# 3. Leakage-free train/val/test splitting and preprocessor fitting
python src/features.py

# 4. Train candidates with 5-fold CV and MLflow logging
python src/train.py

# 5. Optimize business threshold & compute financial curves
python src/evaluate.py

# 6. Compute SHAP explainability and natural language narratives
python src/explain.py

# Optional: Inspect PostgreSQL tables, row counts, and schema
python src/inspect_db.py
```

### 3. Run Automated Tests
```powershell
pytest -v tests/test_pipeline.py
```

### 4. Launch FastAPI Service
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive Swagger docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

**API Endpoints:**
- `GET /health` — Service uptime, champion model, and optimal operating threshold.
- `POST /predict` — Batch or single customer scoring with churn probability and revenue-at-Risk.
- `POST /explain` — Customer-level SHAP attributions and diagnostic business narratives.
- `POST /threshold-simulation` — Dynamic financial simulation for custom LTV and retention costs.

### 5. Launch Streamlit Interactive UI
```powershell
streamlit run app/streamlit_app.py
```
Opens in browser at [http://localhost:8501](http://localhost:8501).

### 6. Run Complete Stack with Docker Compose
```bash
docker compose up --build
```
- PostgreSQL running on port `5432` (`postgres:17`)
- API accessible at `http://localhost:8000`
- Streamlit UI accessible at `http://localhost:8501`

---

## ☁️ Free-Tier Cloud Deployment & CI/CD

### Automated CI/CD (GitHub Actions)
Every `push` and `pull_request` to `main` triggers [`.github/workflows/ci.yml`](.github/workflows/ci.yml), which:
1. Spins up a live **`postgres:17`** service container.
2. Runs **`ruff`** linting across `src/`, `api/`, `app/`, and `tests/`.
3. Executes PostgreSQL schema initialization (`sql/01_schema_and_load.sql`), synthetic data seeding, and SQL CTE feature engineering (`sql/02_feature_engineering.sql`).
4. Runs the ML training, evaluation, and SHAP pipelines plus the full **`pytest`** integration suite.

### 1. Cloud PostgreSQL (Neon / Supabase Free Tier)
- Create a free database on [Neon](https://neon.tech) or [Supabase](https://supabase.com).
- Copy the connection string (`postgresql://user:password@host/dbname?sslmode=require`).
- Set `DATABASE_URL` in Render / Streamlit secrets (parsed automatically by `src/db.py` with TLS `sslmode=require`).

### 2. Backend API on Render (Free Tier)
- Connect your GitHub repository in [Render](https://render.com) via **New → Blueprint** (reads [`render.yaml`](render.yaml)) or **New → Web Service**:
  - **Build Command:** `pip install -r requirements.txt`
  - **Start Command:** `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
  - **Health Check Path:** `/health`
  - **Environment Variable:** `DATABASE_URL` = your Neon/Supabase connection string.

### 3. Frontend Dashboard on Streamlit Community Cloud (Free Tier)
- Deploy directly from your GitHub repository on [share.streamlit.io](https://share.streamlit.io) with main file path `app/streamlit_app.py`.
- Add your secrets under **App Settings → Secrets**:
  ```toml
  API_URL = "https://your-render-service.onrender.com"
  DATABASE_URL = "postgresql://user:password@host/dbname?sslmode=require"
  ```

---

## 📁 Repository Directory Structure

```
Customer_Churn_&_Revenue-at-Risk_Engine/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated CI with PostgreSQL 17 service, ruff & pytest
├── .streamlit/
│   └── config.toml                # Streamlit Community Cloud theme & server config
├── .env.example                   # Template environment variables (DATABASE_URL / POSTGRES_*)
├── .gitignore                     # Excludes .env, caches, mlruns, & large raw CSVs
├── config.yaml                    # Master project settings & business unit economics
├── render.yaml                    # Render Free Tier Blueprint for FastAPI deployment
├── Procfile                       # Cloud process declaration for FastAPI
├── pytest.ini                     # Pytest test runner configuration
├── requirements.txt               # Pinned production dependencies (including psycopg3)
├── Dockerfile                     # Multi-stage production container definition
├── docker-compose.yml             # Orchestration for PostgreSQL (postgres:17), API & UI
├── README.md                      # Comprehensive technical architecture & business report
├── sql/
│   ├── 01_schema_and_load.sql     # Pure PostgreSQL DDL schema definitions
│   └── 02_feature_engineering.sql # PostgreSQL CTEs & window functions for spend & friction
├── data/
│   ├── raw/                       # Gitignored raw CSVs (generated via generate_sample_data.py)
│   └── processed/                 # Leakage-free train/val/test Parquet partitions
├── models/
│   ├── preprocessor.joblib        # Scikit-learn ColumnTransformer fitted strictly on train
│   ├── best_model.joblib          # Production champion model bundle
│   ├── all_models.joblib          # Candidate models bundle for live UI comparison
│   ├── shap_explainer.joblib      # Serialized SHAP explainability object
│   └── threshold_config.json      # Calibrated optimal threshold & economics
├── reports/
│   ├── model_leaderboard.csv      # CV & validation performance metrics across candidates
│   ├── threshold_profit_curve.csv # Grid search revenue saved values ($0.01 - $0.99)
│   └── global_shap_importance.csv # Mean absolute SHAP values ranking
├── src/
│   ├── db.py                      # PostgreSQL connection manager (DATABASE_URL + POSTGRES_*)
│   ├── generate_sample_data.py    # Synthetic customer behavioral generator
│   ├── ingest.py                  # Pydantic schema validation & PostgreSQL loader
│   ├── features.py                # Pre-split transformations & encoder persistence
│   ├── train.py                   # Stratified K-Fold CV & MLflow tracking
│   ├── evaluate.py                # Expected ROI optimization & calibration evaluation
│   ├── explain.py                 # SHAP Tree/Linear explainers & driver translations
│   └── inspect_db.py              # PostgreSQL schema & table inspector utility
├── api/
│   └── main.py                    # FastAPI REST application
├── app/
│   └── streamlit_app.py           # Interactive retention decisioning UI
└── tests/
    └── test_pipeline.py           # Automated unit and integration tests
```
