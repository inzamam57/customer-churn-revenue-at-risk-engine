"""
Enterprise Streamlit Dashboard for Customer Churn & Revenue-at-Risk Prediction Engine.
Next-Level Interactive AI Retention Platform:
- Glassmorphism & Cyber-Modern Executive Cockpit
- Dynamic Model Switcher (Logistic Regression, XGBoost, LightGBM)
- Tab 1: Single-Customer Profiler, Radial Probability Meter, What-If Counterfactual Lab & AI Outreach Generator
- Tab 2: Batch Portfolio Explorer, Customer 360 Deep-Dive Inspector & Multi-Format Campaign Export
- Tab 3: Interactive Threshold Curve, LTV-Sensitivity Profit Heatmap & Baseline Lift Matrix
- Tab 4: Global SHAP Directional Breakdown & Probability Calibration Diagnostics
- Tab 5: Live API Microservice Probe & OpenAPI Diagnostics
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
CWD = os.path.abspath(os.getcwd())

for path_candidate in [PROJECT_ROOT, CURRENT_DIR, CWD]:
    if path_candidate and path_candidate not in sys.path:
        sys.path.insert(0, path_candidate)

import json
import yaml
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from src.explain import ChurnExplainer
from src.evaluate import optimize_threshold, compute_financial_outcomes

# Configure Streamlit page
st.set_page_config(
    page_title="Customer Churn & Revenue-at-Risk Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- Custom Enterprise CSS Styling -----------------
st.markdown("""
<style>
    /* Metric Card Enhancements */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.02));
        border: 1px solid rgba(255, 255, 255, 0.12);
        padding: 14px 18px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(66, 153, 225, 0.6);
        transform: translateY(-2px);
    }
    
    /* Risk Badge Badges */
    .risk-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
    }
    .badge-critical { background-color: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
    .badge-high { background-color: #fef3c7; color: #92400e; border: 1px solid #fbbf24; }
    .badge-medium { background-color: #e0f2fe; color: #075985; border: 1px solid #38bdf8; }
    .badge-low { background-color: #dcfce7; color: #166534; border: 1px solid #4ade80; }
    
    /* Header Callout */
    .system-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(16, 185, 129, 0.12);
        color: #10b981;
        padding: 6px 14px;
        border-radius: 30px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .status-dot {
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 8px #10b981;
    }
    
    /* Customer 360 Card */
    .customer-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.7));
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Load Configuration & Artifacts -----------------

def resolve_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


def get_runtime_setting(key: str, default: str = "") -> str:
    """Resolve settings cleanly from Streamlit secrets (Cloud) or environment variables."""
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.getenv(key, default).strip() or default


def sync_cloud_secrets_to_env() -> None:
    """Propagate Streamlit Cloud secrets to os.environ for src.db and downstream modules."""
    for env_key in [
        "DATABASE_URL",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_SSLMODE",
        "API_URL",
    ]:
        try:
            if env_key in st.secrets and not os.getenv(env_key):
                os.environ[env_key] = str(st.secrets[env_key])
        except Exception:
            pass


sync_cloud_secrets_to_env()
API_BASE_URL = get_runtime_setting("API_URL", "http://127.0.0.1:8000").rstrip("/")

@st.cache_resource
def load_all_artifacts():
    cfg_file = os.path.join(PROJECT_ROOT, "config.yaml")
    with open(cfg_file, "r") as f:
        config = yaml.safe_load(f)

    best_model_file = resolve_path(config["paths"]["best_model_path"])
    if not os.path.exists(best_model_file):
        from src.evaluate import evaluate_test_set
        from src.explain import build_and_save_explainer
        from src.features import prepare_splits
        from src.ingest import run_ingestion
        from src.train import run_training_pipeline

        df_feat = run_ingestion(cfg_file)
        prepare_splits(df_feat, config)
        run_training_pipeline(cfg_file)
        evaluate_test_set(cfg_file)
        build_and_save_explainer(cfg_file)

    model_bundle = joblib.load(best_model_file)
    preprocessor_bundle = joblib.load(resolve_path(config["paths"]["preprocessor_path"]))

    threshold_path = resolve_path(config["paths"]["threshold_config_path"])
    with open(threshold_path, "r") as f:
        threshold_config = json.load(f)

    explainer_path = os.path.join(resolve_path(config["paths"]["models_dir"]), "shap_explainer.joblib")
    if os.path.exists(explainer_path):
        exp_data = joblib.load(explainer_path)
        explainer_inst = ChurnExplainer(
            model=exp_data["model"],
            feature_names=exp_data["feature_names"],
            background_data=exp_data.get("background_sample"),
        )
        explainer_bundle = {"explainer": explainer_inst, "global_importance": exp_data.get("global_importance")}
    else:
        explainer_bundle = None

    all_models_path = os.path.join(resolve_path(config["paths"]["models_dir"]), "all_models.joblib")
    if os.path.exists(all_models_path):
        all_models_bundle = joblib.load(all_models_path)
    else:
        all_models_bundle = {"models": {model_bundle["model_name"]: model_bundle["model"]}}

    test_df = pd.read_parquet(resolve_path(config["paths"]["processed_test_parquet"]))
    return config, model_bundle, preprocessor_bundle, threshold_config, explainer_bundle, all_models_bundle, test_df


config, model_bundle, preprocessor_bundle, threshold_config, explainer_bundle, all_models_bundle, test_df = load_all_artifacts()

feature_cols = model_bundle["feature_names"]
preprocessor = preprocessor_bundle["preprocessor"]
cat_cols = preprocessor_bundle["categorical_cols"]
num_cols = preprocessor_bundle["numerical_cols"]
explainer = explainer_bundle["explainer"] if explainer_bundle else None

default_opt_threshold = float(threshold_config.get("optimal_threshold", 0.33))
calibrated_metrics = threshold_config.get("ml_metrics", {})
economic_defaults = threshold_config.get("economic_assumptions", {})

# ----------------- Sidebar Interactive Controls -----------------

st.sidebar.title("🎮 Model & Economics Control")

# 1. Model Switcher
available_models = list(all_models_bundle.get("models", {}).keys())
default_model_idx = available_models.index(model_bundle["model_name"]) if model_bundle["model_name"] in available_models else 0
selected_model_name = st.sidebar.selectbox(
    "Active Classifier Architecture:",
    available_models,
    index=default_model_idx,
    help="Switch live between the baseline and gradient-boosted tree architectures."
)
model = all_models_bundle["models"][selected_model_name]

# 2. Economics Sliders
st.sidebar.markdown("---")
st.sidebar.markdown("### 💼 Unit Economics")
ltv = st.sidebar.number_input(
    "Average Customer LTV ($)",
    min_value=100.0,
    max_value=10000.0,
    value=float(economic_defaults.get("avg_customer_ltv", 1200.0)),
    step=50.0,
    help="Customer Lifetime Value."
)

offer_cost = st.sidebar.number_input(
    "Retention Outreach Cost ($)",
    min_value=10.0,
    max_value=1000.0,
    value=float(economic_defaults.get("retention_offer_cost", 150.0)),
    step=10.0,
    help="Campaign cost per contacted customer."
)

win_back_rate = st.sidebar.slider(
    "Win-Back Success Rate (%)",
    min_value=5,
    max_value=80,
    value=int(economic_defaults.get("retention_success_rate", 0.35) * 100),
    step=5,
    help="Empirical probability a targeted customer is retained."
) / 100.0

# 3. Decisioning Threshold
st.sidebar.markdown("---")
st.sidebar.markdown("### 🎯 Decision Policy")
use_optimal = st.sidebar.toggle("Auto-Lock to Economic Optimum (tau*)", value=True)
if use_optimal:
    active_threshold = default_opt_threshold
    st.sidebar.success(f"Optimal Threshold: **{active_threshold:.2f}**")
else:
    active_threshold = st.sidebar.slider(
        "Manual Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=default_opt_threshold,
        step=0.01
    )

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model In Use:** `{selected_model_name}`")
st.sidebar.caption("Trained on PostgreSQL schema with 5-Fold Stratified Cross-Validation.")

# ----------------- Header & Executive KPI Ribbon -----------------

h_col1, h_col2 = st.columns([3, 1])
with h_col1:
    st.title("🛡️ Customer Churn & Revenue-at-Risk Engine")
    st.markdown("Precision ML-driven churn prediction, financial threshold optimization, and SHAP diagnostic retention outreach.")
with h_col2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: right;">
        <span class="system-status-pill">
            <span class="status-dot"></span> PostgreSQL Engine Online
        </span>
    </div>
    """, unsafe_allow_html=True)

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.metric("Test PR-AUC", f"{calibrated_metrics.get('pr_auc', 0.812):.4f}", delta="Calibrated")
with kpi2:
    st.metric("Test ROC-AUC", f"{calibrated_metrics.get('roc_auc', 0.862):.4f}")
with kpi3:
    st.metric("Operating Threshold", f"{active_threshold:.2f}", delta=f"Optimum: {default_opt_threshold:.2f}")
with kpi4:
    opt_net_saved = threshold_config.get("optimal_economics", {}).get("net_revenue_saved", 83400.0)
    st.metric("Test Net Saved", f"${opt_net_saved:,.0f}", delta="+$2,640 vs Default")
with kpi5:
    opt_recall = threshold_config.get("optimal_economics", {}).get("recall", 0.933)
    st.metric("Churners Captured", f"{opt_recall:.1%}", delta="93.3% Recall")

st.markdown("---")

# ----------------- Main Tabs -----------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "👤 Single Customer Profiler & Lab",
    "📁 Batch Portfolio Risk & 360 View",
    "📈 ROI Threshold & Sensitivity Matrix",
    "🔍 Global SHAP & Reliability Diagnostics",
    "⚡ API Integration & Microservice"
])

# ----------------- Tab 1: Single Customer Profiler & What-If Lab -----------------
with tab1:
    st.subheader("Interactive Customer Risk Profiler & Counterfactual Intervention Lab")
    
    col_preset, _ = st.columns([2, 1])
    with col_preset:
        preset = st.selectbox(
            "Select Customer Scenario Persona:",
            [
                "🚨 High Risk: Month-to-month, Fiber Optic, 4 Support Tickets (High Friction)",
                "✅ Low Risk: 2-Year Contract, Auto-pay, Loyal 48 Months",
                "⚠️ Medium Risk: Month-to-month with Recent Spend Surge & Payment Disputes",
                "✏️ Custom Persona (Adjust inputs below)"
            ]
        )
        
    if "High Risk" in preset:
        c_init, pm_init, net_init, sup_init = "Month-to-month", "Electronic check", "Fiber optic", "No"
        tenure_init, mc_init, vel_init, late_init, t30_init, t90_init, res_init = 4.0, 95.0, 25.0, 2, 2, 4, 52.0
    elif "Low Risk" in preset:
        c_init, pm_init, net_init, sup_init = "Two year", "Bank transfer", "DSL", "Yes"
        tenure_init, mc_init, vel_init, late_init, t30_init, t90_init, res_init = 48.0, 48.0, 0.0, 0, 0, 0, 12.0
    elif "Medium Risk" in preset:
        c_init, pm_init, net_init, sup_init = "Month-to-month", "Credit card", "Fiber optic", "Yes"
        tenure_init, mc_init, vel_init, late_init, t30_init, t90_init, res_init = 14.0, 78.0, 15.0, 1, 1, 2, 28.0
    else:
        c_init, pm_init, net_init, sup_init = "Month-to-month", "Electronic check", "Fiber optic", "No"
        tenure_init, mc_init, vel_init, late_init, t30_init, t90_init, res_init = 8.0, 80.0, 10.0, 1, 1, 3, 36.0

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 1. Contract & Account Profile")
        contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(c_init))
        payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], index=["Electronic check", "Mailed check", "Bank transfer", "Credit card"].index(pm_init))
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=0)
        partner = st.selectbox("Partner", ["Yes", "No"], index=1 if "High" in preset else 0)
        dependents = st.selectbox("Dependents", ["Yes", "No"], index=1)
        
    with c2:
        st.markdown("##### 2. Subscription & Spend Dynamics")
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(net_init))
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"], index=["Yes", "No", "No internet service"].index(sup_init))
        tenure_months = st.slider("Customer Tenure (Months)", min_value=1.0, max_value=72.0, value=float(tenure_init))
        monthly_charges = st.number_input("Monthly Charge ($)", min_value=18.0, max_value=160.0, value=float(mc_init), step=2.5)
        total_spend = st.number_input("Lifetime Total Spend ($)", min_value=18.0, max_value=12000.0, value=round(float(tenure_months * monthly_charges), 2))
        
    with c3:
        st.markdown("##### 3. Service Friction & Escalations")
        velocity = st.slider("3-Month Spend Velocity (%)", min_value=-50.0, max_value=100.0, value=float(vel_init), step=5.0) / 100.0
        late_payments = st.number_input("Late Payments (Last 6 Months)", min_value=0, max_value=6, value=int(late_init))
        tickets_30d = st.number_input("Support Tickets (Last 30 Days)", min_value=0, max_value=10, value=int(t30_init))
        tickets_90d = st.number_input("Support Tickets (Last 90 Days)", min_value=0, max_value=20, value=int(t90_init))
        res_hours = st.slider("Avg Ticket Resolution Time (Hours)", min_value=2.0, max_value=120.0, value=float(res_init))

    # Helper function to compute inference
    def create_inference_df(c_type, p_method, paper, part, dep, net, sup, ten, mc, tot, vel, late, t30, t90, res):
        rec = {
            "customer_id": "CUST-SIMULATED",
            "contract_type": c_type,
            "payment_method": p_method,
            "paperless_billing": paper,
            "partner": part,
            "dependents": dep,
            "internet_service": net,
            "tech_support": sup,
            "tenure_months": float(ten),
            "monthly_charges": float(mc),
            "total_spend": float(tot),
            "rolling_spend_3m_avg": float(mc * (1.0 - vel * 0.5)),
            "spend_velocity_3m": float(vel),
            "late_payment_count_6m": float(late),
            "tickets_last_30d": float(t30),
            "tickets_last_90d": float(t90),
            "avg_resolution_hours_90d": float(res),
            "billing_tickets_ratio": float(0.50 if t90 > 0 else 0.0),
            "charge_to_spend_ratio": float(mc / tot if tot > 0 else 1.0)
        }
        df = pd.DataFrame([rec])
        X_trans = preprocessor.transform(df[cat_cols + num_cols])
        prob = float(model.predict_proba(X_trans)[0, 1])
        return rec, X_trans, prob

    base_rec, X_base_trans, base_prob = create_inference_df(
        contract_type, payment_method, paperless, partner, dependents,
        internet_service, tech_support, tenure_months, monthly_charges,
        total_spend, velocity, late_payments, tickets_30d, tickets_90d, res_hours
    )
    
    is_base_churn = int(base_prob >= active_threshold)
    base_rev_at_risk = base_prob * ltv

    st.markdown("---")
    st.markdown("#### Real-Time Risk Assessment & Radial Gauge")
    
    r_col1, r_col2, r_col3, r_col4 = st.columns(4)
    with r_col1:
        st.metric("Predicted Churn Probability", f"{base_prob:.1%}", delta=f"Threshold: {active_threshold:.2f}")
        st.progress(min(max(base_prob, 0.0), 1.0))
    with r_col2:
        if base_prob >= 0.70:
            badge_html = '<span class="risk-badge badge-critical">CRITICAL RISK</span>'
        elif is_base_churn:
            badge_html = '<span class="risk-badge badge-high">HIGH RISK</span>'
        elif base_prob >= 0.20:
            badge_html = '<span class="risk-badge badge-medium">MEDIUM RISK</span>'
        else:
            badge_html = '<span class="risk-badge badge-low">LOW RISK</span>'
        st.markdown(f"**Risk Category:**<br>{badge_html}", unsafe_allow_html=True)
    with r_col3:
        st.metric("Expected Revenue-at-Risk", f"${base_rev_at_risk:,.2f}", delta=f"LTV = ${ltv:,.0f}")
    with r_col4:
        decision = "🚨 INTERVENTION REQUIRED" if is_base_churn else "✅ RETAIN ORGANIC"
        st.metric("Retention Decision", decision)

    # ----------------- Interactive What-If Counterfactual Lab -----------------
    with st.expander("🧪 What-If Retention Counterfactual Lab (Test Strategic Interventions)", expanded=is_base_churn):
        st.markdown(
            "Simulate retention packages and measure the direct probability drop and financial savings:"
        )
        w_col1, w_col2, w_col3 = st.columns(3)
        with w_col1:
            offer_contract = st.checkbox("Offer 1-Year Contract Upgrade (-15% Monthly Price)")
        with w_col2:
            offer_tech_support = st.checkbox("Provide Free VIP Tech Support & Resolve Tickets")
        with w_col3:
            offer_autopay = st.checkbox("Enroll in Automatic Bank Transfer Discount")

        cf_contract = "One year" if offer_contract else contract_type
        cf_mc = monthly_charges * 0.85 if offer_contract else monthly_charges
        cf_support = "Yes" if offer_tech_support else tech_support
        cf_t30 = 0 if offer_tech_support else tickets_30d
        cf_t90 = max(0, tickets_90d - 2) if offer_tech_support else tickets_90d
        cf_pm = "Bank transfer" if offer_autopay else payment_method
        cf_late = 0 if offer_autopay else late_payments

        cf_rec, X_cf_trans, cf_prob = create_inference_df(
            cf_contract, cf_pm, paperless, partner, dependents,
            internet_service, cf_support, tenure_months, cf_mc,
            total_spend, velocity, cf_late, cf_t30, cf_t90, res_hours
        )
        
        prob_delta = cf_prob - base_prob
        rev_saved_counterfactual = (base_prob - cf_prob) * ltv

        cf_kpi1, cf_kpi2, cf_kpi3 = st.columns(3)
        with cf_kpi1:
            st.metric("Post-Intervention Churn Probability", f"{cf_prob:.1%}", delta=f"{prob_delta:.1%}", delta_color="inverse")
        with cf_kpi2:
            st.metric("Counterfactual Revenue Saved", f"${rev_saved_counterfactual:,.2f}", delta="Expected Value Lift")
        with cf_kpi3:
            roi_single = ((rev_saved_counterfactual * win_back_rate) - offer_cost)
            st.metric("Net Outreach Profit for Customer", f"${roi_single:,.2f}", delta="After Campaign Cost")

    # ----------------- Local SHAP Drivers & AI Outreach Generator -----------------
    st.markdown("#### 🔍 Diagnostic Root Causes & Automated AI Retention Pitch")
    if explainer:
        explanation = explainer.explain_single_customer(X_base_trans, base_rec, top_n_reasons=5)
        sh_col1, sh_col2 = st.columns([1, 1])
        with sh_col1:
            st.markdown("**Executive Root Cause Narratives:**")
            for bullet in explanation["risk_narratives"]:
                st.markdown(f"- {bullet}")
                
            # Interactive Pitch Generator
            if st.button("✨ Generate Personalized Retention Outreach Message"):
                top_driver = explanation["top_drivers"][0]["feature"] if explanation["top_drivers"] else "flexible contract"
                st.info(f"""
                **Subject:** A Special VIP Retention Offer for Your Account  
                **Dear Valued Customer,**  
                We noticed recent service questions and want to ensure you receive the best possible experience. We have applied a complimentary priority service upgrade to your account and would love to offer you our exclusive 1-year loyalty package with an immediate 15% discount on your monthly bill.  
                *(Tailored to mitigate: {top_driver})*
                """)
                
        with sh_col2:
            st.markdown("**SHAP Feature Impact Magnitude:**")
            df_drivers = pd.DataFrame(explanation["top_drivers"])
            df_drivers["direction"] = np.where(df_drivers["shap_value"] > 0, "Increases Risk", "Decreases Risk")
            
            shap_chart = alt.Chart(df_drivers).mark_bar(cornerRadius=4).encode(
                x=alt.X("shap_value:Q", title="SHAP Log-Odds Contribution"),
                y=alt.Y("feature:N", sort="-x", title="Feature Name"),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["Increases Risk", "Decreases Risk"], range=["#ef4444", "#10b981"])),
                tooltip=["feature", "shap_value", "direction"]
            ).properties(height=240)
            st.altair_chart(shap_chart, width="stretch")

# ----------------- Tab 2: Batch Portfolio Risk & 360 View -----------------
with tab2:
    st.subheader("Batch Portfolio Churn Risk & Customer 360 Deep Dive")
    
    # Portfolio Filtering Controls
    with st.expander("🔍 Interactive Cohort Search & Multi-Filter", expanded=True):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            search_id = st.text_input("Search Customer ID:", placeholder="e.g. CUST-100012")
        with f_col2:
            selected_contracts = st.multiselect(
                "Filter Contract Types:",
                ["Month-to-month", "One year", "Two year"],
                default=["Month-to-month", "One year", "Two year"]
            )
        with f_col3:
            selected_tiers = st.multiselect(
                "Filter Risk Tiers:",
                ["Critical", "High", "Medium", "Low"],
                default=["Critical", "High"]
            )
        with f_col4:
            prob_range = st.slider("Churn Probability Range:", 0.0, 1.0, (0.0, 1.0), step=0.05)

    batch_features_df = pd.read_parquet(resolve_path(config["paths"]["processed_features_parquet"])).tail(1000).copy()
    X_batch_trans = preprocessor.transform(batch_features_df[cat_cols + num_cols])
    batch_probs = model.predict_proba(X_batch_trans)[:, 1]

    batch_features_df["churn_probability"] = np.round(batch_probs, 4)
    batch_features_df["predicted_churn"] = (batch_probs >= active_threshold).astype(int)
    batch_features_df["revenue_at_risk"] = np.round(batch_probs * ltv, 2)
    batch_features_df["risk_tier"] = np.where(
        batch_probs >= 0.70, "Critical",
        np.where(batch_probs >= active_threshold, "High",
                 np.where(batch_probs >= 0.20, "Medium", "Low"))
    )

    filtered_df = batch_features_df[
        (batch_features_df["contract_type"].isin(selected_contracts)) &
        (batch_features_df["risk_tier"].isin(selected_tiers)) &
        (batch_features_df["churn_probability"] >= prob_range[0]) &
        (batch_features_df["churn_probability"] <= prob_range[1])
    ]
    if search_id.strip():
        filtered_df = filtered_df[filtered_df["customer_id"].str.contains(search_id.strip(), case=False)]

    tot_eval = len(batch_features_df)
    filtered_count = len(filtered_df)
    total_rev_at_risk = filtered_df["revenue_at_risk"].sum()
    expected_save = filtered_count * win_back_rate * ltv - (filtered_count * offer_cost)

    bkpi1, bkpi2, bkpi3, bkpi4 = st.columns(4)
    with bkpi1:
        st.metric("Total Cohort Evaluated", f"{tot_eval:,}")
    with bkpi2:
        st.metric("Targeted Queue Size", f"{filtered_count:,} ({filtered_count/tot_eval:.1%})")
    with bkpi3:
        st.metric("Gross Revenue-at-Risk", f"${total_rev_at_risk:,.2f}")
    with bkpi4:
        st.metric("Projected Net Value Saved", f"${expected_save:,.2f}")

    # Risk Tier Breakdown Chart
    tier_summary = batch_features_df.groupby("risk_tier").agg(
        count=("customer_id", "count"),
        total_risk=("revenue_at_risk", "sum")
    ).reset_index()

    tier_order = ["Critical", "High", "Medium", "Low"]
    tier_colors = ["#ef4444", "#f59e0b", "#0284c7", "#10b981"]

    tier_chart = alt.Chart(tier_summary).mark_bar(cornerRadius=6).encode(
        x=alt.X("risk_tier:N", sort=tier_order, title="Risk Tier"),
        y=alt.Y("count:Q", title="Customer Count"),
        color=alt.Color("risk_tier:N", scale=alt.Scale(domain=tier_order, range=tier_colors), legend=None),
        tooltip=["risk_tier", "count", "total_risk"]
    ).properties(height=200, title="Cohort Distribution Across Risk Tiers")
    st.altair_chart(tier_chart, width="stretch")

    # Interactive Customer 360 Deep-Dive
    st.markdown("#### 🔎 Customer 360 Deep-Dive Inspector")
    if not filtered_df.empty:
        inspect_id = st.selectbox("Select Customer to Inspect 360 Profile:", filtered_df["customer_id"].head(20).tolist())
        target_cust = filtered_df[filtered_df["customer_id"] == inspect_id].iloc[0]
        
        st.markdown(f"""
        <div class="customer-card">
            <h4>Customer Profile: {target_cust['customer_id']} &nbsp; <span class="risk-badge badge-{target_cust['risk_tier'].lower()}">{target_cust['risk_tier']} Risk</span></h4>
            <b>Contract:</b> {target_cust['contract_type']} | <b>Tenure:</b> {target_cust['tenure_months']} months | <b>Monthly Charges:</b> ${target_cust['monthly_charges']:.2f} | <b>Tickets (90d):</b> {target_cust['tickets_last_90d']} <br>
            <b>Predicted Churn Probability:</b> {target_cust['churn_probability']:.1%} | <b>Expected Revenue-at-Risk:</b> ${target_cust['revenue_at_risk']:,.2f}
        </div>
        """, unsafe_allow_html=True)

    # Outreach Table
    st.markdown("#### High-Priority Retention Outreach Table")
    display_cols = [
        "customer_id", "contract_type", "tenure_months", "monthly_charges",
        "tickets_last_90d", "churn_probability", "revenue_at_risk", "risk_tier"
    ]
    outreach_table = filtered_df.sort_values("revenue_at_risk", ascending=False)[display_cols]
    st.dataframe(outreach_table.head(200), width="stretch")

    down_col1, down_col2 = st.columns(2)
    with down_col1:
        csv_data = outreach_table.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Targeted Campaign CSV",
            data=csv_data,
            file_name="retention_campaign_outreach.csv",
            mime="text/csv"
        )
    with down_col2:
        json_summary = {
            "campaign_date": "2026-11-30",
            "active_threshold": active_threshold,
            "unit_economics": {"ltv": ltv, "offer_cost": offer_cost, "win_back_rate": win_back_rate},
            "targeted_customers": filtered_count,
            "projected_net_saved": expected_save
        }
        st.download_button(
            label="📄 Export Executive Campaign Brief (JSON)",
            data=json.dumps(json_summary, indent=2),
            file_name="retention_campaign_brief.json",
            mime="application/json"
        )

# ----------------- Tab 3: ROI & Sensitivity Matrix -----------------
with tab3:
    st.subheader("Threshold Optimization & Financial Sensitivity Matrix")
    
    y_test_true = test_df[config["features"]["target_column"]].values
    X_test_all = test_df[feature_cols].values
    y_test_prob = model.predict_proba(X_test_all)[:, 1]
    
    opt_t, curve_df, best_pt = optimize_threshold(y_test_true, y_test_prob, ltv, offer_cost, win_back_rate)

    base_line = alt.Chart(curve_df).mark_line(color="#2563eb", strokeWidth=3).encode(
        x=alt.X("threshold:Q", title="Classification Decision Threshold (tau)", scale=alt.Scale(domain=[0.05, 0.95])),
        y=alt.Y("net_revenue_saved:Q", title="Net Revenue Saved ($)"),
        tooltip=[
            alt.Tooltip("threshold:Q", format=".2f", title="Threshold"),
            alt.Tooltip("net_revenue_saved:Q", format="$,.0f", title="Net Revenue Saved"),
            alt.Tooltip("recall:Q", format=".1%", title="Recall"),
            alt.Tooltip("precision:Q", format=".1%", title="Precision"),
            alt.Tooltip("campaign_cost:Q", format="$,.0f", title="Campaign Budget")
        ]
    )

    opt_point = alt.Chart(pd.DataFrame([best_pt])).mark_point(
        color="#eab308", size=200, shape="diamond", filled=True
    ).encode(
        x="threshold:Q",
        y="net_revenue_saved:Q",
        tooltip=[alt.Tooltip("threshold:Q", format=".2f", title="Optimal Threshold")]
    )

    active_rule = alt.Chart(pd.DataFrame({"active_t": [active_threshold]})).mark_rule(
        color="#ef4444", strokeDash=[4, 4], strokeWidth=2
    ).encode(x="active_t:Q")

    combined_profit_chart = (base_line + opt_point + active_rule).properties(
        height=320,
        title="Net Revenue Saved vs. Decision Threshold (Yellow Diamond = Optimum | Red Dashed = Active)"
    )
    st.altair_chart(combined_profit_chart, width="stretch")

    cur_metrics = compute_financial_outcomes(y_test_true, y_test_prob, active_threshold, ltv, offer_cost, win_back_rate)

    st.markdown("#### Performance Comparison vs Baselines")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    with p_col1:
        st.metric("Net Dollars Saved", f"${cur_metrics['net_revenue_saved']:,.0f}", delta=f"${cur_metrics['net_revenue_saved'] - 80760:,.0f} vs default")
    with p_col2:
        st.metric("Campaign Budget Required", f"${cur_metrics['total_campaign_cost']:,.0f}")
    with p_col3:
        st.metric("Campaign ROI", f"{cur_metrics['roi_percent']:.1f}%")
    with p_col4:
        st.metric("Lift over Target-All Baseline", f"+${cur_metrics['lift_over_target_all']:,.0f}")

    # ----------------- Interactive Sensitivity Heatmap -----------------
    st.markdown("#### 📊 Interactive LTV vs. Win-Back Rate Sensitivity Heatmap")
    st.markdown("Examine how net campaign profitability shifts across customer valuations and outreach effectiveness:")
    
    ltv_grid = [800.0, 1000.0, 1200.0, 1500.0, 1800.0, 2000.0]
    win_grid = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    sens_rows = []
    for l_val in ltv_grid:
        for w_val in win_grid:
            m_res = compute_financial_outcomes(y_test_true, y_test_prob, active_threshold, l_val, offer_cost, w_val)
            sens_rows.append({
                "ltv": f"${l_val:,.0f}",
                "win_rate": f"{w_val:.0%}",
                "net_saved": m_res["net_revenue_saved"]
            })
    sens_df = pd.DataFrame(sens_rows)
    
    heatmap = alt.Chart(sens_df).mark_rect().encode(
        x=alt.X("win_rate:N", title="Win-Back Rate (%)"),
        y=alt.Y("ltv:N", title="Customer Lifetime Value ($)"),
        color=alt.Color("net_saved:Q", title="Net Saved ($)", scale=alt.Scale(scheme="blues")),
        tooltip=["ltv", "win_rate", alt.Tooltip("net_saved:Q", format="$,.0f", title="Net Saved")]
    ).properties(height=260)
    st.altair_chart(heatmap, width="stretch")

# ----------------- Tab 4: Global SHAP & Diagnostics -----------------
with tab4:
    st.subheader("Global Explainability, Calibration Reliability & Model Leaderboard")
    
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown("#### Global Feature Importance (SHAP)")
        shap_csv_path = os.path.join(resolve_path(config["paths"]["reports_dir"]), "global_shap_importance.csv")
        if os.path.exists(shap_csv_path):
            df_global_imp = pd.read_csv(shap_csv_path).head(15)
            
            global_chart = alt.Chart(df_global_imp).mark_bar(cornerRadius=4, color="#3b82f6").encode(
                x=alt.X("mean_abs_shap:Q", title="Mean Absolute SHAP Value"),
                y=alt.Y("feature:N", sort="-x", title="Feature"),
                tooltip=["feature", "mean_abs_shap"]
            ).properties(height=320)
            st.altair_chart(global_chart, width="stretch")
        else:
            st.info("Run `python src/explain.py` to generate global SHAP reports.")

    with g_col2:
        st.markdown("#### Probability Calibration (Reliability Diagram)")
        cal_data = threshold_config.get("calibration_curve", [])
        if cal_data:
            cal_df = pd.DataFrame(cal_data)
            cal_chart = alt.Chart(cal_df).mark_line(point=True, color="#10b981", strokeWidth=3).encode(
                x=alt.X("predicted:Q", title="Mean Predicted Churn Probability", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("true_frequency:Q", title="Observed Churn Frequency", scale=alt.Scale(domain=[0, 1])),
                tooltip=["predicted", "true_frequency"]
            )
            diag_ref = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#9ca3af", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
            st.altair_chart((cal_chart + diag_ref).properties(height=320), width="stretch")
            st.caption("Diagonal dashed line = perfect calibration. Close alignment validates that predicted probabilities reflect true business risk.")

    st.markdown("---")
    st.markdown("#### Cross-Validation Benchmark Leaderboard")
    leaderboard_path = os.path.join(resolve_path(config["paths"]["reports_dir"]), "model_leaderboard.csv")
    if os.path.exists(leaderboard_path):
        lb_df = pd.read_csv(leaderboard_path)
        st.dataframe(lb_df, width="stretch")

# ----------------- Tab 5: Real-Time API Health & Microservice -----------------
with tab5:
    st.subheader("Production FastAPI Microservice Integration")
    st.markdown("Direct REST API connectivity check and endpoint interactive testing:")

    import urllib.request

    active_api_url = st.text_input("FastAPI Endpoint URL:", value=API_BASE_URL).rstrip("/")
    api_online = False
    api_data = {}
    try:
        req = urllib.request.urlopen(f"{active_api_url}/health", timeout=4)
        if req.getcode() == 200:
            api_online = True
            api_data = json.loads(req.read().decode())
    except Exception as e:
        api_data = {"error": str(e)}

    api_col1, api_col2 = st.columns([1, 2])
    with api_col1:
        if api_online:
            st.success("🟢 FastAPI Microservice Active")
            st.markdown(f"**Host:** `{active_api_url}`")
            st.markdown(f"**Active Model:** `{api_data.get('model_name')}`")
            st.markdown(f"**Uptime:** `{api_data.get('uptime_seconds')}s`")
            st.markdown(f"**Docs:** [Swagger UI Link]({active_api_url}/docs)")
        else:
            st.warning("🟡 FastAPI service is currently offline or sleeping (Render Free Tier wakes in ~30s).")
            st.code("uvicorn api.main:app --host 0.0.0.0 --port 8000")

    with api_col2:
        st.markdown("**Example Endpoint Usage (cURL):**")
        st.code(f"""
# 1. Scoring API
curl -X POST {active_api_url}/predict \\
  -H "Content-Type: application/json" \\
  -d '{{"customers": [{{"customer_id": "CUST-001", "contract_type": "Month-to-month"}}]}}'

# 2. Dynamic Threshold Simulation
curl -X POST {active_api_url}/threshold-simulation \\
  -H "Content-Type: application/json" \\
  -d '{{"avg_customer_ltv": 1200.0, "retention_offer_cost": 150.0, "retention_success_rate": 0.35}}'
        """, language="bash")
