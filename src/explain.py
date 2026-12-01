"""
SHAP Explainability Module for Churn & Revenue-at-Risk.
Features:
1. Calculates global SHAP feature importances.
2. Computes exact per-customer SHAP attribution vectors.
3. Automatically maps technical numerical/categorical SHAP values into
   intuitive, executive-ready diagnostic driver narratives for Retention/CS teams.
"""

import os
import yaml
import joblib
import shap
import numpy as np
import pandas as pd
from typing import Dict, Any, List

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class ChurnExplainer:
    def __init__(self, model, feature_names: List[str], background_data: np.ndarray = None):
        self.model = model
        self.feature_names = feature_names
        
        # Select appropriate explainer based on model type
        model_cls_name = model.__class__.__name__
        if "XGB" in model_cls_name or "LGBM" in model_cls_name or "RandomForest" in model_cls_name:
            self.explainer = shap.TreeExplainer(model)
            self.is_tree = True
        else:
            # Linear model / general explainer
            # Sample background data for efficiency if large
            bg = background_data if background_data is not None else np.zeros((10, len(feature_names)))
            if len(bg) > 100:
                bg = shap.sample(bg, 100)
            self.explainer = shap.LinearExplainer(model, bg)
            self.is_tree = False
            
    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values array for given feature matrix."""
        shap_vals = self.explainer.shap_values(X)
        # Handle multi-class / binary list outputs
        if isinstance(shap_vals, list):
            return shap_vals[1]
        elif isinstance(shap_vals, np.ndarray) and len(shap_vals.shape) == 3:
            return shap_vals[:, :, 1]
        return shap_vals

    def get_global_feature_importance(self, X: np.ndarray, top_k: int = 15) -> pd.DataFrame:
        """Calculates global mean absolute SHAP value per feature."""
        shap_vals = self.compute_shap_values(X)
        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        
        df_imp = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": mean_abs_shap
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        
        return df_imp.head(top_k)

    def explain_single_customer(
        self,
        customer_row_transformed: np.ndarray,
        customer_row_raw: Dict[str, Any],
        top_n_reasons: int = 4
    ) -> Dict[str, Any]:
        """
        Generates individual SHAP explanation breakdown and human-readable risk reasons.
        """
        if len(customer_row_transformed.shape) == 1:
            customer_row_transformed = customer_row_transformed.reshape(1, -1)
            
        shap_vals = self.compute_shap_values(customer_row_transformed)[0]
        
        # Predict probability
        prob = float(self.model.predict_proba(customer_row_transformed)[0, 1])
        
        # Rank features by contribution towards churn (positive SHAP = pushes toward churn)
        ranked_indices = np.argsort(-shap_vals)
        
        top_drivers = []
        for idx in ranked_indices[:top_n_reasons]:
            fname = self.feature_names[idx]
            s_val = float(shap_vals[idx])
            top_drivers.append({
                "feature": fname,
                "shap_value": round(s_val, 4),
                "direction": "Pushes toward Churn" if s_val > 0 else "Protects against Churn"
            })
            
        # Translate to natural business narratives
        human_narratives = self._generate_business_narratives(customer_row_raw, shap_vals)
        
        return {
            "churn_probability": round(prob, 4),
            "top_drivers": top_drivers,
            "risk_narratives": human_narratives
        }
        
    def _generate_business_narratives(self, raw: Dict[str, Any], shap_vals: np.ndarray) -> List[str]:
        """Translates raw customer attributes + feature weights into actionable bullets."""
        narratives = []
        
        # Contract risk
        contract = raw.get("contract_type", "")
        if contract == "Month-to-month":
            narratives.append("High commitment volatility: Customer is on a flexible Month-to-Month plan.")
        elif contract == "Two year":
            narratives.append("Favorable retention anchor: Customer is secured on a Two-Year agreement.")
            
        # Support ticket friction
        tix_30 = raw.get("tickets_last_30d", 0)
        tix_90 = raw.get("tickets_last_90d", 0)
        if tix_30 >= 2 or tix_90 >= 3:
            narratives.append(f"Escalated friction: Customer logged {tix_30} tickets in the last 30d ({tix_90} in 90d).")
            
        # Tech support absence
        tech = raw.get("tech_support", "")
        net = raw.get("internet_service", "")
        if net == "Fiber optic" and tech == "No":
            narratives.append("Vulnerable bundle: Fiber Optic internet without premium Tech Support.")
            
        # Spend volatility / creep
        velocity = raw.get("spend_velocity_3m", 0.0)
        if velocity > 0.15:
            narratives.append(f"Bill shock: 3-month spending spiked by {velocity:.1%}.")
            
        # Payment friction
        pm = raw.get("payment_method", "")
        late = raw.get("late_payment_count_6m", 0)
        if pm == "Electronic check" or late >= 1:
            narratives.append(f"Billing friction: Paying via Electronic Check with {late} late payments in 6 months.")
            
        # Low tenure
        tenure = raw.get("tenure_months", 0)
        if tenure <= 6:
            narratives.append(f"Onboarding drop-off window: Early lifecycle customer (tenure {tenure} months).")
            
        if not narratives:
            narratives.append("Normal usage patterns with steady account tenure and low dispute activity.")
            
        return narratives

def build_and_save_explainer(config_path: str = "config.yaml") -> ChurnExplainer:
    cfg = load_config(config_path)
    
    # Load model and preprocessor
    best_model_bundle = joblib.load(cfg["paths"]["best_model_path"])
    model = best_model_bundle["model"]
    feature_names = best_model_bundle["feature_names"]
    
    # Background data from train set
    train_df = pd.read_parquet(cfg["paths"]["processed_train_parquet"])
    X_train = train_df[feature_names].values
    
    explainer = ChurnExplainer(model, feature_names, background_data=X_train)
    
    # Calculate and save global importance
    test_df = pd.read_parquet(cfg["paths"]["processed_test_parquet"])
    X_test = test_df[feature_names].values
    
    global_imp = explainer.get_global_feature_importance(X_test, top_k=20)
    reports_dir = cfg["paths"]["reports_dir"]
    os.makedirs(reports_dir, exist_ok=True)
    global_imp.to_csv(os.path.join(reports_dir, "global_shap_importance.csv"), index=False)
    
    print("\n================= TOP GLOBAL SHAP DRIVERS =================")
    print(global_imp.to_string(index=False))
    
    # Save explainer bundle with standard serializable components
    explainer_path = os.path.join(cfg["paths"]["models_dir"], "shap_explainer.joblib")
    joblib.dump({
        "model": model,
        "feature_names": feature_names,
        "background_sample": X_train[:50],
        "global_importance": global_imp
    }, explainer_path)
    print(f"\n[OK] Saved SHAP explainer bundle to {explainer_path}")
    
    return explainer

if __name__ == "__main__":
    build_and_save_explainer()
