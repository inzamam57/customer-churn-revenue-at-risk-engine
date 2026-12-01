"""
Threshold optimization and financial ROI evaluation module.
Calculates:
1. Standard ML evaluation metrics: Precision, Recall, F1, ROC-AUC, PR-AUC, Brier Score.
2. Business Economic Optimization:
   - Maximizes Net Expected Value Saved vs. No-Intervention and Target-All baselines.
   - Evaluates over a grid of thresholds [0.01 to 0.99].
   - Exports optimal threshold configuration to models/threshold_config.json.
"""

import os
import json
import yaml
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.calibration import calibration_curve

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def compute_financial_outcomes(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    ltv: float = 1200.0,
    offer_cost: float = 150.0,
    success_rate: float = 0.35
) -> Dict[str, Any]:
    """
    Computes exact financial impact and confusion matrix metrics for a given classification threshold.
    
    Economics:
      - TP: Churner targeted. Expected value saved = (success_rate * ltv) - offer_cost.
      - FP: Non-churner unnecessarily targeted. Cost incurred = -offer_cost.
      - FN: Churner missed. Opportunity cost (no proactive revenue saved).
      - TN: Loyal customer left alone. Cost = 0.
    """
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    # Financial calculations
    expected_gain_per_tp = (success_rate * ltv) - offer_cost
    cost_per_fp = offer_cost
    
    net_revenue_saved = (tp * expected_gain_per_tp) - (fp * cost_per_fp)
    total_campaign_cost = (tp + fp) * offer_cost
    gross_revenue_retained = tp * success_rate * ltv
    roi_percent = (net_revenue_saved / total_campaign_cost * 100.0) if total_campaign_cost > 0 else 0.0
    
    # Baseline comparison: No intervention (0 cost, 0 saved)
    # Baseline comparison: Target everyone (threshold = 0.0)
    total_positives = int(np.sum(y_true == 1))
    total_negatives = int(np.sum(y_true == 0))
    target_all_saved = (total_positives * expected_gain_per_tp) - (total_negatives * cost_per_fp)
    
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    return {
        "threshold": round(float(threshold), 3),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "targeted_customers": int(tp + fp),
        "targeted_percent": round(float((tp + fp) / len(y_true) * 100.0), 2),
        "total_campaign_cost": round(float(total_campaign_cost), 2),
        "gross_revenue_retained": round(float(gross_revenue_retained), 2),
        "net_revenue_saved": round(float(net_revenue_saved), 2),
        "net_revenue_per_customer": round(float(net_revenue_saved / len(y_true)), 2),
        "roi_percent": round(float(roi_percent), 2),
        "target_all_baseline_saved": round(float(target_all_saved), 2),
        "lift_over_target_all": round(float(net_revenue_saved - target_all_saved), 2)
    }

def optimize_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ltv: float,
    offer_cost: float,
    success_rate: float
) -> Tuple[float, pd.DataFrame, Dict[str, Any]]:
    """Sweeps threshold grid to find profit-maximizing decision boundary."""
    thresholds = np.linspace(0.01, 0.99, 99)
    curve_records = []
    
    for t in thresholds:
        metrics = compute_financial_outcomes(y_true, y_prob, t, ltv, offer_cost, success_rate)
        curve_records.append(metrics)
        
    curve_df = pd.DataFrame(curve_records)
    best_row = curve_df.loc[curve_df["net_revenue_saved"].idxmax()]
    optimal_threshold = float(best_row["threshold"])
    
    return optimal_threshold, curve_df, best_row.to_dict()

def evaluate_test_set(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    
    # Load model bundle and preprocessed test set
    best_model_bundle = joblib.load(cfg["paths"]["best_model_path"])
    model = best_model_bundle["model"]
    feature_cols = best_model_bundle["feature_names"]
    
    test_df = pd.read_parquet(cfg["paths"]["processed_test_parquet"])
    target_col = cfg["features"]["target_column"]
    
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values
    
    # Predict probabilities
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # ML Quality Metrics
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    brier = float(brier_score_loss(y_test, y_prob))
    
    # Business Economic Constants
    ltv = float(cfg["business_economics"]["avg_customer_ltv"])
    offer_cost = float(cfg["business_economics"]["retention_offer_cost"])
    success_rate = float(cfg["business_economics"]["retention_success_rate"])
    
    print("\n================= TEST SET EVALUATION =================")
    print(f"Model: {best_model_bundle['model_name']}")
    print(f"Test Samples: {len(y_test)} (Churn Rate: {y_test.mean():.2%})")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print(f"Brier Score (Calibration): {brier:.4f}")
    
    # Find Optimal Business Threshold
    optimal_t, curve_df, best_economics = optimize_threshold(y_test, y_prob, ltv, offer_cost, success_rate)
    
    # Also evaluate default 0.50 threshold for direct contrast
    default_economics = compute_financial_outcomes(y_test, y_prob, 0.50, ltv, offer_cost, success_rate)
    
    print("\n================= BUSINESS THRESHOLD OPTIMIZATION =================")
    print(f"Assumptions: LTV = ${ltv:,.2f} | Offer Cost = ${offer_cost:,.2f} | Win-back Rate = {success_rate:.0%}")
    print(f"\n[Default Threshold 0.50]:")
    print(f" - Precision: {default_economics['precision']:.2%} | Recall: {default_economics['recall']:.2%} | F1: {default_economics['f1']:.4f}")
    print(f" - Customers Targeted: {default_economics['targeted_customers']} ({default_economics['targeted_percent']}%)")
    print(f" - Campaign Cost: ${default_economics['total_campaign_cost']:,.2f}")
    print(f" - Net Revenue Saved: ${default_economics['net_revenue_saved']:,.2f}")
    
    print(f"\n[Optimal Economic Threshold {optimal_t:.2f}]:")
    print(f" - Precision: {best_economics['precision']:.2%} | Recall: {best_economics['recall']:.2%} | F1: {best_economics['f1']:.4f}")
    print(f" - Customers Targeted: {best_economics['targeted_customers']} ({best_economics['targeted_percent']}%)")
    print(f" - Campaign Cost: ${best_economics['total_campaign_cost']:,.2f}")
    print(f" - Net Revenue Saved: ${best_economics['net_revenue_saved']:,.2f}")
    print(f" - Net Dollar Lift vs Default 0.50: +${(best_economics['net_revenue_saved'] - default_economics['net_revenue_saved']):,.2f}")
    print(f" - Net Dollar Lift vs Target All:   +${best_economics['lift_over_target_all']:,.2f}")
    
    # Save results
    reports_dir = cfg["paths"]["reports_dir"]
    os.makedirs(reports_dir, exist_ok=True)
    curve_df.to_csv(os.path.join(reports_dir, "threshold_profit_curve.csv"), index=False)
    
    # Calibration Curve points
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    calibration_data = [{"predicted": float(p), "true_frequency": float(t)} for p, t in zip(prob_pred, prob_true)]
    
    threshold_config = {
        "model_name": best_model_bundle["model_name"],
        "optimal_threshold": optimal_t,
        "default_threshold": 0.50,
        "ml_metrics": {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4)
        },
        "economic_assumptions": {
            "avg_customer_ltv": ltv,
            "retention_offer_cost": offer_cost,
            "retention_success_rate": success_rate
        },
        "optimal_economics": best_economics,
        "default_economics": default_economics,
        "calibration_curve": calibration_data
    }
    
    out_config_path = cfg["paths"]["threshold_config_path"]
    with open(out_config_path, "w") as f:
        json.dump(threshold_config, f, indent=2)
    print(f"\n[OK] Saved threshold configuration and business economics to {out_config_path}")
    
    return threshold_config

if __name__ == "__main__":
    evaluate_test_set()
