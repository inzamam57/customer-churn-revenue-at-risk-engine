"""
Model training and experiment tracking with MLflow.
Trains:
1. Baseline: Logistic Regression (L2 regularized, balanced class weights)
2. Gradient Boosted Trees: XGBoost
3. Gradient Boosted Trees: LightGBM

Performs Stratified Cross-Validation on training data, validates on held-out validation set,
logs metrics/parameters to MLflow, and serializes the top-performing model.
"""

import os
import yaml
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def evaluate_fold_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute standard classification quality and calibration metrics."""
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    loss = float(log_loss(y_true, y_prob))
    y_pred_default = (y_prob >= 0.5).astype(int)
    f1 = float(f1_score(y_true, y_pred_default))
    
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "log_loss": loss,
        "f1_at_0.5": f1
    }

def cross_validate_model(model_cls, model_params, X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42):
    """Run Stratified K-Fold Cross Validation and calculate mean and std of metrics."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]
        
        clf = model_cls(**model_params)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_va)[:, 1]
        
        metrics = evaluate_fold_predictions(y_va, probs)
        fold_metrics.append(metrics)
        
    metrics_summary = {}
    for key in fold_metrics[0].keys():
        values = [m[key] for m in fold_metrics]
        metrics_summary[f"cv_{key}_mean"] = float(np.mean(values))
        metrics_summary[f"cv_{key}_std"] = float(np.std(values))
        
    return metrics_summary

def run_training_pipeline(config_path: str = "config.yaml"):
    cfg = load_config(config_path)
    
    # Setup MLflow
    mlflow_uri = cfg["mlflow"]["tracking_uri"]
    exp_name = cfg["mlflow"]["experiment_name"]
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(exp_name)
    
    # Load processed splits
    train_df = pd.read_parquet(cfg["paths"]["processed_train_parquet"])
    val_df = pd.read_parquet(cfg["paths"]["processed_val_parquet"])
    
    target_col = cfg["features"]["target_column"]
    id_col = cfg["features"]["id_column"]
    
    feature_cols = [c for c in train_df.columns if c not in [id_col, target_col]]
    
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    
    X_val = val_df[feature_cols].values
    y_val = val_df[target_col].values
    
    seed = cfg["project"]["random_seed"]
    cv_folds = cfg["training"]["cv_folds"]
    
    models_to_train = {
        "LogisticRegression_Baseline": {
            "class": LogisticRegression,
            "params": {
                "C": 1.0,
                "solver": "lbfgs",
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": seed
            }
        },
        "XGBoost_Classifier": {
            "class": XGBClassifier,
            "params": {
                "n_estimators": 160,
                "max_depth": 4,
                "learning_rate": 0.06,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "eval_metric": "logloss",
                "random_state": seed
            }
        },
        "LightGBM_Classifier": {
            "class": LGBMClassifier,
            "params": {
                "n_estimators": 160,
                "max_depth": 4,
                "learning_rate": 0.06,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "verbose": -1,
                "random_state": seed
            }
        }
    }
    
    leaderboard = []
    trained_estimators = {}
    
    for name, spec in models_to_train.items():
        print(f"\n--- Training {name} ---")
        with mlflow.start_run(run_name=name):
            # 1. Log hyperparameters
            mlflow.log_params(spec["params"])
            mlflow.log_param("model_name", name)
            mlflow.log_param("cv_folds", cv_folds)
            
            # 2. Stratified CV
            cv_metrics = cross_validate_model(spec["class"], spec["params"], X_train, y_train, n_splits=cv_folds, seed=seed)
            mlflow.log_metrics(cv_metrics)
            print(f"CV PR-AUC: {cv_metrics['cv_pr_auc_mean']:.4f} (+/- {cv_metrics['cv_pr_auc_std']:.4f}) | CV ROC-AUC: {cv_metrics['cv_roc_auc_mean']:.4f}")
            
            # 3. Train on full train split and evaluate on Validation split
            clf = spec["class"](**spec["params"])
            clf.fit(X_train, y_train)
            val_probs = clf.predict_proba(X_val)[:, 1]
            val_metrics = evaluate_fold_predictions(y_val, val_probs)
            
            # Prefix val metrics
            val_log = {f"val_{k}": v for k, v in val_metrics.items()}
            mlflow.log_metrics(val_log)
            print(f"Validation PR-AUC: {val_metrics['pr_auc']:.4f} | Validation ROC-AUC: {val_metrics['roc_auc']:.4f} | Brier: {val_metrics['brier_score']:.4f}")
            
            # Log model artifact to MLflow using cloudpickle serialization
            try:
                mlflow.sklearn.log_model(clf, name=name, serialization_format="cloudpickle")
            except Exception:
                # Fallback to logging pickled model artifact directly
                import tempfile
                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_model_file = os.path.join(tmpdir, f"{name}.joblib")
                    joblib.dump(clf, tmp_model_file)
                    mlflow.log_artifact(tmp_model_file, artifact_path="models")
            
            leaderboard.append({
                "model_name": name,
                "cv_pr_auc": cv_metrics["cv_pr_auc_mean"],
                "cv_roc_auc": cv_metrics["cv_roc_auc_mean"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_brier_score": val_metrics["brier_score"],
                "val_f1": val_metrics["f1_at_0.5"],
                "run_id": mlflow.active_run().info.run_id
            })
            trained_estimators[name] = clf
            
    leaderboard_df = pd.DataFrame(leaderboard).sort_values("val_pr_auc", ascending=False)
    print("\n================= MODEL LEADERBOARD =================")
    print(leaderboard_df.to_string(index=False))
    
    # Select best model based on PR-AUC
    best_row = leaderboard_df.iloc[0]
    best_model_name = best_row["model_name"]
    best_clf = trained_estimators[best_model_name]
    
    print(f"\n[WINNER] Selected Best Model: {best_model_name} (Val PR-AUC: {best_row['val_pr_auc']:.4f})")
    
    # Save best model to disk
    models_dir = cfg["paths"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)
    best_model_path = cfg["paths"]["best_model_path"]
    
    joblib.dump({
        "model": best_clf,
        "model_name": best_model_name,
        "feature_names": feature_cols,
        "val_metrics": {
            "pr_auc": float(best_row["val_pr_auc"]),
            "roc_auc": float(best_row["val_roc_auc"]),
            "brier_score": float(best_row["val_brier_score"])
        },
        "run_id": best_row["run_id"]
    }, best_model_path)
    print(f"[OK] Saved production model bundle to {best_model_path}")
    
    # Save all candidate models bundle for interactive comparison
    all_models_path = os.path.join(models_dir, "all_models.joblib")
    joblib.dump({
        "models": trained_estimators,
        "feature_names": feature_cols,
        "leaderboard": leaderboard_df.to_dict(orient="records")
    }, all_models_path)
    print(f"[OK] Saved candidate models bundle to {all_models_path}")

    # Save leaderboard CSV report
    reports_dir = cfg["paths"]["reports_dir"]
    os.makedirs(reports_dir, exist_ok=True)
    leaderboard_df.to_csv(os.path.join(reports_dir, "model_leaderboard.csv"), index=False)
    
    return best_model_name, best_clf, leaderboard_df

if __name__ == "__main__":
    run_training_pipeline()
