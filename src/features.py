"""
Leakage-Free Feature Engineering & Preprocessing Pipeline.
Guarantees:
1. Stratified train/val/test split occurs BEFORE fitting any transformer, imputer, or encoder.
2. Transformers fit strictly on training set only and save to models/preprocessor.joblib.
3. Post-churn and future-window data are strictly excluded.
"""

import os
import yaml
import joblib
import pandas as pd
from typing import Tuple, List, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def build_preprocessor_pipeline(categorical_cols: List[str], numerical_cols: List[str]) -> ColumnTransformer:
    """
    Constructs a ColumnTransformer that imputes and scales numerical features,
    and imputes and one-hot encodes categorical features.
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numerical_cols),
        ("cat", cat_pipeline, categorical_cols)
    ], remainder="drop")
    
    return preprocessor

def get_feature_names(preprocessor: ColumnTransformer, categorical_cols: List[str], numerical_cols: List[str]) -> List[str]:
    """Extract human-readable feature names post-one-hot-encoding."""
    feature_names = list(numerical_cols)
    
    # Extract encoded categorical names
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    encoded_cats = cat_encoder.get_feature_names_out(categorical_cols)
    feature_names.extend(encoded_cats.tolist())
    
    return feature_names

def prepare_splits(
    df: pd.DataFrame, 
    config: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ColumnTransformer, List[str]]:
    """
    Splits raw features into Train, Validation, and Test sets prior to fitting transformers.
    Saves the fitted preprocessor to disk.
    """
    target_col = config["features"]["target_column"]
    id_col = config["features"]["id_column"]
    cat_cols = config["features"]["categorical_features"]
    num_cols = config["features"]["numerical_features"]
    
    test_size = config["training"]["test_size"]
    val_size = config["training"]["val_size"]
    random_seed = config["project"]["random_seed"]
    
    X = df[[id_col] + cat_cols + num_cols].copy()
    y = df[target_col].copy()
    
    # 1. Stratified Train+Val vs Test Split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )
    
    # 2. Stratified Train vs Validation Split
    adjusted_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=adjusted_val_size, random_state=random_seed, stratify=y_train_val
    )
    
    print(f"Dataset split completed:")
    print(f" - Train: {len(X_train)} samples ({y_train.mean():.2%} churn)")
    print(f" - Validation: {len(X_val)} samples ({y_val.mean():.2%} churn)")
    print(f" - Test: {len(X_test)} samples ({y_test.mean():.2%} churn)")
    
    # 3. Fit preprocessor STRICTLY on X_train features
    preprocessor = build_preprocessor_pipeline(cat_cols, num_cols)
    preprocessor.fit(X_train[cat_cols + num_cols])
    
    feature_names = get_feature_names(preprocessor, cat_cols, num_cols)
    
    # 4. Transform splits
    X_train_trans = preprocessor.transform(X_train[cat_cols + num_cols])
    X_val_trans = preprocessor.transform(X_val[cat_cols + num_cols])
    X_test_trans = preprocessor.transform(X_test[cat_cols + num_cols])
    
    # Convert to DataFrames retaining IDs and target
    train_processed = pd.DataFrame(X_train_trans, columns=feature_names, index=X_train.index)
    train_processed.insert(0, id_col, X_train[id_col].values)
    train_processed[target_col] = y_train.values
    
    val_processed = pd.DataFrame(X_val_trans, columns=feature_names, index=X_val.index)
    val_processed.insert(0, id_col, X_val[id_col].values)
    val_processed[target_col] = y_val.values
    
    test_processed = pd.DataFrame(X_test_trans, columns=feature_names, index=X_test.index)
    test_processed.insert(0, id_col, X_test[id_col].values)
    test_processed[target_col] = y_test.values
    
    # 5. Save artifacts to disk
    models_dir = config["paths"]["models_dir"]
    os.makedirs(models_dir, exist_ok=True)
    preprocessor_path = config["paths"]["preprocessor_path"]
    
    joblib.dump({
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "categorical_cols": cat_cols,
        "numerical_cols": num_cols,
        "id_col": id_col,
        "target_col": target_col
    }, preprocessor_path)
    print(f"[OK] Fitted preprocessor saved to {preprocessor_path}")
    
    # Save partitioned splits
    train_processed.to_parquet(config["paths"]["processed_train_parquet"], index=False)
    val_processed.to_parquet(config["paths"]["processed_val_parquet"], index=False)
    test_processed.to_parquet(config["paths"]["processed_test_parquet"], index=False)
    print(f"[OK] Saved processed train/val/test splits to {config['paths']['processed_data_dir']}")
    
    return train_processed, val_processed, test_processed, preprocessor, feature_names

def load_preprocessor(preprocessor_path: str = "models/preprocessor.joblib") -> Dict[str, Any]:
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor artifact not found at {preprocessor_path}. Run features.py first.")
    return joblib.load(preprocessor_path)

def transform_inference_batch(df: pd.DataFrame, preprocessor_dict: Dict[str, Any]) -> pd.DataFrame:
    """Transforms unlabelled raw inference records for online/batch scoring."""
    preprocessor = preprocessor_dict["preprocessor"]
    cat_cols = preprocessor_dict["categorical_cols"]
    num_cols = preprocessor_dict["numerical_cols"]
    feature_names = preprocessor_dict["feature_names"]
    
    # Ensure required columns are present
    missing_cols = [c for c in (cat_cols + num_cols) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Inference record missing required feature columns: {missing_cols}")
        
    transformed = preprocessor.transform(df[cat_cols + num_cols])
    return pd.DataFrame(transformed, columns=feature_names)

if __name__ == "__main__":
    cfg = load_config()
    features_parquet = cfg["paths"]["processed_features_parquet"]
    if not os.path.exists(features_parquet):
        from src.ingest import run_ingestion
        df_feat = run_ingestion()
    else:
        df_feat = pd.read_parquet(features_parquet)
        
    prepare_splits(df_feat, cfg)
