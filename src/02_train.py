import pandas as pd
import numpy as np
import lightgbm as lgb
from src.data_loader import load_raw_data, split_data
from src.features import FeatureEngineer
from src.model import HeuristicBaseline, LGBMRankingModel
from sklearn.metrics import roc_auc_score, log_loss
from pathlib import Path
import json
import joblib

MODEL_DIR = Path("data/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def train_pipeline():
    print("Step 1: Loading Data...")
    users, items, interactions = load_raw_data()
    
    print("Step 2: Feature Engineering...")
    # Compute features on full history first
    fe = FeatureEngineer()
    fe.fit(interactions, users, items) # Fits category stats
    df_enriched = fe.transform(interactions, users, items)
    
    print("Step 3: Splitting Data...")
    val_start = '2023-11-01'
    test_start = '2023-12-01'
    train_df, val_df, test_df = split_data(df_enriched, val_start, test_start)
    
    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")
    
    # Prepare Features and Target
    target = 'booking'
    
    # Define categorical features for LGBM
    cat_cols = ['category', 'preferred_device', 'spending_persona']
    for col in cat_cols:
        train_df[col] = train_df[col].astype('category')
        val_df[col] = val_df[col].astype('category')
        test_df[col] = test_df[col].astype('category')
    
    # Exclude non-features
    exclude_cols = ['user_id', 'item_id', 'timestamp', 'date', 'click', 'booking']
    features = [c for c in train_df.columns if c not in exclude_cols]
    print(f"Features: {features}")
    
    X_train, y_train = train_df[features], train_df[target]
    X_val, y_val = val_df[features], val_df[target]
    X_test, y_test = test_df[features], test_df[target]
    
    print("\n--- Model 1: Heuristic Baseline (Most Popular) ---")
    baseline = HeuristicBaseline()
    baseline.fit(train_df[['item_id']], y_train)
    
    # Evaluate Baseline
    # We predict probability based on item popularity
    y_pred_base = baseline.predict_proba(test_df[['item_id']])
    auc_base = roc_auc_score(y_test, y_pred_base)
    print(f"Baseline AUC: {auc_base:.4f}")
    
    print("\n--- Model 2: LightGBM (Gradient Boosting) ---")
    lgbm = LGBMRankingModel()
    lgbm.fit(X_train, y_train, X_val, y_val)
    
    # Evaluate LGBM
    y_pred_lgbm = lgbm.predict_proba(X_test)
    auc_lgbm = roc_auc_score(y_test, y_pred_lgbm)
    print(f"LightGBM AUC: {auc_lgbm:.4f}")
    
    print("\n--- Results Comparison ---")
    print(f"Baseline: {auc_base:.4f}")
    print(f"LightGBM: {auc_lgbm:.4f}")
    if auc_base > 0:
        improvement = (auc_lgbm - auc_base) / auc_base
        print(f"Relative Improvement: {improvement:.2%}")
    
    # Save Artifacts
    print("Saving models...")
    baseline.save(MODEL_DIR / "baseline_cvr.joblib")
    lgbm.save(MODEL_DIR / "lgbm_model.txt")
    
    # Save Feature Store (Latest values for inference)
    print("Saving Feature Store...")
    # Get latest features for each user
    user_cols = ['user_id', 'age', 'spending_persona', 'preferred_device', 'user_click_count_7d', 'user_avg_spend_30d']
    latest_user_features = df_enriched.sort_values('timestamp').groupby('user_id').last()[user_cols[1:]].reset_index()
    latest_user_features.to_parquet(MODEL_DIR / "user_features.parquet")
    
    # Get latest features for each item
    item_cols = ['item_id', 'price', 'category', 'category_avg_price', 'item_popularity_7d']
    latest_item_features = df_enriched.sort_values('timestamp').groupby('item_id').last()[item_cols[1:]].reset_index()
    latest_item_features.to_parquet(MODEL_DIR / "item_features.parquet")
    
    # Save Feature names list for inference
    with open(MODEL_DIR / "features.json", "w") as f:
        json.dump(features, f)
        
    print("Training Complete. Feature Store populated.")

if __name__ == "__main__":
    train_pipeline()
