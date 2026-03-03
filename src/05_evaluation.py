import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from src.data_loader import load_raw_data, split_data
from src.features import FeatureEngineer
import json
from pathlib import Path

MODEL_DIR = Path("data/models")
REPORT_DIR = Path("docs/reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def precision_at_k_custom(group, k=10):
    if len(group) < k:
        return np.nan
    top_k = group.sort_values('score', ascending=False).head(k)
    return top_k['booking'].mean()

def run_evaluation():
    print("Loading data for Evaluation...")
    users, items, interactions = load_raw_data()
    
    fe = FeatureEngineer()
    fe.fit(interactions, users, items)
    df_enriched = fe.transform(interactions, users, items)
    
    val_start = '2023-11-01'
    test_start = '2023-12-01'
    train_df, _, test_df = split_data(df_enriched, val_start, test_start)
    
    # Load Model
    model = lgb.Booster(model_file=str(MODEL_DIR / "lgbm_model.txt"))
    with open(MODEL_DIR / "features.json", "r") as f:
        features = json.load(f)
        
    # Categoricals
    cat_cols = ['category', 'preferred_device', 'spending_persona']
    for col in cat_cols:
        test_df[col] = test_df[col].astype('category')
        
    print("Scoring Test Set...")
    test_df['score'] = model.predict(test_df[features])
    
    # Global Metrics
    global_auc = roc_auc_score(test_df['booking'], test_df['score'])
    print(f"Global AUC: {global_auc:.4f}")
    
    # --- Slice Analysis ---
    print("\n--- Slice Analysis ---")
    
    # 1. New vs Returning Users
    train_users = set(train_df['user_id'].unique())
    test_df['is_new_user'] = ~test_df['user_id'].isin(train_users)
    
    slice_new_user = test_df.groupby('is_new_user').apply(
        lambda x: pd.Series({'auc': roc_auc_score(x['booking'], x['score']) if len(x['booking'].unique()) > 1 else np.nan})
    )
    print("AUC by New User status:")
    print(slice_new_user)
    
    # 2. Category Performance
    slice_cat = test_df.groupby('category').apply(
        lambda x: pd.Series({'auc': roc_auc_score(x['booking'], x['score']) if len(x['booking'].unique()) > 1 else np.nan})
    )
    print("\nAUC by Category:")
    print(slice_cat)
    
    # --- Failure Analysis ---
    # Look at cases where score is high but booking is 0 (False Positives)
    # and low score but booking is 1 (False Negatives)
    print("\nGenerating Failure Analysis...")
    high_score_no_book = test_df[(test_df['score'] > 0.5) & (test_df['booking'] == 0)]
    low_score_book = test_df[(test_df['score'] < 0.01) & (test_df['booking'] == 1)]
    
    failure_report = {
        "global_auc": global_auc,
        "new_user_auc": slice_new_user.to_dict()['auc'],
        "category_auc": slice_cat.to_dict()['auc'],
        "false_positive_count": len(high_score_no_book),
        "false_negative_count": len(low_score_book),
        "top_mispredicted_categories": test_df[test_df['booking'] == 1].groupby('category')['score'].mean().sort_values().head(3).to_dict()
    }
    
    with open(REPORT_DIR / "failure_analysis.json", "w") as f:
        json.dump(failure_report, f, indent=2)
        
    print(f"Report saved to {REPORT_DIR / 'failure_analysis.json'}")

if __name__ == "__main__":
    run_evaluation()
