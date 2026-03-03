import pandas as pd
from src.data_loader import load_raw_data
from src.features import FeatureEngineer
from pathlib import Path

MODEL_DIR = Path("data/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def export_feature_store():
    print("Loading data...")
    users, items, interactions = load_raw_data()
    
    print("Computing features...")
    fe = FeatureEngineer()
    fe.fit(interactions, users, items)
    df_enriched = fe.transform(interactions, users, items)
    
    print("Exporting Feature Store...")
    # User Features
    user_cols = ['user_id', 'age', 'spending_persona', 'preferred_device', 'user_click_count_7d', 'user_avg_spend_30d']
    # Ensure types for parquet
    for col in ['spending_persona', 'preferred_device']:
        if col in df_enriched.columns:
            df_enriched[col] = df_enriched[col].astype(str)
        
    latest_user_features = df_enriched.sort_values('timestamp').groupby('user_id').last()[user_cols[1:]].reset_index()
    latest_user_features.to_parquet(MODEL_DIR / "user_features.parquet")
    
    # Item Features
    item_cols = ['item_id', 'price', 'category', 'category_avg_price', 'item_popularity_7d', 'avg_rating']
    for col in ['category']:
        if col in df_enriched.columns:
            df_enriched[col] = df_enriched[col].astype(str)
        
    latest_item_features = df_enriched.sort_values('timestamp').groupby('item_id').last()[item_cols[1:]].reset_index()
    latest_item_features.to_parquet(MODEL_DIR / "item_features.parquet")
    
    print("Feature Store Export Complete.")

if __name__ == "__main__":
    export_feature_store()
