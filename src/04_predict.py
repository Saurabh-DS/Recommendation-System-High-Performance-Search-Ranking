import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from pathlib import Path
import json
import time

MODEL_DIR = Path("data/models")

class Ranker:
    def __init__(self):
        self.model = None
        self.user_features = None
        self.item_features = None
        self.feature_names = None
        self.load_artifacts()

    def load_artifacts(self):
        print("Loading Model Artifacts...")
        # Load Model
        self.model = lgb.Booster(model_file=str(MODEL_DIR / "lgbm_model.txt"))
        
        # Load Feature Store
        # In production, this would be a Redis/Cassandra lookup
        self.user_features = pd.read_parquet(MODEL_DIR / "user_features.parquet").set_index('user_id')
        self.item_features = pd.read_parquet(MODEL_DIR / "item_features.parquet") # keep as df to merge
        
        # Load Feature Columns
        with open(MODEL_DIR / "features.json", "r") as f:
            self.feature_names = json.load(f)

    def predict(self, user_id, item_ids):
        """
        Real-time inference simulation.
        Target: < 50ms for 100 items.
        """
        start_time = time.time()
        
        # 1. Fetch User Features (O(1) lookup)
        try:
            u_feats = self.user_features.loc[user_id]
        except KeyError:
            # Cold Start User Strategy: Use global averages or default
            # For this sim, we just take the mean of all users (simple fallback)
            u_feats = self.user_features.mean(numeric_only=True)
            u_feats['spending_persona'] = 'average' # approximate mode
            u_feats['preferred_device'] = 'mobile'
        
        # 2. Fetch Item Features (Batch lookup aka Merge)
        # In prod: MGET from Redis
        # Here: Pandas Merge
        items_df = self.item_features[self.item_features['item_id'].isin(item_ids)].copy()
        
        # 3. Join & Compute Real-time Context Features (Ratios)
        # Broadcast user features to all items
        for col in u_feats.index:
            items_df[col] = u_feats[col]
            
        # Recalculate dynamic features (e.g., price_to_user_avg_spend)
        # Note: We must replicate exact logic from features.py!
        # This is often a source of "Training-Serving Skew".
        # ideally code is shared.
        
        # Ratios
        items_df['price_to_user_avg_spend'] = items_df['price'] / (items_df['user_avg_spend_30d'] + 1.0)
        items_df['price_to_category_ratio'] = items_df['price'] / items_df['category_avg_price']
        
        # 4. Prepare Feature Vector
        # Ensure strict column ordering matching training
        # Handle categoricals
        for col in ['category', 'spending_persona', 'preferred_device']:
            items_df[col] = items_df[col].astype('category')
            
        X = items_df[self.feature_names]
        
        # 5. Score
        scores = self.model.predict(X)
        
        # 6. Rank
        items_df['score'] = scores
        ranked = items_df.sort_values('score', ascending=False)
        
        latency_ms = (time.time() - start_time) * 1000
        return ranked[['item_id', 'score']], latency_ms

if __name__ == "__main__":
    # Latency Test
    ranker = Ranker()
    
    # Simulate request
    test_user = 123
    # Retrieve top 100 candidates (simulated)
    candidate_items = np.random.choice(range(5000), size=100, replace=False)
    
    print(f"\nRanking {len(candidate_items)} items for User {test_user}...")
    ranked, latency = ranker.predict(test_user, candidate_items)
    
    print(f"Top 5 Recommendations:")
    print(ranked.head())
    print(f"Inference Latency: {latency:.2f} ms")
    
    if latency < 50:
        print("[PASS] Latency within SLA (<50ms).")
    else:
        print("[FAIL] Latency exceeded SLA.")
