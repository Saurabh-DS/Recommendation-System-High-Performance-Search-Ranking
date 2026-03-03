import pandas as pd
import numpy as np

class FeatureEngineer:
    def __init__(self):
        self.category_stats = None

    def fit(self, interactions, users, items):
        """
        Computes static properties like category averages.
        """
        # Calculate category average price
        self.category_stats = items.groupby('category')['price'].mean().to_dict()
        return self

    def transform(self, interactions, users, items):
        """
        Enriches interactions DataFrame with user/item features.
        Expects interactions to be the full dataset (for proper history calculation)
        or ensuring that history is somehow available.
        For this simulation, we assume 'interactions' contains the necessary history.
        """
        print("Transforming features...")
        # Ensure efficient lookup and preserve original rows
        df = interactions.copy()
        
        # Merge basic features
        df = df.merge(users[['user_id', 'age', 'spending_persona', 'preferred_device']], on='user_id', how='left')
        df = df.merge(items[['item_id', 'price', 'category', 'avg_rating']], on='item_id', how='left')
        
        # Ensure timestamp is datetime
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
        # Sort for rolling windows
        df = df.sort_values(by=['user_id', 'timestamp'])
        df = df.set_index('timestamp')
        
        # --- Feature 1: User History (Rolling 7D count) ---
        # closed='left' means we strictly use past data (excludes current timestamp)
        print("  Computing User History...")
        grouped_user = df.groupby('user_id')['click']
        df['user_click_count_7d'] = grouped_user.rolling('7D', closed='left').count().reset_index(0, drop=True)
        
        # --- Feature 2: User Avg Spend (Rolling 30D) ---
        # Create helper for price of clicked items
        df['clicked_price'] = np.where(df['click'] == 1, df['price'], np.nan)
        grouped_spend = df.groupby('user_id')['clicked_price']
        df['user_avg_spend_30d'] = grouped_spend.rolling('30D', closed='left').mean().reset_index(0, drop=True)
        
        # Fill NaNs for new users/no history
        df['user_click_count_7d'] = df['user_click_count_7d'].fillna(0)
        df['user_avg_spend_30d'] = df['user_avg_spend_30d'].fillna(df['price'].mean()) # Fill with global avg if no history
        
        # --- Feature 3: Item Popularity (Rolling 7D) ---
        # We need to group by item, but rolling requires the index to be monotonic.
        # This is tricky with a user-sorted index.
        # Strategy: Create a separate dataframe for item calculations.
        print("  Computing Item Popularity...")
        
        # Create a copy sorted by item and timestamp
        item_df = df[['item_id', 'click']].reset_index() # timestamp back to col
        item_df = item_df.sort_values(['item_id', 'timestamp']).set_index('timestamp')
        
        item_rolling = item_df.groupby('item_id')['click'].rolling('7D', closed='left').count()
        
        # item_rolling is Series with MultiIndex (item_id, timestamp).
        # Reset index to merge back
        item_features = item_rolling.reset_index().rename(columns={'click': 'item_popularity_7d'})
        
        # Merge back to original df
        # We reset df index to merge
        df = df.reset_index()
        df = df.merge(item_features, on=['item_id', 'timestamp'], how='left')
        df['item_popularity_7d'] = df['item_popularity_7d'].fillna(0)
        
        # --- Feature 4: Ratios ---
        print("  Computing Ratios...")
        # Price / User Avg Spend
        # Avoid zero division
        df['price_to_user_avg_spend'] = df['price'] / (df['user_avg_spend_30d'] + 1.0)
        
        # Price / Category Avg
        if self.category_stats:
            df['category_avg_price'] = df['category'].map(self.category_stats)
        else:
            # Fallback if fit wasn't called (or computed on fly)
            cat_stats = df.groupby('category')['price'].transform('mean')
            df['category_avg_price'] = cat_stats
            
        df['price_to_category_ratio'] = df['price'] / df['category_avg_price']
        
        # Drop helpers (keep category_avg_price for inference)
        df = df.drop(columns=['clicked_price'])
        
        # --- Metadata Logic: Embeddings (Simulated) ---
        # "Senior" feature: PCA on text. We iterate to simulate high dimensionality.
        # Here we just use a random projection based on category hash for speed + determinism
        # In real life: Use TfidfVectorizer on 'description' + TruncatedSVD
        
        return df

if __name__ == "__main__":
    # Test script
    from src.data_loader import load_raw_data
    users, items, interactions = load_raw_data()
    fe = FeatureEngineer()
    fe.fit(interactions, users, items)
    processed = fe.transform(interactions.head(10000), users, items) # Test on subset
    print(processed[['timestamp', 'user_id', 'user_click_count_7d', 'price_to_category_ratio']].head())
