import pandas as pd
import datetime
from pathlib import Path

DATA_DIR = Path("data/raw")

def load_raw_data(data_path=DATA_DIR):
    """Loads users, items, and interactions from parquet files."""
    try:
        users = pd.read_parquet(data_path / "users.parquet")
        items = pd.read_parquet(data_path / "items.parquet")
        interactions = pd.read_parquet(data_path / "interactions.parquet")
        if 'timestamp' in interactions.columns:
            interactions['timestamp'] = pd.to_datetime(interactions['timestamp'])
        return users, items, interactions
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Run data_generator.py first.")
        raise

def split_data(interactions, val_start_date, test_start_date):
    """
    Splits interactions into train, validation, and test sets based on time.
    
    Args:
        interactions (pd.DataFrame): DataFrame with 'date' or 'timestamp' column.
        val_start_date (str or datetime): Start date for validation set.
        test_start_date (str or datetime): Start date for test set.
        
    Returns:
        train, val, test (pd.DataFrame)
    """
    # Ensure datetime
    if 'timestamp' in interactions.columns:
        interactions['timestamp'] = pd.to_datetime(interactions['timestamp'])
        interactions['date'] = interactions['timestamp'].dt.date
    
    val_start = pd.to_datetime(val_start_date).date()
    test_start = pd.to_datetime(test_start_date).date()
    
    train = interactions[interactions['date'] < val_start].copy()
    val = interactions[(interactions['date'] >= val_start) & (interactions['date'] < test_start)].copy()
    test = interactions[interactions['date'] >= test_start].copy()
    
    return train, val, test

def check_data_quality(train, val, test):
    """
    Performs critical quality checks for a Ranking system.
    """
    print("\n--- Data Quality Assessment ---")
    
    # 1. Temporal Leakage
    max_train = train['date'].max()
    min_val = val['date'].min()
    print(f"Check 1: Time Travel Logic")
    print(f"  Max Train Date: {max_train}")
    print(f"  Min Val Date:   {min_val}")
    if max_train >= min_val:
        print("  [FAIL] potential leakage! Train overlaps with Validation.")
    else:
        print("  [PASS] Temporal split is valid.")
        
    # 2. Cold Start (New Users/Items in Test)
    train_users = set(train['user_id'].unique())
    test_users = set(test['user_id'].unique())
    new_users = test_users - train_users
    print(f"Check 2: Cold Start (Users)")
    print(f"  Train Users: {len(train_users)}")
    print(f"  Test Users:  {len(test_users)}")
    print(f"  New (Cold) Users in Test: {len(new_users)} ({len(new_users)/len(test_users):.1%})")
    
    train_items = set(train['item_id'].unique())
    test_items = set(test['item_id'].unique())
    new_items = test_items - train_items
    print(f"Check 3: Cold Start (Items)")
    print(f"  Train Items: {len(train_items)}")
    print(f"  Test Items:  {len(test_items)}")
    print(f"  New (Cold) Items in Test: {len(new_items)} ({len(new_items)/len(test_items):.1%})")

    # 3. Label Distribution
    print(f"Check 4: Label Distribution (Class Imbalance)")
    print(f"  Train CTR: {train['click'].mean():.4f}")
    print(f"  Train CVR: {train['booking'].mean():.4f}")
    
    if train['booking'].mean() < 0.01:
        print("  [WARN] Extremely low conversion rate (<1%). Subsampling might be needed.")
    else:
        print("  [PASS] Conversion rate is healthy enough for learning.")

def main():
    try:
        users, items, interactions = load_raw_data()
        print(f"Loaded {len(interactions)} interactions.")
        
        # Define split dates (roughly 80/10/10)
        # Data goes from 2023-01-01 to 2023-12-31
        val_start = '2023-11-01'
        test_start = '2023-12-01'
        
        train, val, test = split_data(interactions, val_start, test_start)
        
        print(f"Split Sizes: Train={len(train)}, Val={len(val)}, Test={len(test)}")
        check_data_quality(train, val, test)
        
    except Exception as e:
        print(e)

if __name__ == "__main__":
    main()
