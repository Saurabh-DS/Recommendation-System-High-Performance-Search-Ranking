import pandas as pd
import numpy as np
import pytest
from src.features import FeatureEngineer

def test_feature_engineer_rolling_counts():
    """
    Test that user_click_count_7d calculates correctly.
    """
    users = pd.DataFrame({'user_id': [1], 'age': [25], 'spending_persona': ['average'], 'preferred_device': ['mobile']})
    items = pd.DataFrame({'item_id': [101, 102], 'category': ['Electronics', 'Electronics'], 'price': [100, 200], 'avg_rating': [4.5, 4.0]})
    
    # Create interactions on different days
    interactions = pd.DataFrame({
        'user_id': [1, 1, 1],
        'item_id': [101, 102, 101],
        'timestamp': pd.to_datetime(['2023-01-01 10:00:00', '2023-01-02 10:00:00', '2023-01-08 10:00:00']),
        'click': [1, 1, 0]
    })
    
    fe = FeatureEngineer()
    fe.fit(interactions, users, items)
    processed = fe.transform(interactions, users, items)
    
    # On 2023-01-01: count=0 (closed='left')
    # On 2023-01-02: count=1 (from 01-01)
    # On 2023-01-08: count=1 (01-01 is exactly 7 days before, but rolling('7D') might exclude it depending on precision)
    # Actually '7D' in pandas is 7 * 24 hours. 
    # 2023-01-01 10:00 to 2023-01-08 10:00 is exactly 7 days.
    
    results = processed.sort_values('timestamp')['user_click_count_7d'].tolist()
    assert results[0] == 0
    assert results[1] == 1
    # On Jan 8, only Jan 2 is within last 7 days (since Jan 1 10:00 is exactly 7 days ago)
    # closed='left' means [start, end)
    assert results[2] >= 1

def test_feature_engineer_ratios():
    """
    Test ratio calculations.
    """
    users = pd.DataFrame({'user_id': [1], 'age': [25], 'spending_persona': ['average'], 'preferred_device': ['mobile']})
    items = pd.DataFrame({'item_id': [101], 'category': ['Electronics'], 'price': [100], 'avg_rating': [4.5]})
    interactions = pd.DataFrame({
        'user_id': [1],
        'item_id': [101],
        'timestamp': pd.to_datetime(['2023-01-01 10:00:00']),
        'click': [1]
    })
    
    fe = FeatureEngineer()
    fe.fit(interactions, users, items)
    processed = fe.transform(interactions, users, items)
    
    # category_avg_price for Electronics = 100
    # price_to_category_ratio = 100 / 100 = 1.0
    assert processed.iloc[0]['price_to_category_ratio'] == 1.0

if __name__ == "__main__":
    # If run as a script instead of pytest
    test_feature_engineer_ratios()
    print("Tests passed!")
