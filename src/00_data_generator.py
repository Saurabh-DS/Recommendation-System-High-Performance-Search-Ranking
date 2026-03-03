import pandas as pd
import numpy as np
import datetime
import os
import random
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
NUM_USERS = 50000
NUM_ITEMS = 5000
NUM_INTERACTIONS = 500000
START_DATE = datetime.date(2023, 1, 1)
END_DATE = datetime.date(2023, 12, 31)

def generate_users(n=NUM_USERS):
    print(f"Generating {n} users...")
    user_ids = np.arange(n)
    ages = np.random.randint(18, 90, size=n)
    genders = np.random.choice(['M', 'F', 'O'], size=n, p=[0.48, 0.48, 0.04])
    devices = np.random.choice(['mobile', 'desktop', 'tablet'], size=n, p=[0.6, 0.35, 0.05])
    
    # User "Persona" - e.g., budget conscious vs luxury
    spending_persona = np.random.choice(['budget', 'average', 'luxury'], size=n, p=[0.3, 0.5, 0.2])
    
    users = pd.DataFrame({
        'user_id': user_ids,
        'age': ages,
        'gender': genders,
        'preferred_device': devices,
        'spending_persona': spending_persona
    })
    return users

def generate_items(n=NUM_ITEMS):
    print(f"Generating {n} items...")
    item_ids = np.arange(n)
    categories = np.random.choice(['Electronics', 'Fashion', 'Home', 'Beauty', 'Sports'], size=n)
    
    # Base price depends on category
    base_prices = {
        'Electronics': 200, 'Fashion': 50, 'Home': 100, 'Beauty': 30, 'Sports': 80
    }
    
    prices = []
    for cat in categories:
        base = base_prices[cat]
        price = max(5, np.random.normal(base, base * 0.5))
        prices.append(round(price, 2))
        
    items = pd.DataFrame({
        'item_id': item_ids,
        'category': categories,
        'price': prices,
        'avg_rating': np.round(np.random.uniform(1.0, 5.0, size=n), 1)
    })
    return items

def generate_interactions(users, items, n=NUM_INTERACTIONS):
    print(f"Generating {n} interactions...")
    
    # Vectorized generation is faster but for complex time dependencies we might need loop or clever tricks.
    # We'll use a semi-vectorized approach.
    
    user_sample = np.random.choice(users['user_id'], size=n)
    item_sample = np.random.choice(items['item_id'], size=n)
    
    # Generate dates with seasonality (more in Nov/Dec)
    dates = []
    days_range = (END_DATE - START_DATE).days
    
    # Skew towards end of year
    day_offsets = np.random.beta(2, 1, size=n) * days_range
    for offset in day_offsets:
        dates.append(START_DATE + datetime.timedelta(days=int(offset)))
        
    # Create DataFrame
    interactions = pd.DataFrame({
        'user_id': user_sample,
        'item_id': item_sample,
        'date': dates,
        'timestamp': [d + datetime.timedelta(seconds=np.random.randint(0, 86400)) for d in dates]
    })
    
    # Check "Leakage" - User Persona vs Item Price
    # Join with metadata (this is "ground truth" logic, not model logic)
    interactions = interactions.merge(users[['user_id', 'spending_persona']], on='user_id')
    interactions = interactions.merge(items[['item_id', 'price', 'category']], on='item_id')
    
    # Logic for Click: 
    # - Budget users less likely to click expensive items
    # - Luxury users more likely to click expensive items
    
    def get_click_prob(row):
        prob = 0.1 # Base click rate
        price = row['price']
        persona = row['spending_persona']
        
        if persona == 'budget':
            if price < 50: prob += 0.3
            elif price > 150: prob -= 0.05
        elif persona == 'luxury':
            if price > 100: prob += 0.4
            
        return min(max(prob, 0.01), 0.95)

    # Apply click probability
    # Note: Using apply is slow for huge data but fine for 500k.
    interactions['click_prob'] = interactions.apply(get_click_prob, axis=1)
    interactions['click'] = np.random.random(size=n) < interactions['click_prob']
    
    # Logic for Booking (Conversion):
    # Need to merge rating back in if not already
    interactions = interactions.merge(items[['item_id', 'avg_rating']], on='item_id', how='left')
    
    # - If clicked, probability of booking depends on price and rating
    def get_booking_prob(row):
        if not row['click']: return 0.0
        prob = 0.1 # Base conversion given click
        if row['avg_rating'] > 4.0: prob += 0.1
        if row['price'] < 30: prob += 0.1
        return min(max(prob, 0.0), 0.8)
        
    interactions['booking_prob'] = interactions.apply(get_booking_prob, axis=1)
    
    # Calculate booking
    # Correct logic: dependent on click
    booking_probs = []
    for _, row in interactions.iterrows():
        if not row['click']:
            booking_probs.append(0.0)
        else:
            p = row['booking_prob'] # Use the calculated probability
            booking_probs.append(max(0.01, min(p, 0.5)))
            
    interactions['booking'] = np.random.random(size=n) < np.array(booking_probs)
    interactions['booking'] = interactions['booking'].astype(int)
    interactions['click'] = interactions['click'].astype(int)
    
    # Clean up
    interactions = interactions[['user_id', 'item_id', 'timestamp', 'click', 'booking']]
    return interactions

def main():
    print("Starting data generation...")
    users = generate_users()
    items = generate_items()
    interactions = generate_interactions(users, items)
    
    print("Saving data to parquet...")
    users.to_parquet(DATA_DIR / "users.parquet", index=False)
    items.to_parquet(DATA_DIR / "items.parquet", index=False)
    interactions.to_parquet(DATA_DIR / "interactions.parquet", index=False)
    
    print(f"Data generation complete. Saved to {DATA_DIR}")
    print(f"Stats: {len(users)} users, {len(items)} items, {len(interactions)} interactions.")

if __name__ == "__main__":
    main()
