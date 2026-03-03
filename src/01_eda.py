import pandas as pd
import numpy as np
from src.data_loader import load_raw_data, split_data
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Ensure diagrams dir exists
IMG_DIR = Path("docs/images")
IMG_DIR.mkdir(parents=True, exist_ok=True)

def perform_eda():
    print("Loading data for EDA...")
    users, items, interactions = load_raw_data()
    
    # Merge for analysis
    df = interactions.merge(users, on='user_id').merge(items, on='item_id')
    
    # Feature Engineering for EDA: Price Buckets
    df['price_bucket'] = pd.qcut(df['price'], q=5, labels=['Very Low', 'Low', 'Med', 'High', 'Very High'])
    
    print("\n--- Hypothesis 1: User Persona & Price Sensitivity ---")
    # Hypothesis: Luxury users have higher CTR on High Price items than Budget users
    pivot = df.pivot_table(index='price_bucket', columns='spending_persona', values='click', aggfunc='mean')
    print("CTR by Price Bucket & Persona:")
    print(pivot)
    
    # Plot
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, cmap='coolwarm', fmt=".1%")
    plt.title("CTR by Price Bucket vs Persona")
    plt.savefig(IMG_DIR / "ctr_price_persona.png")
    plt.close()
    
    print("\n--- Hypothesis 2: Device Type Impact ---")
    # Hypothesis: Mobile usage has lower CVR potentially?
    # CVR = Booking / Click (conditioned on click)
    clicks = df[df['click'] == 1]
    cvr_by_device = clicks.groupby('preferred_device')['booking'].mean()
    print("Conversion Rate (CVR) by Device (given click):")
    print(cvr_by_device)
    
    print("\n--- Hypothesis 3: Seasonality (Day of Week) ---")
    # Ensure datetime
    if 'timestamp' not in df.columns:
         df['timestamp'] = pd.to_datetime(df['timestamp']) # Defensive coding
         
    df['day_of_week'] = df['timestamp'].dt.day_name()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    # Activity Volume
    volume = df['day_of_week'].value_counts().reindex(day_order)
    print("Activity Volume by Day:")
    print(volume)
    
    # Plot Seasonality
    plt.figure(figsize=(10, 5))
    volume.plot(kind='bar', color='skyblue')
    plt.title("Interaction Volume by Day of Week")
    plt.ylabel("Interactions")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "seasonality_dow.png")
    plt.close()
    
    print("\n[Insights Generated]")
    print(f"Plots saved to {IMG_DIR}")

if __name__ == "__main__":
    try:
        perform_eda()
    except Exception as e:
        print(f"EDA failed: {e}")
