import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from pathlib import Path

MODEL_DIR = Path("data/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

class HeuristicBaseline:
    """
    A simple baseline that predicts conversion probability based on item popularity (Global CVR).
    """
    def __init__(self):
        self.item_cvr = {}
        self.global_mean = 0.0

    def fit(self, X, y):
        # X should cover item_id
        df = X.copy()
        df['target'] = y
        
        # Calculate CVR per item
        stats = df.groupby('item_id')['target'].agg(['mean', 'count'])
        # Smoothing: (mean * count + global * m) / (count + m)
        self.global_mean = df['target'].mean()
        m = 20 # Smoothing parameter (requires 20 events to trust item avg)
        
        smoothed_cvr = (stats['mean'] * stats['count'] + self.global_mean * m) / (stats['count'] + m)
        self.item_cvr = smoothed_cvr.to_dict()
        
    def predict_proba(self, X):
        return X['item_id'].map(self.item_cvr).fillna(self.global_mean).values

    def save(self, path):
        joblib.dump(self.item_cvr, path)

class LGBMRankingModel:
    """
    LightGBM Wrapper for Classification (predicting Booking Probability).
    """
    def __init__(self, params=None):
        if params is None:
            self.params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9
            }
        else:
            self.params = params
        self.model = None

    def fit(self, X, y, X_val=None, y_val=None):
        print(f"Training LightGBM with data shape: {X.shape}")
        dtrain = lgb.Dataset(X, label=y)
        valid_sets = [dtrain]
        if X_val is not None:
             dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
             valid_sets.append(dval)
             
        self.model = lgb.train(
            self.params,
            dtrain,
            num_boost_round=1000,
            valid_sets=valid_sets,
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=100)]
        )

    def predict_proba(self, X):
        return self.model.predict(X, num_iteration=self.model.best_iteration)

    def save(self, path):
        self.model.save_model(str(path))
