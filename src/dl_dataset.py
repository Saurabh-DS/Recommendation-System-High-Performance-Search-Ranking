"""
PyTorch Dataset and DataLoader utilities for the Two-Tower model.
Handles encoding of categorical features to integer indices and 
conversion of interaction data into tensors.
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class FeatureEncoder:
    """
    Encodes raw categorical string/ID features into contiguous integer indices
    suitable for nn.Embedding layers. Maintains vocabulary mappings for 
    inference-time encoding.
    """
    def __init__(self):
        self.user_id_map = {}
        self.item_id_map = {}
        self.category_map = {}
        self.device_map = {}
        self.persona_map = {}
        self.gender_map = {}

    def fit(self, users: pd.DataFrame, items: pd.DataFrame):
        """
        Build vocabulary from the full user and item catalogs.
        Reserves index 0 for unknown/cold-start entities.
        """
        # User ID: 0 = unknown
        unique_users = sorted(users['user_id'].unique())
        self.user_id_map = {uid: i + 1 for i, uid in enumerate(unique_users)}

        # Item ID: 0 = unknown
        unique_items = sorted(items['item_id'].unique())
        self.item_id_map = {iid: i + 1 for i, iid in enumerate(unique_items)}

        # Categorical features
        self.category_map = {v: i + 1 for i, v in enumerate(sorted(items['category'].unique()))}
        self.device_map = {v: i + 1 for i, v in enumerate(sorted(users['preferred_device'].unique()))}
        self.persona_map = {v: i + 1 for i, v in enumerate(sorted(users['spending_persona'].unique()))}
        self.gender_map = {v: i + 1 for i, v in enumerate(sorted(users['gender'].unique()))}

        return self

    @property
    def num_users(self):
        return len(self.user_id_map) + 1  # +1 for unknown

    @property
    def num_items(self):
        return len(self.item_id_map) + 1

    @property
    def num_categories(self):
        return len(self.category_map) + 1

    @property
    def num_devices(self):
        return len(self.device_map) + 1

    @property
    def num_personas(self):
        return len(self.persona_map) + 1

    @property
    def num_genders(self):
        return len(self.gender_map) + 1


class InteractionDataset(Dataset):
    """
    PyTorch Dataset for user-item interactions.
    Each sample returns user features, item features, and the target label.
    """
    def __init__(self, interactions: pd.DataFrame, users: pd.DataFrame,
                 items: pd.DataFrame, encoder: FeatureEncoder, target_col='booking'):
        # Merge user and item metadata onto interactions
        df = interactions.merge(users, on='user_id', how='left')
        df = df.merge(items, on='item_id', how='left')

        # --- Encode categorical features ---
        # User features
        self.user_ids = torch.tensor(
            df['user_id'].map(encoder.user_id_map).fillna(0).astype(int).values,
            dtype=torch.long
        )
        self.user_ages = torch.tensor(
            (df['age'].values / 100.0).astype(np.float32),  # Normalize age to [0, 1]
            dtype=torch.float32
        )
        self.user_genders = torch.tensor(
            df['gender'].map(encoder.gender_map).fillna(0).astype(int).values,
            dtype=torch.long
        )
        self.user_devices = torch.tensor(
            df['preferred_device'].map(encoder.device_map).fillna(0).astype(int).values,
            dtype=torch.long
        )
        self.user_personas = torch.tensor(
            df['spending_persona'].map(encoder.persona_map).fillna(0).astype(int).values,
            dtype=torch.long
        )

        # Item features
        self.item_ids = torch.tensor(
            df['item_id'].map(encoder.item_id_map).fillna(0).astype(int).values,
            dtype=torch.long
        )
        self.item_categories = torch.tensor(
            df['category'].map(encoder.category_map).fillna(0).astype(int).values,
            dtype=torch.long
        )
        # Normalize continuous item features
        price_max = df['price'].max() if df['price'].max() > 0 else 1.0
        self.item_prices = torch.tensor(
            (df['price'].values / price_max).astype(np.float32),
            dtype=torch.float32
        )
        self.item_ratings = torch.tensor(
            (df['avg_rating'].values / 5.0).astype(np.float32),  # Normalize to [0, 1]
            dtype=torch.float32
        )

        # Target
        self.targets = torch.tensor(
            df[target_col].values.astype(np.float32),
            dtype=torch.float32
        )

        self.length = len(df)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        user_features = {
            'user_id': self.user_ids[idx],
            'age': self.user_ages[idx],
            'gender': self.user_genders[idx],
            'device': self.user_devices[idx],
            'persona': self.user_personas[idx],
        }
        item_features = {
            'item_id': self.item_ids[idx],
            'category': self.item_categories[idx],
            'price': self.item_prices[idx],
            'rating': self.item_ratings[idx],
        }
        return user_features, item_features, self.targets[idx]


def create_dataloaders(train_interactions, val_interactions, users, items,
                       encoder, batch_size=2048, num_workers=0, pin_memory=False):
    """
    Creates PyTorch DataLoaders for training and validation.
    
    GPU Optimization: pin_memory
        When pin_memory=True, the DataLoader pre-allocates tensors in page-locked
        (pinned) host memory. This enables the CUDA runtime to use asynchronous
        DMA (Direct Memory Access) transfers to copy data to GPU memory,
        which can be overlapped with GPU computation via non_blocking=True
        in .to(device, non_blocking=True).
        
        This typically provides a 2-3x speedup in data loading on CUDA devices.
        Only enabled when a CUDA GPU is available (set by the training script).
    """
    train_ds = InteractionDataset(train_interactions, users, items, encoder, target_col='booking')
    val_ds = InteractionDataset(val_interactions, users, items, encoder, target_col='booking')

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    return train_loader, val_loader
