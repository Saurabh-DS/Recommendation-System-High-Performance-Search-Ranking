"""
Extract and export user/item embeddings from the trained Two-Tower model.

GPU Optimization Features:
    - Auto-detects CUDA GPU for accelerated batch inference
    - AMP (FP16) autocast for faster forward passes during extraction
    - non_blocking=True for async CPU→GPU data transfers
    - Batch processing with configurable batch size for memory efficiency
    - GPU→CPU transfer optimized with .cpu() after each batch

This script:
    1. Loads the trained model and feature encoder.
    2. Passes ALL users through the User Tower to produce user embeddings.
    3. Passes ALL items through the Item Tower to produce item embeddings.
    4. Saves embeddings as .npy files for downstream retrieval (e.g., FAISS ANN).
    5. Demonstrates a simple dot-product retrieval simulation.
"""
import torch
import numpy as np
import pandas as pd
import pickle
import json
import time
from pathlib import Path

from src.data_loader import load_raw_data
from src.dl_dataset import FeatureEncoder
from src.dl_model import UserTower, ItemTower, TwoTowerModel

MODEL_DIR = Path("data/models")


def load_model_and_encoder(device=None):
    """
    Loads the trained Two-Tower model and feature encoder.
    
    GPU Optimization:
        - Model weights are loaded directly onto the target device
          (GPU if available), avoiding an unnecessary CPU→GPU copy.
        - map_location ensures weights are placed on the correct device.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load encoder
    with open(MODEL_DIR / "feature_encoder.pkl", "rb") as f:
        encoder = pickle.load(f)

    # Load config
    with open(MODEL_DIR / "two_tower_config.json", "r") as f:
        config = json.load(f)

    # Rebuild model architecture
    user_tower = UserTower(
        num_users=encoder.num_users,
        num_genders=encoder.num_genders,
        num_devices=encoder.num_devices,
        num_personas=encoder.num_personas,
        user_embed_dim=config['user_embed_dim'],
        cat_embed_dim=config['cat_embed_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['embedding_dim'],
    )
    item_tower = ItemTower(
        num_items=encoder.num_items,
        num_categories=encoder.num_categories,
        item_embed_dim=config['item_embed_dim'],
        cat_embed_dim=config['cat_embed_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['embedding_dim'],
    )
    model = TwoTowerModel(user_tower, item_tower)

    # GPU Optimization: Load weights directly to target device
    model.load_state_dict(
        torch.load(MODEL_DIR / "two_tower_model.pt", map_location=device)
    )
    model = model.to(device)
    model.eval()

    return model, encoder, config


@torch.no_grad()
def extract_user_embeddings(model, users, encoder, device):
    """
    Extract embeddings for ALL users in the catalog using GPU-accelerated inference.
    
    GPU Optimizations:
        - torch.no_grad(): Disables gradient computation and storage,
          reducing memory by ~50% and speeding up inference.
        - AMP autocast: Runs the forward pass in FP16 on CUDA for faster
          matrix multiplications on Tensor Cores.
        - non_blocking=True: Async data transfer overlaps with computation.
        - Batch processing: Avoids OOM on large catalogs by processing in chunks.
    
    Returns: numpy array of shape (num_users, embedding_dim)
    """
    print(f"  Extracting embeddings for {len(users)} users...")
    use_amp = device.type == "cuda"

    user_ids = torch.tensor(
        users['user_id'].map(encoder.user_id_map).fillna(0).astype(int).values,
        dtype=torch.long
    )
    ages = torch.tensor(
        (users['age'].values / 100.0).astype(np.float32),
        dtype=torch.float32
    )
    genders = torch.tensor(
        users['gender'].map(encoder.gender_map).fillna(0).astype(int).values,
        dtype=torch.long
    )
    devices = torch.tensor(
        users['preferred_device'].map(encoder.device_map).fillna(0).astype(int).values,
        dtype=torch.long
    )
    personas = torch.tensor(
        users['spending_persona'].map(encoder.persona_map).fillna(0).astype(int).values,
        dtype=torch.long
    )

    user_features = {
        'user_id': user_ids,
        'age': ages,
        'gender': genders,
        'device': devices,
        'persona': personas,
    }

    # Process in batches to handle large catalogs without OOM
    batch_size = 4096
    all_embeddings = []
    n = len(users)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        # GPU Optimization: non_blocking async transfer
        batch_feats = {
            k: v[start:end].to(device, non_blocking=True)
            for k, v in user_features.items()
        }
        # GPU Optimization: AMP FP16 forward pass
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            emb = model.get_user_embedding(batch_feats)
        all_embeddings.append(emb.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


@torch.no_grad()
def extract_item_embeddings(model, items, encoder, device):
    """
    Extract embeddings for ALL items in the catalog using GPU-accelerated inference.
    Same GPU optimizations as extract_user_embeddings.
    
    Returns: numpy array of shape (num_items, embedding_dim)
    """
    print(f"  Extracting embeddings for {len(items)} items...")
    use_amp = device.type == "cuda"

    item_ids = torch.tensor(
        items['item_id'].map(encoder.item_id_map).fillna(0).astype(int).values,
        dtype=torch.long
    )
    categories = torch.tensor(
        items['category'].map(encoder.category_map).fillna(0).astype(int).values,
        dtype=torch.long
    )
    price_max = items['price'].max() if items['price'].max() > 0 else 1.0
    prices = torch.tensor(
        (items['price'].values / price_max).astype(np.float32),
        dtype=torch.float32
    )
    ratings = torch.tensor(
        (items['avg_rating'].values / 5.0).astype(np.float32),
        dtype=torch.float32
    )

    item_features = {
        'item_id': item_ids,
        'category': categories,
        'price': prices,
        'rating': ratings,
    }

    # Process in batches
    batch_size = 4096
    all_embeddings = []
    n = len(items)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_feats = {
            k: v[start:end].to(device, non_blocking=True)
            for k, v in item_features.items()
        }
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            emb = model.get_item_embedding(batch_feats)
        all_embeddings.append(emb.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


def simulate_retrieval(user_embeddings, item_embeddings, user_idx=0, top_k=10):
    """
    Simulates retrieval by computing dot-product similarity
    between a single user embedding and all item embeddings.
    In production, this would use FAISS for sub-millisecond ANN search.
    """
    user_emb = user_embeddings[user_idx]  # (D,)
    scores = item_embeddings @ user_emb  # (num_items,)
    top_indices = np.argsort(scores)[::-1][:top_k]
    top_scores = scores[top_indices]
    return top_indices, top_scores


def main():
    print("=" * 60)
    print("  Two-Tower Model - GPU-Optimized Embedding Extraction")
    print("=" * 60)

    # --- Device Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  AMP (FP16): ENABLED")
    else:
        print(f"  AMP (FP16): DISABLED (CPU mode)")

    # --- Load ---
    print("\nStep 1: Loading model and data...")
    model, encoder, config = load_model_and_encoder(device)
    users, items, _ = load_raw_data()
    print(f"  Model embedding dim: {config['embedding_dim']}")
    print(f"  Best training AUC: {config['best_val_auc']:.4f}")

    # --- Extract ---
    print("\nStep 2: Extracting embeddings...")
    start = time.time()
    user_embeddings = extract_user_embeddings(model, users, encoder, device)
    item_embeddings = extract_item_embeddings(model, items, encoder, device)
    extraction_time = time.time() - start
    print(f"  User embeddings shape: {user_embeddings.shape}")
    print(f"  Item embeddings shape: {item_embeddings.shape}")
    print(f"  Total extraction time: {extraction_time:.2f}s")

    # --- Save ---
    print("\nStep 3: Saving embeddings...")
    np.save(MODEL_DIR / "user_embeddings.npy", user_embeddings)
    np.save(MODEL_DIR / "item_embeddings.npy", item_embeddings)
    print(f"  Saved to {MODEL_DIR}")

    # --- Retrieval Demo ---
    print("\nStep 4: Retrieval Simulation (Dot-Product)...")
    print("-" * 40)

    for test_user_idx in [0, 42, 100]:
        start = time.time()
        top_items, top_scores = simulate_retrieval(
            user_embeddings, item_embeddings,
            user_idx=test_user_idx, top_k=10
        )
        latency_ms = (time.time() - start) * 1000

        user_id = users.iloc[test_user_idx]['user_id']
        persona = users.iloc[test_user_idx]['spending_persona']
        print(f"\n  User {user_id} (Persona: {persona}):")
        print(f"  Top-10 Retrieved Items: {top_items.tolist()}")
        print(f"  Scores: {[f'{s:.4f}' for s in top_scores]}")
        print(f"  Retrieval Latency: {latency_ms:.2f} ms")

    print("\n" + "=" * 60)
    print("  Embedding extraction complete!")
    print("  Next: Use these embeddings with FAISS for production ANN retrieval,")
    print("  then re-rank top candidates with the LightGBM model.")
    print("=" * 60)


if __name__ == "__main__":
    main()
