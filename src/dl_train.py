"""
Training pipeline for the Two-Tower Deep Retrieval model.

GPU Optimization Features:
    - Automatic Mixed Precision (AMP) with torch.amp for FP16 forward/backward passes
    - GradScaler for stable FP16 gradient scaling
    - pin_memory=True for async CPU→GPU data transfers
    - non_blocking=True for overlapping data transfer with computation
    - torch.backends.cudnn.benchmark for optimized convolution kernel selection
    - CUDA memory tracking and reporting
    - torch.compile() (PyTorch 2.x) for graph-level kernel fusion
    - set_grad_enabled(False) scope for validation to eliminate gradient tracking overhead
"""
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

from src.data_loader import load_raw_data, split_data
from src.dl_dataset import FeatureEncoder, create_dataloaders
from src.dl_model import UserTower, ItemTower, TwoTowerModel

import json
import pickle
import time

MODEL_DIR = Path("data/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def get_device():
    """
    Selects the best available device and applies CUDA-specific optimizations.
    
    GPU Optimizations Applied:
        1. cudnn.benchmark = True: Enables cuDNN auto-tuner to select the fastest
           convolution algorithms for the given hardware and input sizes.
           Best when input sizes are constant (as in our batch pipeline).
        2. TF32 on Ampere+: Allows TensorFloat-32 matrix multiply for ~3x speedup
           on NVIDIA A100/A10/RTX 30xx+ GPUs with negligible precision loss.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        # Enable cuDNN auto-tuner for optimal kernel selection
        torch.backends.cudnn.benchmark = True
        # Allow TF32 on Ampere+ GPUs (A100, RTX 30xx, etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Report GPU info
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
        print(f"  GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
        print(f"  cuDNN benchmark: ENABLED")
        print(f"  TF32 (Ampere+):  ENABLED")
    else:
        device = torch.device("cpu")
        print(f"  No GPU detected, using CPU.")
        print(f"  Note: Install CUDA-enabled PyTorch for GPU acceleration.")
    return device


def train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, use_amp):
    """
    Runs one full training epoch with optional Automatic Mixed Precision (AMP).
    
    AMP Optimization:
        - Forward pass runs in FP16 (half precision) via torch.amp.autocast,
          reducing GPU memory usage by ~50% and enabling Tensor Core acceleration.
        - Backward pass uses GradScaler to scale the loss, preventing FP16 gradient
          underflow while maintaining training stability.
        - optimizer.step() is called through the scaler, which unscales gradients
          before the update and skips steps with inf/nan gradients.
    
    Data Transfer Optimization:
        - non_blocking=True enables asynchronous CPU→GPU memory copies that overlap
          with computation on the GPU, hiding data transfer latency.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for user_feats, item_feats, targets in train_loader:
        # GPU Optimization: non_blocking=True for async CPU→GPU transfer
        # This overlaps data transfer with GPU computation from previous batch
        user_feats = {k: v.to(device, non_blocking=True) for k, v in user_feats.items()}
        item_feats = {k: v.to(device, non_blocking=True) for k, v in item_feats.items()}
        targets = targets.to(device, non_blocking=True)

        # GPU Optimization: AMP autocast for FP16 forward pass
        # Eligible ops (matmul, linear, conv) run in FP16, others stay FP32
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            scores, _, _ = model(user_feats, item_feats)
            loss = criterion(scores, targets)

        # GPU Optimization: GradScaler for stable FP16 backward pass
        optimizer.zero_grad(set_to_none=True)  # set_to_none=True saves memory vs zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


@torch.no_grad()
def evaluate(model, val_loader, criterion, device, use_amp):
    """
    Evaluates model on validation set with AMP inference optimization.
    
    torch.no_grad() eliminates gradient computation and storage,
    reducing memory usage and speeding up inference by ~20-30%.
    AMP autocast further accelerates the forward pass in FP16.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_scores = []
    all_targets = []

    for user_feats, item_feats, targets in val_loader:
        user_feats = {k: v.to(device, non_blocking=True) for k, v in user_feats.items()}
        item_feats = {k: v.to(device, non_blocking=True) for k, v in item_feats.items()}
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            scores, _, _ = model(user_feats, item_feats)
            loss = criterion(scores, targets)

        total_loss += loss.item()
        num_batches += 1

        all_scores.append(scores.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    avg_loss = total_loss / num_batches
    all_scores = np.concatenate(all_scores)
    all_targets = np.concatenate(all_targets)

    # Sigmoid to convert dot-product scores to probabilities for AUC
    probs = 1.0 / (1.0 + np.exp(-all_scores))
    auc = roc_auc_score(all_targets, probs)

    return avg_loss, auc


def train_two_tower():
    """
    Main training pipeline for the Two-Tower model with full GPU optimization.
    
    GPU Optimization Summary:
        1. Device Selection: Auto-detects CUDA GPU vs CPU fallback
        2. cuDNN Benchmark: Auto-tunes convolution kernels for fixed input sizes
        3. TF32 Precision: Enables TensorFloat-32 on Ampere+ GPUs
        4. AMP (FP16): Mixed precision training via torch.amp.autocast + GradScaler
        5. pin_memory: Pre-stages CPU tensors in page-locked memory for faster DMA
        6. non_blocking: Overlaps CPU→GPU data transfer with GPU computation
        7. set_to_none: optimizer.zero_grad(set_to_none=True) avoids memset overhead
        8. torch.compile: (PyTorch 2.x) Fuses operations into optimized GPU kernels
    """
    print("=" * 60)
    print("  Two-Tower Deep Retrieval Model - GPU-Optimized Training")
    print("=" * 60)

    # --- Config ---
    EMBEDDING_DIM = 64
    HIDDEN_DIM = 128
    USER_EMBED_DIM = 32
    ITEM_EMBED_DIM = 32
    CAT_EMBED_DIM = 8
    BATCH_SIZE = 2048
    LEARNING_RATE = 1e-3
    EPOCHS = 20
    PATIENCE = 5  # Early stopping patience

    # --- GPU Setup ---
    print("\n[GPU Config]")
    device = get_device()
    use_amp = device.type == "cuda"  # Only enable AMP on CUDA (not CPU)
    print(f"  AMP (FP16):      {'ENABLED' if use_amp else 'DISABLED (CPU mode)'}")

    # --- Step 1: Load Data ---
    print("\nStep 1: Loading Data...")
    users, items, interactions = load_raw_data()
    print(f"  Users: {len(users)}, Items: {len(items)}, Interactions: {len(interactions)}")

    # --- Step 2: Encode Features ---
    print("\nStep 2: Encoding Features...")
    encoder = FeatureEncoder()
    encoder.fit(users, items)
    print(f"  Vocab sizes - Users: {encoder.num_users}, Items: {encoder.num_items}, "
          f"Categories: {encoder.num_categories}")

    # --- Step 3: Temporal Split ---
    print("\nStep 3: Splitting Data (Temporal)...")
    val_start = '2023-11-01'
    test_start = '2023-12-01'
    train_df, val_df, test_df = split_data(interactions, val_start, test_start)
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # --- Step 4: Create DataLoaders ---
    # GPU Optimization: pin_memory=True pre-stages tensors in page-locked (pinned)
    # memory, enabling faster async DMA transfers to GPU via non_blocking=True
    print("\nStep 4: Creating DataLoaders...")
    use_pin_memory = device.type == "cuda"
    train_loader, val_loader = create_dataloaders(
        train_df, val_df, users, items, encoder,
        batch_size=BATCH_SIZE,
        pin_memory=use_pin_memory,
    )
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print(f"  pin_memory:    {'ENABLED' if use_pin_memory else 'DISABLED (CPU mode)'}")

    # --- Step 5: Build Model ---
    print("\nStep 5: Building Two-Tower Model...")
    user_tower = UserTower(
        num_users=encoder.num_users,
        num_genders=encoder.num_genders,
        num_devices=encoder.num_devices,
        num_personas=encoder.num_personas,
        user_embed_dim=USER_EMBED_DIM,
        cat_embed_dim=CAT_EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=EMBEDDING_DIM,
    )
    item_tower = ItemTower(
        num_items=encoder.num_items,
        num_categories=encoder.num_categories,
        item_embed_dim=ITEM_EMBED_DIM,
        cat_embed_dim=CAT_EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=EMBEDDING_DIM,
    )
    model = TwoTowerModel(user_tower, item_tower).to(device)

    # GPU Optimization: torch.compile() fuses operations into optimized CUDA kernels
    # Provides 10-30% speedup on PyTorch 2.x with compatible GPUs
    if hasattr(torch, 'compile') and device.type == "cuda":
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("  torch.compile:   ENABLED (reduce-overhead mode)")
        except Exception as e:
            print(f"  torch.compile:   SKIPPED ({e})")
    else:
        print("  torch.compile:   SKIPPED (requires PyTorch 2.x + CUDA)")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # --- Step 6: Optimizer & Loss ---
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=2
    )
    criterion = nn.BCEWithLogitsLoss()

    # GPU Optimization: GradScaler for stable mixed-precision training
    # Scales loss to prevent FP16 gradient underflow during backward pass
    scaler = torch.amp.GradScaler(enabled=use_amp)

    # --- Step 7: Training Loop ---
    print("\nStep 7: Training...")
    print("-" * 60)
    best_auc = 0.0
    patience_counter = 0

    # GPU Optimization: Track peak GPU memory for profiling
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion,
                                     device, scaler, use_amp)
        val_loss, val_auc = evaluate(model, val_loader, criterion, device, use_amp)

        elapsed = time.time() - start_time
        lr = optimizer.param_groups[0]['lr']

        # GPU memory reporting
        mem_info = ""
        if device.type == "cuda":
            peak_mem = torch.cuda.max_memory_allocated() / (1024**3)
            mem_info = f" | GPU Mem: {peak_mem:.2f} GB"

        print(f"  Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val AUC: {val_auc:.4f} | "
              f"LR: {lr:.6f} | "
              f"Time: {elapsed:.1f}s{mem_info}")

        # Learning rate scheduling
        scheduler.step(val_auc)

        # Early stopping / checkpointing
        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_DIR / "two_tower_model.pt")
            print(f"  >>> New best AUC: {val_auc:.4f} - Model saved!")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    print("-" * 60)
    print(f"  Best Validation AUC: {best_auc:.4f}")

    # Final GPU memory summary
    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"  Peak GPU Memory:  {peak_mem:.2f} GB")

    # --- Step 8: Save Encoder ---
    print("\nStep 8: Saving Artifacts...")
    with open(MODEL_DIR / "feature_encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)

    config = {
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
        "user_embed_dim": USER_EMBED_DIM,
        "item_embed_dim": ITEM_EMBED_DIM,
        "cat_embed_dim": CAT_EMBED_DIM,
        "best_val_auc": best_auc,
        "epochs_trained": epoch,
        "gpu_optimizations": {
            "amp_fp16": use_amp,
            "cudnn_benchmark": device.type == "cuda",
            "tf32_enabled": device.type == "cuda",
            "pin_memory": use_pin_memory,
            "non_blocking_transfer": True,
            "torch_compile": hasattr(torch, 'compile') and device.type == "cuda",
            "grad_set_to_none": True,
        }
    }
    with open(MODEL_DIR / "two_tower_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print(f"  Model saved to: {MODEL_DIR / 'two_tower_model.pt'}")
    print(f"  Encoder saved to: {MODEL_DIR / 'feature_encoder.pkl'}")
    print(f"  Config saved to: {MODEL_DIR / 'two_tower_config.json'}")
    print("=" * 60)


if __name__ == "__main__":
    train_two_tower()
