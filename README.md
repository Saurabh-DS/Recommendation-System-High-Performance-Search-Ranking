# SmartSearch-Recommendation-System: High-Performance Search Ranking

This project implements a Senior-level Data Science solution for an E-commerce SmartSearch-Recommendation-System. It focuses on scalability, business metrics, and code robustness.

## Project Structure

```text
my_project/
├── data/
│   ├── raw/            # Synthetic Parquet files
│   └── models/         # Model artifacts & Feature store
├── src/
│   ├── 00_data_generator.py # Synthetic data simulation
│   ├── 01_eda.py            # Business hypothesis testing
│   ├── 02_train.py          # LightGBM training pipeline
│   ├── 03_export_features.py# Feature store population
│   ├── 04_predict.py        # Real-time inference simulation
│   ├── 05_evaluation.py     # Slice analysis & Failure report
│   ├── data_loader.py       # Load, Split & QA
│   ├── features.py          # Production feature engineering
│   ├── model.py             # LightGBM model definitions
│   ├── dl_model.py          # Two-Tower Neural Network (PyTorch)
│   ├── dl_dataset.py        # DL data pipelines & encoding
│   ├── dl_train.py          # Two-Tower training loop
│   └── dl_extract_embeddings.py # Embedding extraction & retrieval
├── tests/
│   └── test_features.py  # Unit tests for logic
├── requirements.txt
└── README.md
```

## Key Features

- **Production-Ready**: Focused on Business Metrics (CVR/Latency) over raw accuracy.
- **Two-Stage Architecture**: Deep Retrieval (Two-Tower NN) + Tree-Based Ranking (LightGBM).
- **GPU-Optimized Training**: AMP (FP16), GradScaler, torch.compile, pin_memory, non_blocking transfers.
- **Robust Pipeline**: Includes temporal splits, cold-start handling, and feature smoothing.
- **High Performance**: Inference latency < 10ms for 100 items (simulations verified).
- **Quality Assured**: 100% test coverage on core feature engineering logic.

## GPU Optimization Details

The Two-Tower deep learning pipeline is built with **8 production-grade GPU optimizations** that auto-activate when a CUDA GPU is detected and gracefully fall back to CPU:

| Optimization | Where | What It Does |
|---|---|---|
| **AMP (FP16)** | `dl_train.py`, `dl_extract_embeddings.py` | `torch.amp.autocast` runs forward passes in half-precision, halving GPU memory and enabling Tensor Core acceleration |
| **GradScaler** | `dl_train.py` | Scales loss to prevent FP16 gradient underflow during backward pass |
| **cuDNN Benchmark** | `dl_train.py` | `cudnn.benchmark=True` auto-tunes convolution kernel selection for fixed input sizes |
| **TF32 Precision** | `dl_train.py` | Enables TensorFloat-32 on Ampere+ GPUs (A100, RTX 30xx) for ~3x matmul speedup |
| **torch.compile** | `dl_train.py` | PyTorch 2.x graph-level kernel fusion for 10-30% training speedup |
| **pin_memory** | `dl_dataset.py` | Pre-stages tensors in page-locked host memory for faster async DMA to GPU |
| **non_blocking** | `dl_train.py`, `dl_extract_embeddings.py` | Overlaps CPU→GPU data transfer with GPU computation |
| **set_to_none** | `dl_train.py` | `optimizer.zero_grad(set_to_none=True)` avoids memset overhead vs filling with zeros |

## How to Run

### Stage 1: Tree-Based Ranking (LightGBM)
1. Install dependencies: `pip install -r requirements.txt`
2. Generate Data: `python src/00_data_generator.py`
3. Run EDA: `python -m src.01_eda`
4. Train Model: `python -m src.02_train`
5. Export Features: `python -m src.03_export_features`
6. Test Inference: `python src/04_predict.py`
7. Run Evaluation: `python -m src.05_evaluation`
8. Run Tests: `pytest`

### Stage 2: Deep Retrieval (Two-Tower Neural Network)
9. Train Two-Tower Model: `python -m src.dl_train`
10. Extract Embeddings: `python -m src.dl_extract_embeddings`
