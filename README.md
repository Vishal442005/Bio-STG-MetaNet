# Bio-STG-MetaNet: 3D Euclidean Graph-Temporal Network for Subject-Independent EEG Alcoholism Screening

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Scientific Integrity & Reproducibility Notice**:  
> This repository implements a **strictly leak-free, subject-disjoint** evaluation of `Bio-STG-MetaNet` across the **full 122-subject UCI Begleiter EEG dataset** (`11,074` trials; 77 Alcoholic, 45 Control) and external **OpenNeuro `ds005907`** validation (`300` epochs across 30 subjects).  
> All model parameters (`31,844`), cross-validation splits (`StratifiedGroupKFold` with nested `GroupShuffleSplit` early stopping), and reported metrics are generated directly by [`run_leakfree_benchmark.py`](run_leakfree_benchmark.py) and logged in [`results/`](results/). Legacy experimental scripts from earlier iterations have been archived in [`archive_legacy_experiments/`](archive_legacy_experiments/).

---

## Key Architectural Design (31,844 Parameters)

`Bio-STG-MetaNet` (implemented in [`src/models/bio_stg_metanet.py`](src/models/bio_stg_metanet.py)) is a lean, identifiable spatial-temporal graph network grounded in **3D Euclidean electrode geometry**:

1. **Channel-Equivariant Multi-Scale `TemporalNodeEncoder`**:  
   Processes each electrode time-series independently with shared two-scale 1D/2D-equivalent temporal filters (`k=15` fast oscillatory, `k=31` slow ERP/theta, `stride=2`), grouped temporal refinement (`groups=4`), and mean+max temporal pooling to produce 64-D node embeddings without channel-identity memorization.
2. **Biophysically Constrained 3D Graph Attention (`BioDGATLayer`)**:  
   Fuses a static 3D Euclidean volume-conduction adjacency matrix $\mathbf{A}_{\text{phys}}$ (computed from standard 10-05/10-20 cranial coordinates in [`src/data/electrode_coords.py`](src/data/electrode_coords.py)) with dynamic scaled dot-product attention $\mathbf{A}_{\text{dyn}}$ via a learnable convex gate $\alpha = \sigma(\alpha_{\text{logit}}) \approx 0.624$:
   $$\mathbf{A}_{\text{hyb}} = \alpha \mathbf{A}_{\text{phys}} + (1 - \alpha) \mathbf{A}_{\text{dyn}}$$
3. **Attentive Spatial Node Pooling (`AttnPool`) & Calibrated Linear Head**:  
   Computes interpretable electrode importance weights (highlighting parieto-occipital sites `POZ`, `PO1`, `PO2`, `OZ`, `P2`) and outputs binary diagnostic logits (`Control` vs. `Alcoholic`).

---

## Leak-Free Benchmark Results (Full 122-Subject UCI, 5-Fold `StratifiedGroupKFold`)

Every fold enforces **zero subject overlap** between training, inner validation (`GroupShuffleSplit` 85%/15% for checkpoint selection), and outer test sets.

| Model | Params | Trial Acc (%) | Trial ROC-AUC (%) | Subject Acc (%) | Subject AUC (%) | GPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla CNN** | 77,250 | **69.06 ± 7.32** | 73.12 | 72.23 | 74.81 | 0.76 |
| **ShallowFBCSPNet** | 99,562 | 68.39 ± 5.33 | 73.56 | 70.57 | 79.14 | **0.33** |
| **EEGNet** | **2,338** | 67.21 ± 5.70 | 73.75 | **74.57** | **84.31** | 0.56 |
| **EEGConformer** | 134,178 | 66.14 ± 6.60 | 73.48 | 68.83 | 81.81 | 1.70 |
| **CNN-LSTM** | 351,170 | 66.11 ± 4.65 | 70.72 | 67.17 | 78.23 | 1.21 |
| **DeepConvNet** | 102,227 | 61.29 ± 7.81 | **76.21** | 60.67 | 83.61 | 0.78 |
| **Bio-STG-MetaNet (Ours)** | 31,844 | 60.00 ± 4.61 | 70.26 | 60.73 | 74.40 | 2.21 |

### Trial-Level Biometric Leakage Diagnostic (Stratified 5-Fold vs. Subject-Disjoint 5-Fold `GroupKFold`)

Comparing trial-level random splitting (`StratifiedKFold`, where trials from the same person appear in both train and test) against strict subject-disjoint `GroupKFold` exposes severe biometric overfitting in unconstrained baselines:

| Model | Trial-Level Stratified Acc (%) | Subject-Disjoint GroupKFold Acc (%) | Leakage Inflation Gap |
| :--- | :---: | :---: | :---: |
| **Vanilla CNN** | 94.02 ± 0.58 | 69.06 ± 7.32 | **+24.96%** |
| **ShallowFBCSPNet** | 93.77 ± 0.11 | 68.39 ± 5.33 | **+25.38%** |
| **EEGNet** | 82.05 ± 1.19 | 67.21 ± 5.70 | **+14.83%** |
| **Bio-STG-MetaNet** | 66.19 ± 2.44 | 60.00 ± 4.61 | **+6.19%** (lowest leakage gap) |

### Clinical 19-Channel Sub-Montage & OpenNeuro `ds005907` External Validation

- **Clinical 19-Channel (`GroupKFold`)**: `Bio-STG-MetaNet` retains virtually identical accuracy (`60.27% ± 3.25%` trial, `60.70%` subject, `69.87%` AUC), while `EEGNet` (`70.20%` trial, `76.94%` AUC, `75.43%` subject) and `ShallowFBCSPNet` (`70.20%` trial, `74.83%` AUC, `77.13%` subject) improve on reduced 10-20 channels.
- **OpenNeuro `ds005907` (30 Subjects, 300 Epochs)**: In-domain 5-fold `GroupKFold` ROC-AUC is highest for `Bio-STG-MetaNet` (`54.97%`, Acc `49.67%`), while zero-shot UCI-to-OpenNeuro transfer reaches `61.67%` trial / `70.00%` subject (`ShallowFBCSPNet`) and `62.96%` AUC (`EEGConformer`), vs. `49.00%` trial / `54.12%` AUC (`Bio-STG-MetaNet`), reflecting cross-cohort domain shift.

---

## Repository Structure

```text
├── run_leakfree_benchmark.py        # Single unified entry point (Tracks A-G)
├── src/
│   ├── data/
│   │   ├── electrode_coords.py      # 61-ch (10-05) & 19-ch (10-20) 3D coordinates + A_phys
│   │   ├── uci_loader.py            # Full 122-subject UCI loader & cache (11,074 trials)
│   │   └── openneuro_processor.py   # OpenNeuro ds005907 BIDS loader
│   ├── models/
│   │   ├── bio_stg_metanet.py       # Lean 31,844-param BioSTG_MetaNet
│   │   └── baselines.py             # EEGNet, ShallowFBCSPNet, DeepConvNet, Conformer, CNN-LSTM, CNN
│   └── training/
│       ├── trainer.py               # Nested subject-disjoint StratifiedGroupKFold trainer
│       └── metrics.py               # Trial-level & subject-level clinical metrics
├── scripts/                         # Publication figure generation & manuscript verification
├── results/                         # Raw CSV/NPZ outputs from run_leakfree_benchmark.py
├── plots/                           # 19 publication figures generated from results/
└── archive_legacy_experiments/      # Archived pre-reboot scripts
```

---

## Quick Start

```bash
pip install -r requirements.txt
```

Verify the `BioSTG_MetaNet` model forward pass and parameter count:

```python
import torch
from src.models import BioSTG_MetaNet

model = BioSTG_MetaNet(num_channels=61, time_steps=256)
x = torch.randn(4, 61, 256)
logits, attn, adj = model(x, return_interpretability=True)
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
print(f"Logits: {logits.shape}, Spatial Attn: {attn.shape}, Hybrid Adj: {adj.shape}")
```

Run the complete leak-free benchmark suite (Tracks A–G):

```bash
python -u run_leakfree_benchmark.py
```
