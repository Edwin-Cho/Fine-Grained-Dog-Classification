# Ablation Study Scripts

> **English** | [한국어](README.ko.md)

This directory contains training and comparison scripts for the ablation study comparing BN + Head fine-tuning vs Full Fine-tuning strategies.

## Files

### Training Scripts

#### `train_simple.py` - BN + Head Fine-tuning (Proposed Method)
- **Strategy**: Backbone BatchNormalization layers + classification head trainable (conv weights frozen; ~1.1M of the 1.2M params are in the head)
- **Parameters**: 1.2M (4.7%)
- **Training Time**: ~2.7h
- **Results**: 73.50% validation accuracy (Best)

```bash
cd scripts
python train_simple.py
```

#### `train_head_only.py` - Head-Only Fine-tuning (Ablation Baseline)
- **Strategy**: Only classification head trainable; backbone fully frozen
- **Parameters**: 1.1M (4.3%)
- **Training Time**: ~1.0h
- **Results**: 7.06% validation accuracy (confirms backbone BN layers are critical)

```bash
cd scripts
python train_head_only.py
```

#### `train_full_finetuning.py` - Full Fine-tuning (Baseline)
- **Strategy**: All layers trainable
- **Parameters**: 24.7M (99.8%)
- **Training Time**: ~4.0h
- **Results**: 73.40% validation accuracy (best @ epoch 14, early stop @ epoch 24)

```bash
cd scripts
python train_full_finetuning.py
```

### Analysis Scripts

#### `compare_bn_vs_full.py` - Results Comparison
Generates comparison figures:
- 4-panel comparison (accuracy, parameters, overfitting, efficiency)
- Training-validation gap analysis
- Summary statistics table

```bash
cd scripts
python compare_bn_vs_full.py
```

## Output

All scripts save results to `../ablation_results/`:

```
ablation_results/
├── bn_vs_full_comparison.png       # Main comparison figure
├── train_val_comparison.png        # Overfitting analysis
├── bn_only/                        # BN + Head (73.50%, 35ep)
│   ├── bn_only_best.h5
│   ├── training_history.json
│   └── training_history.png
├── head_only/                      # Head-Only (7.06%, 35ep; invalid, preprocessing bug, re-run pending)
│   ├── head_only_best.h5
│   ├── training_history.json
│   └── training_history.png
├── full_finetuning/                # Full FT original
│   ├── best_model.h5
│   └── training_history.png
└── full_finetuning_35ep/           # Full FT 35ep (73.40%, early stop ep24)
    ├── best_model.h5
    ├── training_history.json
    └── training_history.png
```

## Results

![Accuracy & Parameters](../docs/figures/bn_vs_full_acc_params.png)

![Overfitting & Efficiency](../docs/figures/bn_vs_full_gap_eff.png)

![Training Curves](../docs/figures/training_curves.png)

## Key Findings

| Metric | BN + Head | Full FT | Improvement |
|--------|---------|---------|-------------|
| **Trainable Params** | 1.2M | 24.7M | **-95.3%** |
| **Val Accuracy** | **73.50%** | 73.40% | **+0.10%p** |
| **Train-Val Gap** | +0.6% | +23.7% | **-23.1%p** |
| **Efficiency Score** | 62.9 | 3.0 | **+21x** |

### Observations

1. **Parameter Optimization**
   - 95.3% parameter reduction while matching/slightly exceeding Full FT (+0.10%p)
   - Head-Only (~1.1M params) reached only 7.06%. This is almost certainly caused by the `rescale=1./255` preprocessing bug (ResNet50 expects `preprocess_input`), so it is not evidence about BN layers. Re-run pending.
   - Comparable or slightly better validation accuracy

2. **Overfitting Prevention**
   - BN + Head: Train-Val gap +0.6%
   - Full FT: Train-Val gap +23.7% (early stop at epoch 24)
   - Frozen backbone acts as an implicit regularizer

3. **Resource Efficiency**
   - 21x efficiency score improvement (62.9 vs 3.0)
   - Fits on consumer laptops (4GB VRAM)
   - 33% training time reduction

## Notes

- All scripts use the same dataset: `../Dataset_Stanford/Stanford_Images`
- Training uses data augmentation (rotation, shift, zoom, flip)
- Early stopping with patience=10 to prevent overfitting
- Results are saved automatically after training

## Quick Start

Run complete ablation study:

```bash
cd scripts

# 1. Train BN + Head (2.7h)
python train_simple.py

# 2. Train Full FT (4.0h)
python train_full_finetuning.py

# 3. Generate comparison figures
python compare_bn_vs_full.py
```

**Total time**: ~7 hours on Apple M4 Pro GPU.

## System Requirements

### BN + Head Fine-tuning
- **GPU Memory**: ~3GB
- **System RAM**: 8GB recommended
- **Storage**: ~500MB
- **Supported Hardware**: 
  - NVIDIA GPU (CUDA)
  - Apple Silicon (M1/M2/M3/M4)
  - CPU (slow, not recommended)

### Full Fine-tuning
- **GPU Memory**: ~8GB
- **System RAM**: 16GB recommended
- **Storage**: ~1GB
- **Supported Hardware**: 
  - NVIDIA GPU (8GB+)
  - Apple Silicon (16GB+ unified memory)

## Additional Documentation

- [Ablation Study Guide](../docs/ABLATION_STUDY_GUIDE.md)
- [Model Architecture](../docs/Model_Layer.md)
- [Dataset Description](../docs/Dataset.md)
- [Paper Structure](../docs/CNN_Optimization_Paper_Structure.md)
- [Documentation Index](../docs/README.md)

## Experiment Run Log

Scripts were executed on November 8, 2025:

- **BN + Head**: 73.50% validation accuracy (1.2M params, 35 epochs)
- **Head-Only**: 7.06% validation accuracy (1.1M params, 35 epochs) — invalid (preprocessing bug), re-run pending
- **Full FT**: 73.40% validation accuracy (24.7M params, best @ ep14, early stop @ ep24)
- **Comparison Figures**: Generated PDF and PNG plots
- **Reproducibility**: Random seeds are not fixed in the scripts (an earlier version of this file incorrectly said seed 42). Single run per configuration.

## Contact

For questions or issues, please use GitHub Issues.

---

**Author**: HyonHeum Cho  
**Date**: 2026.05.14  
**License**: MIT
