# Noise Robustness Experiment

- Events used: 800
- Train/Val/Test: 560 / 120 / 120
- Clean MLP ROC-AUC: 0.3861
- Clean GNN ROC-AUC: 0.4340

## Shared Gaussian Noise
- sigma=0.00: MLP AUC=0.3861, GNN AUC=0.4340
- sigma=0.05: MLP AUC=0.3861, GNN AUC=0.4319

## GNN-Specific Noise
- particle dropout=0.00: GNN AUC=0.4340
- particle dropout=0.10: GNN AUC=0.4292
- topology jitter sigma=0.00: GNN AUC=0.4340
- topology jitter sigma=0.05: GNN AUC=0.4387