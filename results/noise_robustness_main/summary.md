# Noise Robustness Experiment

- Events used: 10,000
- Train/Val/Test: 7,000 / 1,500 / 1,500
- Clean MLP ROC-AUC: 0.9909
- Clean GNN ROC-AUC: 0.7863

## Shared Gaussian Noise
- sigma=0.00: MLP AUC=0.9909, GNN AUC=0.7863
- sigma=0.02: MLP AUC=0.9908, GNN AUC=0.7859
- sigma=0.05: MLP AUC=0.9909, GNN AUC=0.7852
- sigma=0.10: MLP AUC=0.9909, GNN AUC=0.7793
- sigma=0.20: MLP AUC=0.9898, GNN AUC=0.7666

## GNN-Specific Noise
- particle dropout=0.00: GNN AUC=0.7863
- particle dropout=0.05: GNN AUC=0.7851
- particle dropout=0.10: GNN AUC=0.7759
- particle dropout=0.20: GNN AUC=0.7812
- particle dropout=0.30: GNN AUC=0.7736
- topology jitter sigma=0.00: GNN AUC=0.7863
- topology jitter sigma=0.02: GNN AUC=0.7847
- topology jitter sigma=0.05: GNN AUC=0.7797
- topology jitter sigma=0.10: GNN AUC=0.7771
- topology jitter sigma=0.20: GNN AUC=0.7516