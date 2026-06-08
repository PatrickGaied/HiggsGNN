# Higgs Jet Tagging with Graph Neural Networks

## Project Overview

This project implements a Graph Neural Network (GNN) approach to Higgs boson jet identification using particle-level information. Unlike the baseline MLP model that uses hand-engineered high-level jet features, this GNN model represents each jet as a graph of its constituent particles and learns directly from particle kinematics.

## Scientific Motivation

High-energy physics jets are naturally graph-structured objects: each jet consists of particles with spatial relationships in the detector. Traditional approaches (like our MLP baseline) summarize jets using engineered features (mass, substructure variables, etc.). GNNs can potentially learn better representations by directly modeling particle-level interactions.

## Task

**Binary Classification**: Higgs jet (signal) vs QCD jet (background)

- **Input**: Variable number of particles per jet, each with [pT, η, φ, mass]
- **Output**: Probability that jet originated from a Higgs boson decay
- **Dataset**: CERN Open Data H→bb jets (200k events)

## Architecture

### Graph Construction
- **Nodes**: Particles in a jet
- **Node features**: [pt, eta, phi, mass] (4D)
- **Edges**: k-nearest neighbors in (η, φ) space (default k=10)
- **Alternative**: Radius graph with ΔR < 0.4

### GNN Model
```
Input: Variable-length particle list
  ↓
Embedding Layer (4 → 64)
  ↓
GraphSAGE × 3 layers (64 → 64 → 64)
  + BatchNorm + ReLU + Dropout(0.3)
  ↓
Global Mean Pooling
  ↓
MLP Head (64 → 128 → 64 → 1)
  ↓
Sigmoid → Probability
```

## Project Structure

```
HiggsGNN/
├── src/
│   ├── build_graphs.py      # Convert jets to PyG graphs
│   ├── gnn_model.py          # GNN architecture
│   ├── train_gnn.py          # Training script
│   ├── evaluate.py           # Evaluation & metrics
│   └── utils.py              # Helper functions
├── notebooks/
│   └── higgs_gnn_demo.ipynb  # End-to-end demonstration
├── data/                      # Processed graph datasets
├── models/                    # Saved model checkpoints
├── results/                   # Plots and metrics
└── README.md
```

## Installation

```bash
# Core dependencies
pip install torch torchvision
pip install torch-geometric
pip install h5py hdf5plugin numpy pandas matplotlib seaborn scikit-learn

# Verify PyG installation
python -c "import torch_geometric; print(torch_geometric.__version__)"
```

## Usage

### 1. Build Graph Dataset
```bash
python src/build_graphs.py \
    --input ../ntuple_merged_0.h5 \
    --output data/jet_graphs.pt \
    --max-particles 50 \
    --k-neighbors 10
```

### 2. Train GNN Model
```bash
python src/train_gnn.py \
    --data data/jet_graphs.pt \
    --epochs 50 \
    --batch-size 128 \
    --lr 0.001 \
    --device cuda
```

### 3. Evaluate and Compare
```bash
python src/evaluate.py \
    --gnn-model models/best_gnn.pt \
    --mlp-model ../higgs_ml_classifier.ipynb \
    --test-data data/jet_graphs.pt \
    --output results/
```

### 4. Run Full Demo
Open `notebooks/higgs_gnn_demo.ipynb` in Jupyter

## Key Experiments

### 1. GNN vs MLP Baseline
Compare particle-level GNN against feature-based MLP using identical test sets.

**Hypothesis**: GNN should achieve higher ROC-AUC by learning particle interactions.

### 2. Graph Construction Methods
- k-NN (k=8, 10, 16): Connect each particle to k nearest neighbors
- Radius: Connect particles within ΔR < 0.4

**Hypothesis**: k-NN provides better connectivity for sparse jets.

### 3. Ablation Study
- Vary GNN depth (2, 3, 4 layers)
- Compare aggregation methods (mean, max, attention pooling)

## Expected Results

- **ROC-AUC**: 0.98+ (comparable or better than MLP)
- **Advantage**: Better handling of jet substructure
- **Challenge**: Longer training time, more parameters

## Baseline Comparison

| Model | Features | ROC-AUC | Accuracy | Parameters |
|-------|----------|---------|----------|------------|
| MLP   | 18 high-level | 0.997 | 98.0% | ~10k |
| GNN   | Particle-level | TBD | TBD | ~50k |

## Physics Insights

The GNN model can potentially:
- Learn jet substructure patterns automatically
- Identify boosted topologies (collimated particles)
- Distinguish b-quark signatures via particle multiplicities
- Generalize to different jet pT ranges

## References

1. **Dataset**: CMS Open Data - H→bb jet tagging
2. **GNN Framework**: PyTorch Geometric (Fey & Lenssen, 2019)
3. **Graph Construction**: ΔR-based particle connections (HEPML community standard)
4. **Baseline**: MLP classifier from `../higgs_ml_classifier.ipynb`
