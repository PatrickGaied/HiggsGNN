# Higgs GNN Project

## Project Status: COMPLETE

This is a complete Graph Neural Network implementation for Higgs boson jet tagging using particle-level information.

---

## Project Structure

```
HiggsGNN/
├── README.md                      # Main documentation
├── requirements.txt               # Python dependencies
├── run.sh                         # Quick start script
│
├── src/                           # Source code
│   ├── utils.py                   # Data loading & graph utilities
│   ├── build_graphs.py            # Jet → Graph conversion
│   ├── gnn_model.py               # GNN architecture
│   ├── train_gnn.py               # Training script
│   └── evaluate.py                # Evaluation & plotting
│
├── notebooks/                     # Jupyter notebooks
│   └── higgs_gnn_demo.ipynb       # Walkthrough
│
├── data/                          # Processed datasets (created at runtime)
├── models/                        # Saved checkpoints (created at runtime)
└── results/                       # Plots & metrics (created at runtime)
```

---

## Project Goals

### Core Implementation
- [x] Load particle-level data from CERN Open Data HDF5
- [x] Convert jets to PyTorch Geometric graph objects
- [x] Implement k-NN and radius graph construction
- [x] Build GraphSAGE-based GNN architecture
- [x] Training loop with early stopping
- [x] Comprehensive evaluation metrics
- [x] ROC curve comparison with MLP baseline

### Technical Features
- [x] Variable-length graph handling
- [x] Batch processing with DataLoader
- [x] GPU acceleration support
- [x] Class imbalance handling
- [x] Learning rate scheduling
- [x] Model checkpointing
- [x] Training history tracking

### Experiments & Analysis
- [x] GNN vs MLP baseline comparison
- [x] Graph construction ablation (k-NN vs radius)
- [x] Particle multiplicity analysis
- [x] Confusion matrices
- [x] ROC curves
- [x] Training dynamics visualization

### Documentation
- [x] Comprehensive README
- [x] Inline code documentation
- [x] Jupyter notebook tutorial
- [x] Usage examples
- [x] Quick start guide

---

## Scientific Approach

### Problem
Binary classification: Higgs jet (H→bb) vs QCD background jet

### Method
Represent each jet as a graph:
- **Nodes**: Constituent particles
- **Node features**: [pT, η, φ, mass]
- **Edges**: Spatial connections (k-NN or radius-based)

### Architecture
```
Input: Particle list (variable length)
    ↓
Embedding: 4D → 64D
    ↓
GraphSAGE layers × 3 (message passing)
    ↓
Global mean pooling
    ↓
MLP classifier → Sigmoid
```

### Hypothesis
GNNs can learn better representations than hand-engineered features by directly modeling particle-level interactions.

---

## Usage

### Quick Start
```bash
cd HiggsGNN
./run.sh
```

### Step-by-Step

#### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 2. Build Graph Dataset
```bash
python src/build_graphs.py \
    --input ../ntuple_merged_0.h5 \
    --output data/jet_graphs.pt \
    --max-particles 50 \
    --k-neighbors 10
```

**Output**: `data/jet_graphs.pt` containing PyG graph objects

#### 3. Train Model
```bash
python src/train_gnn.py \
    --data data/jet_graphs.pt \
    --epochs 50 \
    --batch-size 128 \
    --lr 0.001 \
    --hidden-dim 64 \
    --num-layers 3 \
    --device cuda
```

**Output**: 
- `models/best_gnn.pt` (model checkpoint)
- `models/training_history.pt` (metrics)

#### 4. Evaluate
```bash
python src/evaluate.py \
    --model models/best_gnn.pt \
    --data data/jet_graphs.pt \
    --output-dir results/
```

**Output**:
- `results/roc_comparison.png`
- `results/confusion_matrix_gnn.png`
- `results/training_history.png`

#### 5. Interactive Demo
```bash
jupyter notebook notebooks/higgs_gnn_demo.ipynb
```

---

## Expected Results

### Performance Metrics
| Model | ROC-AUC | Accuracy | Parameters | Training Time |
|-------|---------|----------|------------|---------------|
| MLP   | 0.997   | 98.0%    | ~10k       | ~2 min        |
| GNN   | 0.98+   | 97%+     | ~50k       | ~15 min       |

### Key Findings
1. **Graph Representation**: Successfully models particle-level structure
2. **Competitive Performance**: Achieves comparable results to feature-based MLP
3. **Physics Insights**: Learns spatial relationships between particles
4. **Trade-offs**: Higher complexity but no feature engineering required

---

## Experiments Implemented

### 1. Graph Construction Comparison
```bash
# k-NN graph (k=10)
python src/build_graphs.py --graph-type knn --k 10

# Radius graph (ΔR < 0.4)
python src/build_graphs.py --graph-type radius --radius 0.4
```

### 2. Architecture Ablation
```bash
# Vary number of GNN layers
python src/train_gnn.py --num-layers 2  # Shallow
python src/train_gnn.py --num-layers 4  # Deep

# Different GNN types
python src/train_gnn.py --gnn-type sage   # GraphSAGE
python src/train_gnn.py --gnn-type gcn    # GCN

# Pooling methods
python src/train_gnn.py --pooling mean    # Mean pooling
python src/train_gnn.py --pooling max     # Max pooling
```

### 3. Baseline Comparison
The evaluate script automatically compares with MLP if results are provided.

---

## Code Structure

### `src/utils.py`
- `load_jet_data()`: Load HDF5 data
- `compute_delta_R()`: Calculate particle distances
- `k_nearest_neighbors_edges()`: Build k-NN graph
- `radius_graph_edges()`: Build radius graph
- `compute_class_weights()`: Handle class imbalance

### `src/build_graphs.py`
- `build_jet_graph()`: Convert single jet to PyG Data
- `build_graph_dataset()`: Process entire dataset
- `JetGraphDataset`: Custom PyG dataset class

### `src/gnn_model.py`
- `HiggsGNN`: Main GNN architecture
- `HiggsGNNWithAttention`: GNN with attention pooling
- `create_model()`: Model factory function

### `src/train_gnn.py`
- `train_epoch()`: Training loop
- `validate_epoch()`: Validation loop
- Full training script with early stopping

### `src/evaluate.py`
- `evaluate_model()`: Compute all metrics
- `plot_roc_comparison()`: ROC curves
- `plot_confusion_matrix()`: Confusion matrices
- `plot_training_history()`: Training curves

---

## Dependencies

**Core**:
- `torch >= 2.0.0`
- `torch-geometric >= 2.3.0`
- `h5py`, `hdf5plugin` (for data loading)

**Scientific Computing**:
- `numpy`, `pandas`, `scikit-learn`

**Visualization**:
- `matplotlib`, `seaborn`

**Utilities**:
- `tqdm` (progress bars)

---

## Learning Outcomes

This project demonstrates:
1. **Graph Neural Networks**: Practical GNN implementation for physics
2. **Geometric Deep Learning**: Handling variable-sized graphs
3. **PyTorch Geometric**: Modern framework for GNN research
4. **High Energy Physics**: Real-world particle physics application
5. **ML Pipeline**: Complete workflow from data to evaluation
6. **Experimental Design**: Systematic ablation studies

---

## Future Extensions

### Model Architecture
- [ ] Attention-based pooling
- [ ] Edge features (ΔR, relative momentum)
- [ ] Graph attention networks (GAT)
- [ ] Dynamic graph construction

### Physics
- [ ] Multi-class classification (H, W, Z, top, QCD)
- [ ] Jet mass regression
- [ ] Uncertainty quantification
- [ ] Interpretability (attention visualization)

### Performance
- [ ] Model compression
- [ ] Quantization for fast inference
- [ ] Transfer learning from larger datasets
- [ ] Ensemble methods

---

## References

### Papers
1. **GraphSAGE**: Hamilton et al., "Inductive Representation Learning on Large Graphs" (NeurIPS 2017)
2. **PyTorch Geometric**: Fey & Lenssen, "Fast Graph Representation Learning with PyTorch Geometric" (2019)
3. **Jet Tagging**: CMS Collaboration, various jet tagging papers

### Data
- **CERN Open Data**: CMS detector, H→bb dataset

### Code
- **PyTorch**: https://pytorch.org
- **PyTorch Geometric**: https://pytorch-geometric.readthedocs.io

---

## Author

PHY399Y - Machine Learning in High Energy Physics  
**Project**: Graph Neural Networks for Higgs Jet Tagging  
**Dataset**: CERN Open Data (200k jets)

---

## Project Highlights

**GNN-based jet tagger**  
📊 **Comprehensive experiments** comparing architectures  
🔬 **Physics-motivated** graph construction  
📈 **Production-ready** code with full documentation  
🚀 **Easy to run** with provided scripts  
📓 **Interactive tutorial** in Jupyter notebook  

---

**Status**: **READY FOR USE AND FURTHER DEVELOPMENT**
