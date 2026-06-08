#!/bin/bash
# Quick start script for Higgs GNN project

echo "===================================="
echo "Higgs GNN Project - Quick Start"
echo "===================================="
echo ""

# Check Python version
python3 --version

# Check if virtual environment exists
if [ ! -d "../venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv ../venv
fi

echo "Activating virtual environment..."
source ../venv/bin/activate

echo ""
echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo ""
echo "===================================="
echo "Setup complete!"
echo "===================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Build graph dataset:"
echo "   python src/build_graphs.py --input ../ntuple_merged_0.h5 --output data/jet_graphs.pt"
echo ""
echo "2. Train GNN model:"
echo "   python src/train_gnn.py --data data/jet_graphs.pt --epochs 30"
echo ""
echo "3. Evaluate model:"
echo "   python src/evaluate.py --model models/best_gnn.pt --data data/jet_graphs.pt"
echo ""
echo "4. Or run the Jupyter notebook:"
echo "   jupyter notebook notebooks/higgs_gnn_demo.ipynb"
echo ""
