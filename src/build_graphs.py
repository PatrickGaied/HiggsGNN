"""
Convert jet data to PyTorch Geometric graph objects.

Each jet becomes a graph where:
- Nodes = particles in the jet
- Node features = [pt_rel, eta_rel, phi_rel, mass]
- Edges = k-NN or radius connections in (eta, phi) space
"""

import argparse
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from typing import List, Tuple, Optional
from tqdm import tqdm
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    load_jet_data, 
    k_nearest_neighbors_edges, 
    radius_graph_edges,
    print_graph_statistics
)


class JetGraphDataset(InMemoryDataset):
    """
    PyTorch Geometric dataset for jet graphs.
    """
    def __init__(
        self, 
        root: str,
        graph_list: List[Data],
        transform=None,
        pre_transform=None
    ):
        self.graph_list = graph_list
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = self.collate(graph_list)
    
    @property
    def raw_file_names(self):
        return []
    
    @property
    def processed_file_names(self):
        return ['data.pt']
    
    def download(self):
        pass
    
    def process(self):
        pass
    
    def len(self):
        return len(self.graph_list)
    
    def get(self, idx):
        return self.graph_list[idx]


def build_jet_graph(
    particle_features: np.ndarray,
    label: int,
    graph_type: str = 'knn',
    k: int = 10,
    radius: float = 0.4
) -> Optional[Data]:
    """
    Build a PyG Data object for a single jet.
    
    Args:
        particle_features: (n_particles, 4) array [pt, eta, phi, mass]
        label: Binary label (0=QCD, 1=Higgs)
        graph_type: 'knn' or 'radius'
        k: Number of neighbors for k-NN
        radius: Radius for radius graph
    
    Returns:
        PyG Data object or None if jet is invalid
    """
    # Remove zero-padded particles (those with pt=0)
    valid_mask = particle_features[:, 0] > 0
    if valid_mask.sum() == 0:
        return None
    
    particle_features = particle_features[valid_mask]
    n_particles = len(particle_features)
    
    if n_particles < 2:
        return None
    
    # Extract coordinates for edge construction
    pt = particle_features[:, 0]
    eta = particle_features[:, 1]
    phi = particle_features[:, 2]
    mass = particle_features[:, 3]
    
    # Build edges
    if graph_type == 'knn':
        edge_index, edge_attr = k_nearest_neighbors_edges(eta, phi, k)
    elif graph_type == 'radius':
        edge_index, edge_attr = radius_graph_edges(eta, phi, radius)
    else:
        raise ValueError(f"Unknown graph type: {graph_type}")
    
    # Handle case of no edges (isolated graph)
    if edge_index.shape[1] == 0:
        # Create at least one edge to avoid issues
        edge_index = np.array([[0, 1], [1, 0]], dtype=np.int64).T
        edge_attr = np.array([0.0, 0.0], dtype=np.float32)
    
    # Convert to PyTorch tensors
    x = torch.tensor(particle_features, dtype=torch.float32)
    edge_index = torch.tensor(edge_index, dtype=torch.long)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor([label], dtype=torch.float32)
    
    # Create PyG Data object
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        num_nodes=n_particles
    )
    
    return data


def build_graph_dataset(
    data_file: str,
    max_jets: Optional[int] = None,
    max_particles: int = 50,
    graph_type: str = 'knn',
    k: int = 10,
    radius: float = 0.4,
    verbose: bool = True
) -> Tuple[List[Data], np.ndarray]:
    """
    Build complete graph dataset from HDF5 file.
    
    Args:
        data_file: Path to HDF5 file
        max_jets: Maximum number of jets to process
        max_particles: Maximum particles to keep per jet
        graph_type: 'knn' or 'radius'
        k: k for k-NN graph
        radius: Radius for radius graph
        verbose: Print progress
    
    Returns:
        List of PyG Data objects and label array
    """
    # Load raw data
    raw_data = load_jet_data(data_file, max_events=max_jets)
    
    # Extract particle features
    # Note: Using relative features (ptrel, etarel, phirel) if available
    if 'pfcand_ptrel' in raw_data:
        pt = raw_data['pfcand_ptrel']
        eta = raw_data['pfcand_etarel']
        phi = raw_data['pfcand_phirel']
        
        # Handle mass - use energy if mass not available
        if 'pfcand_mass' in raw_data:
            mass = raw_data['pfcand_mass']
        elif 'pfcand_erel' in raw_data:
            mass = raw_data['pfcand_erel']  # Use energy as proxy
        else:
            mass = np.zeros_like(pt)
    else:
        raise ValueError("Particle-level features not found in dataset")
    
    # Get labels
    labels = raw_data['fj_isH'].astype(np.int64)
    n_jets = len(labels)
    
    if verbose:
        print(f"\n=== BUILDING GRAPH DATASET ===")
        print(f"Graph type: {graph_type}")
        if graph_type == 'knn':
            print(f"k-neighbors: {k}")
        else:
            print(f"Radius: {radius}")
        print(f"Max particles per jet: {max_particles}")
    
    # Build graphs
    graph_list = []
    valid_labels = []
    
    iterator = tqdm(range(n_jets), desc="Building graphs") if verbose else range(n_jets)
    
    for i in iterator:
        # Stack particle features
        particle_feats = np.stack([
            pt[i, :max_particles],
            eta[i, :max_particles],
            phi[i, :max_particles],
            mass[i, :max_particles]
        ], axis=1)
        
        # Build graph
        graph = build_jet_graph(
            particle_feats, 
            labels[i],
            graph_type=graph_type,
            k=k,
            radius=radius
        )
        
        if graph is not None:
            graph_list.append(graph)
            valid_labels.append(labels[i])
    
    valid_labels = np.array(valid_labels)
    
    if verbose:
        print(f"\nSuccessfully created {len(graph_list):,} graphs")
        print(f"Skipped {n_jets - len(graph_list):,} invalid jets")
        print_graph_statistics([g.edge_index.numpy() for g in graph_list], valid_labels)
    
    return graph_list, valid_labels


def main():
    parser = argparse.ArgumentParser(description='Build graph dataset from jet data')
    parser.add_argument('--input', type=str, default='../ntuple_merged_0.h5',
                        help='Input HDF5 file')
    parser.add_argument('--output', type=str, default='data/jet_graphs.pt',
                        help='Output file for graph dataset')
    parser.add_argument('--max-jets', type=int, default=None,
                        help='Maximum number of jets to process')
    parser.add_argument('--max-particles', type=int, default=50,
                        help='Maximum particles per jet')
    parser.add_argument('--graph-type', type=str, default='knn',
                        choices=['knn', 'radius'],
                        help='Graph construction method')
    parser.add_argument('--k', type=int, default=10,
                        help='k for k-NN graph')
    parser.add_argument('--radius', type=float, default=0.4,
                        help='Radius for radius graph')
    
    args = parser.parse_args()
    
    # Build graphs
    graph_list, labels = build_graph_dataset(
        data_file=args.input,
        max_jets=args.max_jets,
        max_particles=args.max_particles,
        graph_type=args.graph_type,
        k=args.k,
        radius=args.radius,
        verbose=True
    )
    
    # Save
    print(f"\nSaving graph dataset to {args.output}...")
    torch.save({
        'graphs': graph_list,
        'labels': labels,
        'config': {
            'max_particles': args.max_particles,
            'graph_type': args.graph_type,
            'k': args.k,
            'radius': args.radius
        }
    }, args.output)
    
    print("Graph dataset created successfully.")


if __name__ == '__main__':
    main()
