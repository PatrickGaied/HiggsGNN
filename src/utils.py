"""
Utility functions for Higgs GNN project.

Includes data loading, preprocessing, and helper functions.
"""

import numpy as np
import torch
import h5py
import hdf5plugin
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler


def load_jet_data(file_path: str, max_events: Optional[int] = None) -> Dict[str, np.ndarray]:
    """
    Load jet data from HDF5 file.
    
    Args:
        file_path: Path to HDF5 file
        max_events: Maximum number of events to load (None = all)
    
    Returns:
        Dictionary with jet-level and particle-level features
    """
    print(f"Loading data from {file_path}...")
    
    data = {}
    
    with h5py.File(file_path, 'r') as f:
        # Load labels
        data['fj_isH'] = f['fj_isH'][:max_events] if max_events else f['fj_isH'][:]
        data['fj_isQCD'] = f['fj_isQCD'][:max_events] if max_events else f['fj_isQCD'][:]
        
        # Load jet-level features (for comparison)
        jet_features = ['fj_pt', 'fj_eta', 'fj_phi', 'fj_mass', 'fj_sdmass']
        for feat in jet_features:
            if feat in f.keys():
                data[feat] = f[feat][:max_events] if max_events else f[feat][:]
        
        # Load particle-level features
        # Note: Particle features are stored as (n_jets, max_particles, n_features)
        particle_features = [
            'pfcand_ptrel',    # Relative pT
            'pfcand_etarel',   # Relative eta
            'pfcand_phirel',   # Relative phi
            'pfcand_mass',     # Particle mass
            'pfcand_charge',   # Charge
            'pfcand_erel',     # Relative energy
        ]
        
        for feat in particle_features:
            if feat in f.keys():
                data[feat] = f[feat][:max_events] if max_events else f[feat][:]
                print(f"  Loaded {feat}: {data[feat].shape}")
        
        # Store number of particles per jet if available
        if 'n_pfcands' in f.keys():
            data['n_pfcands'] = f['n_pfcands'][:max_events] if max_events else f['n_pfcands'][:]
    
    n_jets = len(data['fj_isH'])
    n_higgs = data['fj_isH'].sum()
    n_qcd = data['fj_isQCD'].sum()
    
    print(f"Loaded {n_jets:,} jets:")
    print(f"  Higgs: {n_higgs:,} ({100*n_higgs/n_jets:.1f}%)")
    print(f"  QCD: {n_qcd:,} ({100*n_qcd/n_jets:.1f}%)")
    
    return data


def compute_delta_R(eta1: float, phi1: float, eta2: float, phi2: float) -> float:
    """
    Compute ΔR distance between two particles.
    
    ΔR = sqrt(Δη² + Δφ²)
    """
    delta_eta = eta1 - eta2
    delta_phi = phi1 - phi2
    # Handle phi wraparound
    while delta_phi > np.pi:
        delta_phi -= 2 * np.pi
    while delta_phi < -np.pi:
        delta_phi += 2 * np.pi
    
    return np.sqrt(delta_eta**2 + delta_phi**2)


def compute_delta_R_matrix(eta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """
    Compute pairwise ΔR distance matrix for particles.
    
    Args:
        eta: Array of eta values (n_particles,)
        phi: Array of phi values (n_particles,)
    
    Returns:
        Distance matrix (n_particles, n_particles)
    """
    n = len(eta)
    dist = np.zeros((n, n))
    
    for i in range(n):
        for j in range(i+1, n):
            dr = compute_delta_R(eta[i], phi[i], eta[j], phi[j])
            dist[i, j] = dr
            dist[j, i] = dr
    
    return dist


def k_nearest_neighbors_edges(
    eta: np.ndarray, 
    phi: np.ndarray, 
    k: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build k-NN edge list in (eta, phi) space.
    
    Args:
        eta: Particle eta values
        phi: Particle phi values
        k: Number of neighbors
    
    Returns:
        edge_index: (2, num_edges) array of [source, target] indices
        edge_attr: (num_edges,) array of ΔR distances
    """
    n_particles = len(eta)
    if n_particles <= 1:
        return np.array([[], []], dtype=np.int64), np.array([])
    
    # Compute distance matrix
    dist_matrix = compute_delta_R_matrix(eta, phi)
    
    # For each particle, find k nearest neighbors
    edge_list = []
    edge_distances = []
    
    for i in range(n_particles):
        # Get distances to all other particles
        distances = dist_matrix[i].copy()
        distances[i] = np.inf  # Exclude self
        
        # Get k nearest neighbors
        k_actual = min(k, n_particles - 1)
        nearest_indices = np.argpartition(distances, k_actual)[:k_actual]
        
        for j in nearest_indices:
            edge_list.append([i, j])
            edge_distances.append(dist_matrix[i, j])
    
    if len(edge_list) == 0:
        return np.array([[], []], dtype=np.int64), np.array([])
    
    edge_index = np.array(edge_list, dtype=np.int64).T
    edge_attr = np.array(edge_distances, dtype=np.float32)
    
    return edge_index, edge_attr


def radius_graph_edges(
    eta: np.ndarray, 
    phi: np.ndarray, 
    r: float = 0.4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build radius graph: connect particles within ΔR < r.
    
    Args:
        eta: Particle eta values
        phi: Particle phi values
        r: Radius threshold
    
    Returns:
        edge_index: (2, num_edges) array
        edge_attr: (num_edges,) array of ΔR distances
    """
    n_particles = len(eta)
    if n_particles <= 1:
        return np.array([[], []], dtype=np.int64), np.array([])
    
    dist_matrix = compute_delta_R_matrix(eta, phi)
    
    edge_list = []
    edge_distances = []
    
    for i in range(n_particles):
        for j in range(i+1, n_particles):
            if dist_matrix[i, j] < r:
                edge_list.append([i, j])
                edge_list.append([j, i])  # Undirected
                edge_distances.append(dist_matrix[i, j])
                edge_distances.append(dist_matrix[i, j])
    
    if len(edge_list) == 0:
        return np.array([[], []], dtype=np.int64), np.array([])
    
    edge_index = np.array(edge_list, dtype=np.int64).T
    edge_attr = np.array(edge_distances, dtype=np.float32)
    
    return edge_index, edge_attr


def normalize_features(
    X_train: np.ndarray, 
    X_val: np.ndarray, 
    X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Standardize features using training set statistics.
    
    Returns:
        Normalized train, val, test sets and the fitted scaler
    """
    scaler = StandardScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_val_norm = scaler.transform(X_val)
    X_test_norm = scaler.transform(X_test)
    
    return X_train_norm, X_val_norm, X_test_norm, scaler


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """
    Compute class weights for imbalanced dataset.
    
    Args:
        labels: Binary labels (0 or 1)
    
    Returns:
        Tensor of class weights [weight_class_0, weight_class_1]
    """
    n_samples = len(labels)
    n_class_0 = (labels == 0).sum()
    n_class_1 = (labels == 1).sum()
    
    weight_0 = n_samples / (2 * n_class_0)
    weight_1 = n_samples / (2 * n_class_1)
    
    return torch.tensor([weight_0, weight_1], dtype=torch.float32)


def print_graph_statistics(edge_indices: List[np.ndarray], labels: np.ndarray):
    """
    Print statistics about the graph dataset.
    """
    n_graphs = len(edge_indices)
    n_edges = [edges.shape[1] for edges in edge_indices]
    
    print("\n=== GRAPH DATASET STATISTICS ===")
    print(f"Total graphs: {n_graphs:,}")
    print(f"Edges per graph:")
    print(f"  Mean: {np.mean(n_edges):.1f}")
    print(f"  Median: {np.median(n_edges):.0f}")
    print(f"  Min: {np.min(n_edges)}")
    print(f"  Max: {np.max(n_edges)}")
    
    print(f"\nLabel distribution:")
    print(f"  Class 0 (QCD): {(labels == 0).sum():,} ({100*(labels == 0).mean():.1f}%)")
    print(f"  Class 1 (Higgs): {(labels == 1).sum():,} ({100*(labels == 1).mean():.1f}%)")
