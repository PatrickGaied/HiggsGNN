"""
End-to-end robustness experiment comparing the MLP baseline and the GNN.

The script:
1. Loads a shared subset of the Higgs/QCD dataset
2. Builds one stratified train/val/test split used by both models
3. Trains an MLP on jet-level engineered features
4. Trains a GNN on particle-level graph representations
5. Evaluates both models under increasing Gaussian input noise
6. Evaluates the GNN under particle dropout and eta/phi topology jitter
7. Saves metrics, checkpoints, plots, and split indices
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import hdf5plugin  # noqa: F401  # Required to read the compressed dataset
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import TensorDataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.build_graphs import build_jet_graph
from src.gnn_model import create_model
from src.utils import compute_class_weights, k_nearest_neighbors_edges, load_jet_data, radius_graph_edges


MLP_FEATURES = [
    "fj_pt",
    "fj_eta",
    "fj_phi",
    "fj_mass",
    "fj_sdmass",
    "fj_doubleb",
    "fj_nbHadrons",
    "fj_ncHadrons",
    "fj_tau21",
    "fj_tau32",
    "npv",
    "rho",
    "fj_sdsj1_pt",
    "fj_sdsj1_eta",
    "fj_sdsj1_mass",
    "fj_sdsj2_pt",
    "fj_sdsj2_eta",
    "fj_sdsj2_mass",
]

DEFAULT_GAUSSIAN_LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20]
DEFAULT_DROPOUT_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.30]
DEFAULT_JITTER_LEVELS = [0.0, 0.02, 0.05, 0.10, 0.20]


@dataclass
class SplitBundle:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


class HiggsMLPClassifier(nn.Module):
    """MLP baseline matching the notebook architecture."""

    def __init__(self, input_size: int, hidden_sizes: Sequence[int], dropout_rate: float = 0.3):
        super().__init__()
        self.input_size = input_size
        self.hidden_sizes = list(hidden_sizes)
        self.dropout_rate = dropout_rate

        layers: List[nn.Module] = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def get_model_info(self) -> Dict[str, object]:
        total_params = sum(p.numel() for p in self.parameters())
        return {
            "total_params": total_params,
            "input_size": self.input_size,
            "hidden_sizes": self.hidden_sizes,
            "dropout_rate": self.dropout_rate,
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_float_list(values: str) -> List[float]:
    return [float(item.strip()) for item in values.split(",") if item.strip()]


def load_mlp_feature_matrix(file_path: str, max_events: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load the jet-level feature matrix used by the notebook baseline."""
    arrays = {}
    with h5py.File(file_path, "r") as handle:
        for feature in MLP_FEATURES + ["fj_isH"]:
            arrays[feature] = handle[feature][:max_events] if max_events else handle[feature][:]

    x = np.column_stack([arrays[feature] for feature in MLP_FEATURES]).astype(np.float32)
    y = arrays["fj_isH"].astype(np.int64)
    return x, y


def impute_and_scale_features(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, np.ndarray]:
    """Fill NaNs with train medians and standardize using train statistics."""
    medians = np.nanmedian(x_train, axis=0)

    def fill(x: np.ndarray) -> np.ndarray:
        x_out = x.copy()
        nan_mask = np.isnan(x_out)
        if nan_mask.any():
            row_idx, col_idx = np.where(nan_mask)
            x_out[row_idx, col_idx] = medians[col_idx]
        return x_out

    x_train_filled = fill(x_train)
    x_val_filled = fill(x_val)
    x_test_filled = fill(x_test)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_filled).astype(np.float32)
    x_val_scaled = scaler.transform(x_val_filled).astype(np.float32)
    x_test_scaled = scaler.transform(x_test_filled).astype(np.float32)
    return x_train_scaled, x_val_scaled, x_test_scaled, scaler, medians


def build_graph_list(
    raw_data: Dict[str, np.ndarray],
    labels: np.ndarray,
    max_particles: int,
    graph_type: str,
    k: int,
    radius: float,
) -> Tuple[List[Data], np.ndarray]:
    """Build graphs from already-loaded raw arrays and keep track of valid event indices."""
    pt = raw_data["pfcand_ptrel"]
    eta = raw_data["pfcand_etarel"]
    phi = raw_data["pfcand_phirel"]
    mass = raw_data["pfcand_mass"] if "pfcand_mass" in raw_data else raw_data["pfcand_erel"]

    graphs: List[Data] = []
    valid_indices: List[int] = []
    for idx in range(len(labels)):
        particle_feats = np.stack(
            [pt[idx, :max_particles], eta[idx, :max_particles], phi[idx, :max_particles], mass[idx, :max_particles]],
            axis=1,
        )
        graph = build_jet_graph(
            particle_features=particle_feats,
            label=int(labels[idx]),
            graph_type=graph_type,
            k=k,
            radius=radius,
        )
        if graph is not None:
            graphs.append(graph)
            valid_indices.append(idx)
    return graphs, np.array(valid_indices, dtype=np.int64)


def create_shared_splits(labels: np.ndarray, seed: int) -> SplitBundle:
    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=seed, stratify=labels)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        stratify=labels[temp_idx],
    )
    return SplitBundle(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def make_mlp_loaders(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int,
) -> Tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader]:
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32)))
    val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val.astype(np.float32)))
    test_ds = TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test.astype(np.float32)))
    train_loader = TorchDataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = TorchDataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = TorchDataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def make_gnn_loaders(
    train_graphs: Sequence[Data],
    val_graphs: Sequence[Data],
    test_graphs: Sequence[Data],
    batch_size: int,
) -> Tuple[PyGDataLoader, PyGDataLoader, PyGDataLoader]:
    train_loader = PyGDataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = PyGDataLoader(val_graphs, batch_size=batch_size, shuffle=False)
    test_loader = PyGDataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def binary_metrics(targets: np.ndarray, probabilities: np.ndarray) -> Dict[str, float]:
    predictions = (probabilities >= 0.5).astype(np.int64)
    try:
        roc_auc = roc_auc_score(targets, probabilities)
    except ValueError:
        roc_auc = float("nan")
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "roc_auc": float(roc_auc),
    }


def mean_binary_cross_entropy(targets: np.ndarray, probabilities: np.ndarray) -> float:
    probs = np.clip(probabilities.astype(np.float32), 1e-7, 1.0 - 1e-7)
    targets_tensor = torch.from_numpy(targets.astype(np.float32))
    probs_tensor = torch.from_numpy(probs)
    return float(nn.functional.binary_cross_entropy(probs_tensor, targets_tensor).item())


def evaluate_mlp(model: nn.Module, loader: TorchDataLoader, device: torch.device) -> Dict[str, object]:
    model.eval()
    probabilities: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            output = model(batch_x)
            probabilities.append(output.cpu().numpy())
            targets.append(batch_y.numpy())
    prob_array = np.concatenate(probabilities)
    target_array = np.concatenate(targets).astype(np.int64)
    return {"targets": target_array, "probabilities": prob_array, **binary_metrics(target_array, prob_array)}


def evaluate_gnn(model: nn.Module, loader: PyGDataLoader, device: torch.device) -> Dict[str, object]:
    model.eval()
    probabilities: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            probabilities.append(output.cpu().numpy())
            targets.append(batch.y.cpu().numpy())
    prob_array = np.concatenate(probabilities)
    target_array = np.concatenate(targets).astype(np.int64)
    return {"targets": target_array, "probabilities": prob_array, **binary_metrics(target_array, prob_array)}


def train_mlp(
    train_loader: TorchDataLoader,
    val_loader: TorchDataLoader,
    input_size: int,
    device: torch.device,
    y_train: np.ndarray,
    epochs: int,
    learning_rate: float,
    patience: int,
    hidden_sizes: Sequence[int],
    dropout: float,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    model = HiggsMLPClassifier(input_size=input_size, hidden_sizes=hidden_sizes, dropout_rate=dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)
    criterion = nn.BCELoss(reduction="none")
    class_weights = compute_class_weights(y_train).to(device)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_roc_auc": []}
    best_state = None
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            weights = torch.where(batch_y == 1, class_weights[1], class_weights[0])
            weighted_loss = (loss * weights).mean()
            weighted_loss.backward()
            optimizer.step()
            train_losses.append(weighted_loss.item())

        val_result = evaluate_mlp(model, val_loader, device)
        val_loss = mean_binary_cross_entropy(val_result["targets"], val_result["probabilities"])
        scheduler.step(val_loss)

        history["train_loss"].append(float(np.mean(train_losses)))
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_result["accuracy"])
        history["val_roc_auc"].append(val_result["roc_auc"])

        print(
            f"MLP epoch {epoch + 1:02d}/{epochs}: "
            f"train_loss={history['train_loss'][-1]:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_result['accuracy']:.4f} "
            f"val_auc={val_result['roc_auc']:.4f}"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"MLP early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gnn(
    train_loader: PyGDataLoader,
    val_loader: PyGDataLoader,
    device: torch.device,
    y_train: np.ndarray,
    epochs: int,
    learning_rate: float,
    patience: int,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    gnn_type: str,
    pooling: str,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    model = create_model(
        model_type="gnn",
        input_dim=4,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout_rate=dropout,
        gnn_type=gnn_type,
        pooling=pooling,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6)
    criterion = nn.BCELoss(reduction="none")
    class_weights = compute_class_weights(y_train).to(device)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_roc_auc": []}
    best_state = None
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch.y)
            weights = torch.where(batch.y == 1, class_weights[1], class_weights[0])
            weighted_loss = (loss * weights).mean()
            weighted_loss.backward()
            optimizer.step()
            train_losses.append(weighted_loss.item())

        val_result = evaluate_gnn(model, val_loader, device)
        val_loss = mean_binary_cross_entropy(val_result["targets"], val_result["probabilities"])
        scheduler.step(val_loss)

        history["train_loss"].append(float(np.mean(train_losses)))
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_result["accuracy"])
        history["val_roc_auc"].append(val_result["roc_auc"])

        print(
            f"GNN epoch {epoch + 1:02d}/{epochs}: "
            f"train_loss={history['train_loss'][-1]:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_result['accuracy']:.4f} "
            f"val_auc={val_result['roc_auc']:.4f}"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"GNN early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def collect_graph_feature_std(graphs: Sequence[Data]) -> torch.Tensor:
    stacked = torch.cat([graph.x for graph in graphs], dim=0)
    return stacked.std(dim=0).clamp_min(1e-6)


def add_tabular_gaussian_noise(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma == 0:
        return x.copy()
    noise = rng.normal(loc=0.0, scale=sigma, size=x.shape).astype(np.float32)
    return x + noise


def rebuild_edges_from_features(x: torch.Tensor, graph_type: str, k: int, radius: float) -> Tuple[torch.Tensor, torch.Tensor]:
    eta = x[:, 1].cpu().numpy()
    phi = x[:, 2].cpu().numpy()
    if graph_type == "knn":
        edge_index, edge_attr = k_nearest_neighbors_edges(eta, phi, k)
    else:
        edge_index, edge_attr = radius_graph_edges(eta, phi, radius)
    if edge_index.shape[1] == 0:
        edge_index = np.array([[0, 1], [1, 0]], dtype=np.int64).T
        edge_attr = np.array([0.0, 0.0], dtype=np.float32)
    return (
        torch.tensor(edge_index, dtype=torch.long),
        torch.tensor(edge_attr, dtype=torch.float32).unsqueeze(-1),
    )


def clone_graph(graph: Data) -> Data:
    return Data(
        x=graph.x.clone(),
        edge_index=graph.edge_index.clone(),
        edge_attr=graph.edge_attr.clone() if graph.edge_attr is not None else None,
        y=graph.y.clone(),
        num_nodes=int(graph.num_nodes),
    )


def add_graph_gaussian_noise(
    graph: Data,
    sigma: float,
    feature_std: torch.Tensor,
    rng: np.random.Generator,
) -> Data:
    graph_out = clone_graph(graph)
    if sigma > 0:
        noise = rng.normal(loc=0.0, scale=1.0, size=tuple(graph_out.x.shape)).astype(np.float32)
        graph_out.x = graph_out.x + torch.from_numpy(noise) * feature_std
        graph_out.x[:, 0] = graph_out.x[:, 0].clamp_min(0.0)
    return graph_out


def apply_particle_dropout(graph: Data, drop_rate: float, rng: np.random.Generator) -> Data:
    if drop_rate <= 0 or graph.num_nodes <= 2:
        return clone_graph(graph)

    keep_mask = rng.random(graph.num_nodes) > drop_rate
    if keep_mask.sum() < 2:
        chosen = rng.choice(graph.num_nodes, size=2, replace=False)
        keep_mask[:] = False
        keep_mask[chosen] = True

    keep_indices = np.where(keep_mask)[0]
    mapping = -np.ones(graph.num_nodes, dtype=np.int64)
    mapping[keep_indices] = np.arange(len(keep_indices))

    edge_index_np = graph.edge_index.cpu().numpy()
    edge_mask = keep_mask[edge_index_np[0]] & keep_mask[edge_index_np[1]]
    filtered_edges = edge_index_np[:, edge_mask]
    if filtered_edges.shape[1] > 0:
        remapped_edges = mapping[filtered_edges]
    else:
        remapped_edges = np.array([[0, 1], [1, 0]], dtype=np.int64).T

    new_x = graph.x[torch.from_numpy(keep_mask)]
    if filtered_edges.shape[1] > 0 and graph.edge_attr is not None:
        new_edge_attr = graph.edge_attr[torch.from_numpy(edge_mask)]
    else:
        new_edge_attr = torch.tensor([[0.0], [0.0]], dtype=torch.float32)

    return Data(
        x=new_x.clone(),
        edge_index=torch.tensor(remapped_edges, dtype=torch.long),
        edge_attr=new_edge_attr.clone(),
        y=graph.y.clone(),
        num_nodes=int(new_x.shape[0]),
    )


def apply_topology_jitter(
    graph: Data,
    sigma: float,
    feature_std: torch.Tensor,
    rng: np.random.Generator,
    graph_type: str,
    k: int,
    radius: float,
) -> Data:
    graph_out = clone_graph(graph)
    if sigma > 0:
        jitter = rng.normal(loc=0.0, scale=1.0, size=(graph_out.num_nodes, 2)).astype(np.float32)
        graph_out.x[:, 1:3] = graph_out.x[:, 1:3] + torch.from_numpy(jitter) * feature_std[1:3]
        edge_index, edge_attr = rebuild_edges_from_features(graph_out.x, graph_type, k, radius)
        graph_out.edge_index = edge_index
        graph_out.edge_attr = edge_attr
    return graph_out


def evaluate_mlp_under_gaussian_noise(
    model: nn.Module,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    batch_size: int,
    levels: Sequence[float],
    seed: int,
) -> List[Dict[str, float]]:
    rng = np.random.default_rng(seed)
    results = []
    for sigma in levels:
        noisy_x = add_tabular_gaussian_noise(x_test, sigma=sigma, rng=rng)
        loader = TorchDataLoader(
            TensorDataset(torch.from_numpy(noisy_x), torch.from_numpy(y_test.astype(np.float32))),
            batch_size=batch_size,
            shuffle=False,
        )
        metrics = evaluate_mlp(model, loader, device)
        results.append({"level": float(sigma), **{k: float(v) for k, v in metrics.items() if k not in {"targets", "probabilities"}}})
    return results


def evaluate_gnn_under_transform(
    model: nn.Module,
    graphs: Sequence[Data],
    device: torch.device,
    batch_size: int,
    levels: Sequence[float],
    transform_name: str,
    transform_fn,
) -> List[Dict[str, float]]:
    results = []
    for level in levels:
        transformed = [transform_fn(graph, float(level)) for graph in graphs]
        loader = PyGDataLoader(transformed, batch_size=batch_size, shuffle=False)
        metrics = evaluate_gnn(model, loader, device)
        results.append(
            {"level": float(level), "transform": transform_name, **{k: float(v) for k, v in metrics.items() if k not in {"targets", "probabilities"}}}
        )
    return results


def plot_shared_noise_curves(
    mlp_results: Sequence[Dict[str, float]],
    gnn_results: Sequence[Dict[str, float]],
    output_path: Path,
) -> None:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot([row["level"] for row in mlp_results], [row["roc_auc"] for row in mlp_results], marker="o", label="MLP")
    plt.plot([row["level"] for row in gnn_results], [row["roc_auc"] for row in gnn_results], marker="o", label="GNN")
    plt.xlabel("Gaussian noise sigma")
    plt.ylabel("ROC-AUC")
    plt.title("Shared Input Noise Robustness")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot([row["level"] for row in mlp_results], [row["accuracy"] for row in mlp_results], marker="o", label="MLP")
    plt.plot([row["level"] for row in gnn_results], [row["accuracy"] for row in gnn_results], marker="o", label="GNN")
    plt.xlabel("Gaussian noise sigma")
    plt.ylabel("Accuracy")
    plt.title("Shared Input Noise Accuracy")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_gnn_specific_curves(
    dropout_results: Sequence[Dict[str, float]],
    jitter_results: Sequence[Dict[str, float]],
    output_path: Path,
) -> None:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot([row["level"] for row in dropout_results], [row["roc_auc"] for row in dropout_results], marker="o")
    plt.xlabel("Particle dropout rate")
    plt.ylabel("ROC-AUC")
    plt.title("GNN Robustness to Particle Dropout")
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot([row["level"] for row in jitter_results], [row["roc_auc"] for row in jitter_results], marker="o")
    plt.xlabel("Eta/Phi jitter sigma")
    plt.ylabel("ROC-AUC")
    plt.title("GNN Robustness to Topology Jitter")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def flatten_results(results: Dict[str, object]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for experiment_name, payload in results.items():
        if isinstance(payload, list):
            for item in payload:
                row = {"experiment": experiment_name}
                row.update(item)
                rows.append(row)
    return pd.DataFrame(rows)


def resolve_input_path(path_str: str) -> Path:
    candidate = Path(path_str)
    if candidate.exists():
        return candidate.resolve()

    script_root = Path(__file__).resolve().parents[2]
    fallback = script_root / path_str
    if fallback.exists():
        return fallback.resolve()

    alt = script_root / "ntuple_merged_0.h5"
    if alt.exists():
        return alt.resolve()

    raise FileNotFoundError(f"Could not resolve dataset path from '{path_str}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MLP-vs-GNN robustness experiment")
    parser.add_argument("--input", type=str, default="../ntuple_merged_0.h5", help="Path to the HDF5 dataset")
    parser.add_argument("--output-dir", type=str, default="results/noise_robustness", help="Where to save artifacts")
    parser.add_argument("--max-events", type=int, default=12000, help="Maximum number of jets to use")
    parser.add_argument("--max-particles", type=int, default=50, help="Maximum particles per graph")
    parser.add_argument("--graph-type", type=str, default="knn", choices=["knn", "radius"])
    parser.add_argument("--k", type=int, default=10, help="k for k-NN graph construction")
    parser.add_argument("--radius", type=float, default=0.4, help="Radius for radius graph construction")
    parser.add_argument("--mlp-epochs", type=int, default=25)
    parser.add_argument("--gnn-epochs", type=int, default=12)
    parser.add_argument("--mlp-batch-size", type=int, default=1024)
    parser.add_argument("--gnn-batch-size", type=int, default=64)
    parser.add_argument("--mlp-lr", type=float, default=1e-3)
    parser.add_argument("--gnn-lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--gnn-type", type=str, default="sage", choices=["sage", "gcn"])
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "add"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--gaussian-levels", type=str, default="0.0,0.02,0.05,0.10,0.20")
    parser.add_argument("--dropout-levels", type=str, default="0.0,0.05,0.10,0.20,0.30")
    parser.add_argument("--jitter-levels", type=str, default="0.0,0.02,0.05,0.10,0.20")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    gaussian_levels = parse_float_list(args.gaussian_levels)
    dropout_levels = parse_float_list(args.dropout_levels)
    jitter_levels = parse_float_list(args.jitter_levels)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    input_path = resolve_input_path(args.input)
    print(f"Loading MLP and GNN data from {input_path}...")
    mlp_x, mlp_y = load_mlp_feature_matrix(str(input_path), max_events=args.max_events)
    raw_data = load_jet_data(str(input_path), max_events=args.max_events)
    graphs, valid_indices = build_graph_list(
        raw_data=raw_data,
        labels=mlp_y,
        max_particles=args.max_particles,
        graph_type=args.graph_type,
        k=args.k,
        radius=args.radius,
    )
    print(f"Constructed {len(graphs):,} valid graphs from {len(mlp_y):,} events")

    mlp_x = mlp_x[valid_indices]
    labels = mlp_y[valid_indices]
    raw_indices = valid_indices.copy()
    split = create_shared_splits(labels, seed=args.seed)

    np.savez(
        output_dir / "split_indices.npz",
        raw_indices=raw_indices,
        train=raw_indices[split.train_idx],
        val=raw_indices[split.val_idx],
        test=raw_indices[split.test_idx],
    )

    x_train = mlp_x[split.train_idx]
    x_val = mlp_x[split.val_idx]
    x_test = mlp_x[split.test_idx]
    y_train = labels[split.train_idx]
    y_val = labels[split.val_idx]
    y_test = labels[split.test_idx]

    x_train_scaled, x_val_scaled, x_test_scaled, scaler, medians = impute_and_scale_features(x_train, x_val, x_test)

    train_loader_mlp, val_loader_mlp, test_loader_mlp = make_mlp_loaders(
        x_train_scaled, y_train, x_val_scaled, y_val, x_test_scaled, y_test, batch_size=args.mlp_batch_size
    )

    train_graphs = [graphs[idx] for idx in split.train_idx]
    val_graphs = [graphs[idx] for idx in split.val_idx]
    test_graphs = [graphs[idx] for idx in split.test_idx]
    train_loader_gnn, val_loader_gnn, test_loader_gnn = make_gnn_loaders(
        train_graphs, val_graphs, test_graphs, batch_size=args.gnn_batch_size
    )

    print("\nTraining MLP baseline...")
    mlp_model, mlp_history = train_mlp(
        train_loader=train_loader_mlp,
        val_loader=val_loader_mlp,
        input_size=x_train_scaled.shape[1],
        device=device,
        y_train=y_train,
        epochs=args.mlp_epochs,
        learning_rate=args.mlp_lr,
        patience=args.patience,
        hidden_sizes=[128, 64, 32, 16],
        dropout=args.dropout,
    )
    clean_mlp = evaluate_mlp(mlp_model, test_loader_mlp, device)

    print("\nTraining GNN...")
    gnn_model, gnn_history = train_gnn(
        train_loader=train_loader_gnn,
        val_loader=val_loader_gnn,
        device=device,
        y_train=y_train,
        epochs=args.gnn_epochs,
        learning_rate=args.gnn_lr,
        patience=args.patience,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        gnn_type=args.gnn_type,
        pooling=args.pooling,
    )
    clean_gnn = evaluate_gnn(gnn_model, test_loader_gnn, device)

    print("\nRunning noisy evaluation...")
    graph_feature_std = collect_graph_feature_std(train_graphs)
    mlp_noise_results = evaluate_mlp_under_gaussian_noise(
        model=mlp_model,
        x_test=x_test_scaled,
        y_test=y_test,
        device=device,
        batch_size=args.mlp_batch_size,
        levels=gaussian_levels,
        seed=args.seed,
    )

    gaussian_rng = np.random.default_rng(args.seed + 1)
    gnn_gaussian_results = evaluate_gnn_under_transform(
        model=gnn_model,
        graphs=test_graphs,
        device=device,
        batch_size=args.gnn_batch_size,
        levels=gaussian_levels,
        transform_name="gaussian",
        transform_fn=lambda graph, level: add_graph_gaussian_noise(
            graph=graph,
            sigma=level,
            feature_std=graph_feature_std * level,
            rng=gaussian_rng,
        ),
    )

    dropout_rng = np.random.default_rng(args.seed + 2)
    gnn_dropout_results = evaluate_gnn_under_transform(
        model=gnn_model,
        graphs=test_graphs,
        device=device,
        batch_size=args.gnn_batch_size,
        levels=dropout_levels,
        transform_name="particle_dropout",
        transform_fn=lambda graph, level: apply_particle_dropout(graph=graph, drop_rate=level, rng=dropout_rng),
    )

    jitter_rng = np.random.default_rng(args.seed + 3)
    gnn_jitter_results = evaluate_gnn_under_transform(
        model=gnn_model,
        graphs=test_graphs,
        device=device,
        batch_size=args.gnn_batch_size,
        levels=jitter_levels,
        transform_name="topology_jitter",
        transform_fn=lambda graph, level: apply_topology_jitter(
            graph=graph,
            sigma=level,
            feature_std=graph_feature_std * level,
            rng=jitter_rng,
            graph_type=args.graph_type,
            k=args.k,
            radius=args.radius,
        ),
    )

    results_payload = {
        "config": vars(args),
        "clean_mlp": {k: float(v) for k, v in clean_mlp.items() if k not in {"targets", "probabilities"}},
        "clean_gnn": {k: float(v) for k, v in clean_gnn.items() if k not in {"targets", "probabilities"}},
        "mlp_gaussian_noise": mlp_noise_results,
        "gnn_gaussian_noise": gnn_gaussian_results,
        "gnn_particle_dropout": gnn_dropout_results,
        "gnn_topology_jitter": gnn_jitter_results,
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(results_payload, handle, indent=2)

    dataframe = flatten_results(results_payload)
    dataframe.to_csv(output_dir / "metrics.csv", index=False)

    plot_shared_noise_curves(mlp_noise_results, gnn_gaussian_results, output_dir / "shared_noise_curves.png")
    plot_gnn_specific_curves(gnn_dropout_results, gnn_jitter_results, output_dir / "gnn_specific_noise_curves.png")

    torch.save(
        {
            "model_state_dict": mlp_model.state_dict(),
            "history": mlp_history,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "medians": medians,
            "feature_names": MLP_FEATURES,
        },
        output_dir / "mlp_checkpoint.pt",
    )
    torch.save(
        {
            "model_state_dict": gnn_model.state_dict(),
            "history": gnn_history,
            "model_info": gnn_model.get_model_info(),
        },
        output_dir / "gnn_checkpoint.pt",
    )

    summary_lines = [
        "# Noise Robustness Experiment",
        "",
        f"- Events used: {len(labels):,}",
        f"- Train/Val/Test: {len(split.train_idx):,} / {len(split.val_idx):,} / {len(split.test_idx):,}",
        f"- Clean MLP ROC-AUC: {results_payload['clean_mlp']['roc_auc']:.4f}",
        f"- Clean GNN ROC-AUC: {results_payload['clean_gnn']['roc_auc']:.4f}",
        "",
        "## Shared Gaussian Noise",
    ]
    for mlp_row, gnn_row in zip(mlp_noise_results, gnn_gaussian_results):
        summary_lines.append(
            f"- sigma={mlp_row['level']:.2f}: MLP AUC={mlp_row['roc_auc']:.4f}, GNN AUC={gnn_row['roc_auc']:.4f}"
        )
    summary_lines.extend(["", "## GNN-Specific Noise"])
    for row in gnn_dropout_results:
        summary_lines.append(f"- particle dropout={row['level']:.2f}: GNN AUC={row['roc_auc']:.4f}")
    for row in gnn_jitter_results:
        summary_lines.append(f"- topology jitter sigma={row['level']:.2f}: GNN AUC={row['roc_auc']:.4f}")
    (output_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    print("\nExperiment complete.")
    print(f"Results saved to {output_dir}")
    print(f"Clean MLP ROC-AUC: {results_payload['clean_mlp']['roc_auc']:.4f}")
    print(f"Clean GNN ROC-AUC: {results_payload['clean_gnn']['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
