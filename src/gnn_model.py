"""
Graph Neural Network model for Higgs jet tagging.

Architecture:
- Input embedding layer
- Multiple GraphSAGE/GCN layers with BatchNorm + ReLU + Dropout
- Global pooling
- MLP classification head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GCNConv, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.data import Data, Batch
from typing import Optional


class HiggsGNN(nn.Module):
    """
    Graph Neural Network for Higgs vs QCD jet classification.
    """
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout_rate: float = 0.3,
        gnn_type: str = 'sage',
        pooling: str = 'mean'
    ):
        """
        Args:
            input_dim: Number of node features (4: pt, eta, phi, mass)
            hidden_dim: Hidden dimension for GNN layers
            num_layers: Number of message passing layers
            dropout_rate: Dropout probability
            gnn_type: Type of GNN layer ('sage' or 'gcn')
            pooling: Global pooling method ('mean', 'max', 'add')
        """
        super(HiggsGNN, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.gnn_type = gnn_type
        self.pooling = pooling
        
        # Input embedding layer
        self.input_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # GNN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            if gnn_type == 'sage':
                conv = SAGEConv(hidden_dim, hidden_dim)
            elif gnn_type == 'gcn':
                conv = GCNConv(hidden_dim, hidden_dim)
            else:
                raise ValueError(f"Unknown GNN type: {gnn_type}")
            
            self.convs.append(conv)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Xavier initialization for linear layers."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            data: PyG Data/Batch object with x, edge_index, batch
        
        Returns:
            Predictions (batch_size,) in range [0, 1]
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Input embedding
        x = self.input_encoder(x)
        
        # Message passing layers
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
        
        # Global pooling (per-graph)
        if self.pooling == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling == 'add':
            x = global_add_pool(x, batch)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")
        
        # Classification
        out = self.classifier(x)
        
        return out.squeeze(-1)
    
    def get_model_info(self) -> dict:
        """Get model architecture information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'dropout_rate': self.dropout_rate,
            'gnn_type': self.gnn_type,
            'pooling': self.pooling
        }
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class HiggsGNNWithAttention(nn.Module):
    """
    GNN with attention-based global pooling.
    """
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout_rate: float = 0.3,
        gnn_type: str = 'sage'
    ):
        super(HiggsGNNWithAttention, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.gnn_type = gnn_type
        
        # Input encoder
        self.input_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # GNN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            if gnn_type == 'sage':
                conv = SAGEConv(hidden_dim, hidden_dim)
            elif gnn_type == 'gcn':
                conv = GCNConv(hidden_dim, hidden_dim)
            else:
                raise ValueError(f"Unknown GNN type: {gnn_type}")
            
            self.convs.append(conv)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Attention mechanism for pooling
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Encode
        x = self.input_encoder(x)
        
        # Message passing
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout_rate, training=self.training)
        
        # Attention pooling
        attn_weights = self.attention(x)  # (num_nodes, 1)
        attn_weights = torch.softmax(attn_weights, dim=0)  # Normalize per graph
        
        # Weighted sum per graph
        graph_embeddings = []
        for i in range(batch.max().item() + 1):
            mask = (batch == i)
            node_feats = x[mask]
            node_attn = attn_weights[mask]
            graph_emb = (node_feats * node_attn).sum(dim=0)
            graph_embeddings.append(graph_emb)
        
        x = torch.stack(graph_embeddings)
        
        # Classify
        out = self.classifier(x)
        
        return out.squeeze(-1)
    
    def get_model_info(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'dropout_rate': self.dropout_rate,
            'gnn_type': self.gnn_type,
            'pooling': 'attention'
        }


def create_model(
    model_type: str = 'gnn',
    input_dim: int = 4,
    hidden_dim: int = 64,
    num_layers: int = 3,
    dropout_rate: float = 0.3,
    gnn_type: str = 'sage',
    pooling: str = 'mean'
) -> nn.Module:
    """
    Factory function to create GNN models.
    
    Args:
        model_type: 'gnn' or 'gnn_attention'
        input_dim: Node feature dimension
        hidden_dim: Hidden layer dimension
        num_layers: Number of GNN layers
        dropout_rate: Dropout probability
        gnn_type: 'sage' or 'gcn'
        pooling: 'mean', 'max', 'add' (ignored for attention model)
    
    Returns:
        GNN model
    """
    if model_type == 'gnn':
        model = HiggsGNN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            gnn_type=gnn_type,
            pooling=pooling
        )
    elif model_type == 'gnn_attention':
        model = HiggsGNNWithAttention(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            gnn_type=gnn_type
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model
