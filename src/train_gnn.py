"""
Training script for Higgs GNN model.

Includes:
- Data loading and splitting
- Training loop with early stopping
- Validation monitoring
- Model checkpointing
"""

import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.gnn_model import create_model
from src.utils import compute_class_weights


def train_epoch(model, loader, criterion, optimizer, device, class_weights=None):
    """
    Train for one epoch.
    
    Returns:
        Average loss and accuracy
    """
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    for batch in loader:
        batch = batch.to(device)
        
        optimizer.zero_grad()
        output = model(batch)
        
        # Compute loss
        loss = criterion(output, batch.y)
        
        # Apply class weights if provided
        if class_weights is not None:
            weights = torch.where(batch.y == 1, class_weights[1], class_weights[0])
            loss = (loss * weights).mean()
        else:
            loss = loss.mean()
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Store predictions
        preds = (output > 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(batch.y.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    accuracy = accuracy_score(all_targets, all_preds)
    
    return avg_loss, accuracy


def validate_epoch(model, loader, criterion, device):
    """
    Validate for one epoch.
    
    Returns:
        Loss, accuracy, and ROC-AUC
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            
            loss = criterion(output, batch.y)
            total_loss += loss.mean().item()
            
            preds = (output > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch.y.cpu().numpy())
            all_probs.extend(output.cpu().numpy())
    
    avg_loss = total_loss / len(loader)
    accuracy = accuracy_score(all_targets, all_preds)
    
    try:
        roc_auc = roc_auc_score(all_targets, all_probs)
    except:
        roc_auc = 0.0
    
    return avg_loss, accuracy, roc_auc


def main():
    parser = argparse.ArgumentParser(description='Train Higgs GNN')
    parser.add_argument('--data', type=str, default='data/jet_graphs.pt',
                        help='Path to graph dataset')
    parser.add_argument('--output-dir', type=str, default='models',
                        help='Output directory for model checkpoints')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                        help='Weight decay (L2 regularization)')
    parser.add_argument('--hidden-dim', type=int, default=64,
                        help='Hidden dimension')
    parser.add_argument('--num-layers', type=int, default=3,
                        help='Number of GNN layers')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    parser.add_argument('--gnn-type', type=str, default='sage',
                        choices=['sage', 'gcn'],
                        help='GNN layer type')
    parser.add_argument('--pooling', type=str, default='mean',
                        choices=['mean', 'max', 'add'],
                        help='Global pooling method')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--use-class-weights', action='store_true',
                        help='Use class weights for imbalanced data')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print(f"\nLoading graph dataset from {args.data}...")
    data_dict = torch.load(args.data)
    graph_list = data_dict['graphs']
    labels = data_dict['labels']
    
    print(f"Loaded {len(graph_list):,} graphs")
    print(f"  Higgs: {labels.sum():,} ({100*labels.mean():.1f}%)")
    print(f"  QCD: {(1-labels).sum():,} ({100*(1-labels.mean()):.1f}%)")
    
    # Split data
    indices = np.arange(len(graph_list))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.3, random_state=args.seed, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=args.seed, stratify=labels[temp_idx]
    )
    
    train_graphs = [graph_list[i] for i in train_idx]
    val_graphs = [graph_list[i] for i in val_idx]
    test_graphs = [graph_list[i] for i in test_idx]
    
    print(f"\nData split:")
    print(f"  Train: {len(train_graphs):,} graphs")
    print(f"  Val: {len(val_graphs):,} graphs")
    print(f"  Test: {len(test_graphs):,} graphs")
    
    # Create data loaders
    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print(f"\n=== MODEL ARCHITECTURE ===")
    model = create_model(
        model_type='gnn',
        input_dim=4,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout_rate=args.dropout,
        gnn_type=args.gnn_type,
        pooling=args.pooling
    ).to(device)
    
    model_info = model.get_model_info()
    print(f"GNN type: {model_info['gnn_type']}")
    print(f"Hidden dim: {model_info['hidden_dim']}")
    print(f"Num layers: {model_info['num_layers']}")
    print(f"Pooling: {model_info['pooling']}")
    print(f"Dropout: {model_info['dropout_rate']}")
    print(f"Total parameters: {model_info['total_params']:,}")
    
    # Loss and optimizer
    criterion = nn.BCELoss(reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    
    # Class weights
    class_weight_tensor = None
    if args.use_class_weights:
        class_weights = compute_class_weights(labels[train_idx])
        class_weight_tensor = class_weights.to(device)
        print(f"\nUsing class weights: {class_weights.numpy()}")
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_auc': []
    }
    
    # Early stopping
    best_val_loss = float('inf')
    best_val_auc = 0.0
    patience_counter = 0
    best_model_state = None
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Training loop
    print(f"\n=== STARTING TRAINING ===")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Early stopping patience: {args.patience}")
    print()
    
    start_time = time.time()
    print("Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val AUC | LR      | Time")
    print("-" * 85)
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, class_weight_tensor
        )
        
        # Validate
        val_loss, val_acc, val_auc = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_auc = val_auc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        # Print progress
        epoch_time = time.time() - epoch_start
        print(f"{epoch+1:5d} | {train_loss:10.4f} | {train_acc:9.3f} | {val_loss:8.4f} | "
              f"{val_acc:7.3f} | {val_auc:7.4f} | {current_lr:.0e} | {epoch_time:4.1f}s")
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"\nLoaded best model with val_loss={best_val_loss:.4f}, val_auc={best_val_auc:.4f}")
    
    # Final evaluation on test set
    print("\n=== FINAL TEST SET EVALUATION ===")
    test_loss, test_acc, test_auc = validate_epoch(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f} ({100*test_acc:.2f}%)")
    print(f"Test ROC-AUC: {test_auc:.4f}")
    
    # Save model
    model_path = os.path.join(args.output_dir, 'best_gnn.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_info': model_info,
        'history': history,
        'test_metrics': {
            'loss': test_loss,
            'accuracy': test_acc,
            'roc_auc': test_auc
        },
        'args': vars(args)
    }, model_path)
    
    print(f"\nModel saved to {model_path}")
    
    # Save history
    history_path = os.path.join(args.output_dir, 'training_history.pt')
    torch.save(history, history_path)
    
    total_time = time.time() - start_time
    print(f"\n=== TRAINING COMPLETED ===")
    print(f"Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
    print(f"Best validation AUC: {best_val_auc:.4f}")
    print(f"Final test AUC: {test_auc:.4f}")


if __name__ == '__main__':
    main()
