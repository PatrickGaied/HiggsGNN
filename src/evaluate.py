"""
Evaluation script for Higgs GNN model.

Generates comprehensive metrics and comparison plots:
- ROC curves (GNN vs MLP)
- Confusion matrices
- Training history plots
- Performance comparison table
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, 
    recall_score, f1_score, confusion_matrix, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.gnn_model import create_model


def evaluate_model(model, loader, device):
    """
    Evaluate model on a dataset.
    
    Returns:
        Dictionary of metrics and predictions
    """
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            
            preds = (output > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(batch.y.cpu().numpy())
            all_probs.extend(output.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    roc_auc = roc_auc_score(all_targets, all_probs)
    cm = confusion_matrix(all_targets, all_preds)
    fpr, tpr, thresholds = roc_curve(all_targets, all_probs)
    
    return {
        'predictions': all_preds,
        'targets': all_targets,
        'probabilities': all_probs,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'fpr': fpr,
        'tpr': tpr,
        'thresholds': thresholds
    }


def plot_roc_comparison(gnn_results, mlp_results, output_path):
    """
    Plot ROC curves comparing GNN and MLP.
    """
    plt.figure(figsize=(10, 8))
    
    # GNN curve
    plt.plot(gnn_results['fpr'], gnn_results['tpr'], 
             linewidth=2, label=f"GNN (AUC = {gnn_results['roc_auc']:.4f})", 
             color='blue')
    
    # MLP curve if available
    if mlp_results is not None:
        plt.plot(mlp_results['fpr'], mlp_results['tpr'], 
                 linewidth=2, label=f"MLP (AUC = {mlp_results['roc_auc']:.4f})",
                 color='red', linestyle='--')
    
    # Diagonal
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (QCD misclassified as Higgs)', fontsize=12)
    plt.ylabel('True Positive Rate (Higgs correctly classified)', fontsize=12)
    plt.title('ROC Curve: Higgs Jet Tagging Performance', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved ROC curve to {output_path}")
    plt.close()


def plot_confusion_matrix(cm, output_path, title='Confusion Matrix'):
    """
    Plot confusion matrix.
    """
    plt.figure(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['QCD', 'Higgs'],
                yticklabels=['QCD', 'Higgs'])
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved confusion matrix to {output_path}")
    plt.close()


def plot_training_history(history, output_path):
    """
    Plot training and validation loss/accuracy curves.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)
    
    # Accuracy
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training & Validation Accuracy', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)
    
    # ROC-AUC
    axes[2].plot(epochs, history['val_auc'], 'g-', label='Val ROC-AUC', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('ROC-AUC', fontsize=12)
    axes[2].set_title('Validation ROC-AUC', fontsize=13, fontweight='bold')
    axes[2].legend(fontsize=10)
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved training history to {output_path}")
    plt.close()


def print_metrics_comparison(gnn_results, mlp_results=None):
    """
    Print comparison table of metrics.
    """
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON: GNN vs MLP Baseline")
    print("="*70)
    
    print(f"\n{'Metric':<20} {'GNN':<15} {'MLP Baseline':<15} {'Δ':<10}")
    print("-"*70)
    
    metrics = [
        ('ROC-AUC', 'roc_auc'),
        ('Accuracy', 'accuracy'),
        ('Precision', 'precision'),
        ('Recall', 'recall'),
        ('F1-Score', 'f1')
    ]
    
    for metric_name, metric_key in metrics:
        gnn_val = gnn_results[metric_key]
        gnn_str = f"{gnn_val:.4f} ({100*gnn_val:.2f}%)" if gnn_val <= 1 else f"{gnn_val:.4f}"
        
        if mlp_results is not None and metric_key in mlp_results:
            mlp_val = mlp_results[metric_key]
            mlp_str = f"{mlp_val:.4f} ({100*mlp_val:.2f}%)" if mlp_val <= 1 else f"{mlp_val:.4f}"
            delta = gnn_val - mlp_val
            delta_str = f"{delta:+.4f}" if delta != 0 else "—"
        else:
            mlp_str = "N/A"
            delta_str = "—"
        
        print(f"{metric_name:<20} {gnn_str:<15} {mlp_str:<15} {delta_str:<10}")
    
    print("-"*70)
    
    # Confusion matrices
    print("\nGNN Confusion Matrix:")
    cm_gnn = gnn_results['confusion_matrix']
    print(f"           Predicted")
    print(f"           QCD      Higgs")
    print(f"Actual QCD {cm_gnn[0,0]:6d}   {cm_gnn[0,1]:6d}")
    print(f"     Higgs {cm_gnn[1,0]:6d}   {cm_gnn[1,1]:6d}")
    
    if mlp_results is not None and 'confusion_matrix' in mlp_results:
        cm_mlp = mlp_results['confusion_matrix']
        print("\nMLP Confusion Matrix:")
        print(f"           Predicted")
        print(f"           QCD      Higgs")
        print(f"Actual QCD {cm_mlp[0,0]:6d}   {cm_mlp[0,1]:6d}")
        print(f"     Higgs {cm_mlp[1,0]:6d}   {cm_mlp[1,1]:6d}")
    
    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Higgs GNN')
    parser.add_argument('--model', type=str, default='models/best_gnn.pt',
                        help='Path to trained GNN model')
    parser.add_argument('--data', type=str, default='data/jet_graphs.pt',
                        help='Path to graph dataset')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory for plots')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--mlp-results', type=str, default=None,
                        help='Path to MLP results (optional, for comparison)')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.model}...")
    checkpoint = torch.load(args.model, map_location=device)
    model_info = checkpoint['model_info']
    
    model = create_model(
        model_type='gnn',
        input_dim=model_info['input_dim'],
        hidden_dim=model_info['hidden_dim'],
        num_layers=model_info['num_layers'],
        dropout_rate=model_info['dropout_rate'],
        gnn_type=model_info['gnn_type'],
        pooling=model_info['pooling']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded: {model_info['total_params']:,} parameters")
    
    # Load data
    print(f"\nLoading test data from {args.data}...")
    data_dict = torch.load(args.data)
    graph_list = data_dict['graphs']
    
    # Use last 15% as test set (matching train script)
    test_size = int(0.15 * len(graph_list))
    test_graphs = graph_list[-test_size:]
    
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)
    print(f"Test set: {len(test_graphs):,} graphs")
    
    # Evaluate GNN
    print("\n=== EVALUATING GNN ===")
    gnn_results = evaluate_model(model, test_loader, device)
    
    # Load MLP results if provided
    mlp_results = None
    if args.mlp_results is not None:
        print(f"\nLoading MLP baseline results from {args.mlp_results}...")
        mlp_results = torch.load(args.mlp_results)
    
    # Print comparison
    print_metrics_comparison(gnn_results, mlp_results)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate plots
    print("\n=== GENERATING PLOTS ===")
    
    # ROC curve
    plot_roc_comparison(
        gnn_results, 
        mlp_results,
        os.path.join(args.output_dir, 'roc_comparison.png')
    )
    
    # Confusion matrix
    plot_confusion_matrix(
        gnn_results['confusion_matrix'],
        os.path.join(args.output_dir, 'confusion_matrix_gnn.png'),
        title='GNN Confusion Matrix'
    )
    
    # Training history
    if 'history' in checkpoint:
        plot_training_history(
            checkpoint['history'],
            os.path.join(args.output_dir, 'training_history.png')
        )
    
    print(f"\nEvaluation complete. Results saved to {args.output_dir}/")


if __name__ == '__main__':
    main()
