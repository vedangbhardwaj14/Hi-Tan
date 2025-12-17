"""
Training utilities, metrics, and visualization for HI-TAN.

This module contains:
- Training and validation functions
- Evaluation metrics for count data
- Visualization functions for training curves and attention weights
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from typing import Dict, Tuple, Optional
import os


# ==============================================================================
# Training Functions
# ==============================================================================

def train_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: str = 'cuda',
    grad_clip_norm: float = 1.0
) -> float:
    """
    Train model for one epoch.

    Args:
        model: HI-TAN model
        loader: Training data loader
        optimizer: Optimizer (e.g., AdamW)
        criterion: Loss function (e.g., NegativeBinomialLoss)
        device: Device to train on ('cuda' or 'cpu')
        grad_clip_norm: Gradient clipping max norm

    Returns:
        Average training loss for epoch
    """
    model.train()
    epoch_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc='Training', leave=False):
        # Move batch to device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        # Forward pass
        optimizer.zero_grad()
        predictions, _ = model(batch)
        loss = criterion(predictions, batch['target'])

        # Backward pass
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

        # Optimizer step
        optimizer.step()

        # Accumulate loss
        epoch_loss += loss.item()
        n_batches += 1

    avg_loss = epoch_loss / n_batches
    return avg_loss


def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: str = 'cuda'
) -> Tuple[float, Dict[str, float]]:
    """
    Validate model on validation set.

    Args:
        model: HI-TAN model
        loader: Validation data loader
        criterion: Loss function
        device: Device to validate on

    Returns:
        Tuple of (average validation loss, metrics dict)
    """
    model.eval()
    val_loss = 0.0
    n_batches = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc='Validating', leave=False):
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            # Forward pass
            predictions, _ = model(batch)
            loss = criterion(predictions, batch['target'])

            # Accumulate loss and predictions
            val_loss += loss.item()
            n_batches += 1

            # Convert predictions to positive values for metrics
            predictions_pos = torch.nn.functional.softplus(predictions)
            all_preds.extend(predictions_pos.cpu().numpy())
            all_targets.extend(batch['target'].cpu().numpy())

    avg_loss = val_loss / n_batches

    # Compute metrics
    metrics = compute_metrics(
        np.array(all_preds),
        np.array(all_targets)
    )

    return avg_loss, metrics


# ==============================================================================
# Evaluation Metrics
# ==============================================================================

def compute_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    eps: float = 1e-8
) -> Dict[str, float]:
    """
    Compute evaluation metrics for count data.

    Args:
        predictions: Predicted counts (positive floats)
        targets: Actual counts (non-negative integers)
        eps: Small constant for numerical stability

    Returns:
        Dictionary with metrics:
            - mae: Mean Absolute Error
            - rmse: Root Mean Squared Error
            - poisson_deviance: Poisson deviance
            - mean_pred: Mean of predictions
            - mean_target: Mean of targets
    """
    # Mean Absolute Error
    mae = np.mean(np.abs(predictions - targets))

    # Root Mean Squared Error
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))

    # Poisson deviance
    # D = 2 * sum(y * log(y/μ) - (y - μ))
    # Handle y=0 case: 0*log(0/μ) = 0
    poisson_dev = 2 * np.sum(
        np.where(
            targets > 0,
            targets * np.log((targets + eps) / (predictions + eps)) - (targets - predictions),
            predictions  # When y=0, just use μ
        )
    )

    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'poisson_deviance': float(poisson_dev),
        'mean_pred': float(predictions.mean()),
        'mean_target': float(targets.mean())
    }


# ==============================================================================
# Visualization Functions
# ==============================================================================

def plot_training_history(
    history: Dict[str, list],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5)
):
    """
    Plot training and validation loss curves.

    Args:
        history: Dict with keys 'train_loss' and 'val_loss' (lists)
        save_path: Optional path to save figure
        figsize: Figure size (width, height)
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Plot loss curves
    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training History', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Plot metrics if available
    if 'metrics' in history and history['metrics']:
        mae_values = [m.get('mae', 0) for m in history['metrics']]
        rmse_values = [m.get('rmse', 0) for m in history['metrics']]

        ax2 = axes[1]
        ax2.plot(epochs, mae_values, 'g-', label='MAE', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('MAE', fontsize=12, color='g')
        ax2.tick_params(axis='y', labelcolor='g')
        ax2.grid(True, alpha=0.3)

        ax2_twin = ax2.twinx()
        ax2_twin.plot(epochs, rmse_values, 'orange', label='RMSE', linewidth=2)
        ax2_twin.set_ylabel('RMSE', fontsize=12, color='orange')
        ax2_twin.tick_params(axis='y', labelcolor='orange')

        axes[1].set_title('Validation Metrics', fontsize=14, fontweight='bold')
    else:
        axes[1].axis('off')
        axes[1].text(0.5, 0.5, 'No metrics available',
                    ha='center', va='center', fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training history plot to {save_path}")

    plt.show()


def visualize_fleet_attention(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    n_fleets: int = 5,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10)
):
    """
    Visualize attention weights for sample fleets.

    Shows which VINs in each fleet get highest attention (risky drivers).

    Args:
        model: Trained HI-TAN model
        batch: Batch of fleet data
        n_fleets: Number of fleets to visualize
        save_path: Optional path to save figure
        figsize: Figure size (width, height)
    """
    model.eval()

    with torch.no_grad():
        predictions, attention_weights = model(batch)

    # Move to CPU for plotting
    predictions = predictions.cpu().numpy()
    attention_weights = attention_weights.cpu().numpy()
    vin_mask = batch['vin_mask'].cpu().numpy()

    # Limit to n_fleets
    n_fleets = min(n_fleets, len(predictions))

    fig, axes = plt.subplots(n_fleets, 1, figsize=figsize)
    if n_fleets == 1:
        axes = [axes]

    for i in range(n_fleets):
        # Get data for this fleet
        mask = vin_mask[i]
        attn = attention_weights[i]
        pred = predictions[i]

        # Only plot real VINs (not padding)
        n_real_vins = mask.sum()
        attn_real = attn[:n_real_vins]
        vin_indices = np.arange(1, n_real_vins + 1)

        # Create bar plot
        bars = axes[i].bar(vin_indices, attn_real, color='steelblue', alpha=0.7, edgecolor='black')

        # Highlight top 3 risky VINs
        top_3_indices = np.argsort(attn_real)[-3:]
        for idx in top_3_indices:
            bars[idx].set_color('darkred')
            bars[idx].set_alpha(0.9)

        # Formatting
        axes[i].set_xlabel('VIN Index', fontsize=11)
        axes[i].set_ylabel('Attention Weight', fontsize=11)
        fleet_id = batch['fleet_ids'][i] if 'fleet_ids' in batch else f"Fleet {i+1}"
        axes[i].set_title(
            f"{fleet_id} | Predicted Count: {pred:.2f} | {n_real_vins} VINs",
            fontsize=12,
            fontweight='bold'
        )
        axes[i].grid(axis='y', alpha=0.3)
        axes[i].set_xlim(0.5, n_real_vins + 0.5)
        axes[i].set_ylim(0, max(attn_real) * 1.1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved attention visualization to {save_path}")

    plt.show()


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    metrics: Dict[str, float],
    path: str
):
    """
    Save model checkpoint.

    Args:
        model: HI-TAN model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        metrics: Current metrics dict
        path: Path to save checkpoint
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metrics': metrics
    }

    torch.save(checkpoint, path)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: str,
    device: str = 'cuda'
) -> Tuple[int, float]:
    """
    Load model checkpoint.

    Args:
        model: HI-TAN model (will be modified in-place)
        optimizer: Optimizer (will be modified in-place, optional)
        path: Path to checkpoint
        device: Device to load model to

    Returns:
        Tuple of (epoch, loss) from checkpoint
    """
    checkpoint = torch.load(path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint['epoch']
    loss = checkpoint['loss']

    print(f"Loaded checkpoint from {path} (epoch {epoch}, loss {loss:.4f})")

    return epoch, loss


# Example usage
if __name__ == "__main__":
    print("Testing utils.py functions")

    # Test compute_metrics
    print("\n1. Testing compute_metrics...")
    predictions = np.array([0.5, 1.2, 0.1, 2.5, 1.8])
    targets = np.array([0, 1, 0, 3, 2])
    metrics = compute_metrics(predictions, targets)
    print(f"   Metrics: {metrics}")
    print("   ✓ compute_metrics working")

    # Test plot_training_history
    print("\n2. Testing plot_training_history...")
    history = {
        'train_loss': [2.5, 2.2, 2.0, 1.8, 1.7],
        'val_loss': [2.6, 2.3, 2.1, 1.9, 1.8],
        'metrics': [
            {'mae': 1.5, 'rmse': 2.0},
            {'mae': 1.3, 'rmse': 1.8},
            {'mae': 1.2, 'rmse': 1.7},
            {'mae': 1.1, 'rmse': 1.6},
            {'mae': 1.0, 'rmse': 1.5}
        ]
    }
    # plot_training_history(history)  # Uncomment to test plotting
    print("   ✓ plot_training_history defined")

    print("\nutils.py: All functions defined successfully!")
