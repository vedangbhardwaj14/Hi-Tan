"""
HI-TAN (Hierarchical Telematics Attention Network) model architecture.

This module contains all 4 model components:
1. VINTransformerEncoder: Intra-VIN feature interactions
2. FleetAttentionPooling: Hierarchical attention over VINs
3. NegativeBinomialLoss: Loss function for zero-inflated count data
4. HITAN: Complete end-to-end model

Architecture:
    VIN Features → FeatureTokenizer → VIN Transformer → Fleet Attention → Predictor
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict
from .features import FeatureTokenizer


# ==============================================================================
# Component 1: VIN-Level Transformer Encoder
# ==============================================================================

class VINTransformerEncoder(nn.Module):
    """
    Transformer encoder for intra-VIN feature interactions.

    Processes a sequence of feature tokens for each VIN to learn
    complex feature interactions. Uses PyTorch's built-in TransformerEncoder
    for efficiency.

    Args:
        d_model: Transformer model dimension
        n_heads: Number of attention heads (must divide d_model evenly)
        n_layers: Number of transformer layers (2 recommended for hackathon speed)
        d_ff: Feed-forward network dimension
        dropout: Dropout probability

    Example:
        >>> encoder = VINTransformerEncoder(d_model=128, n_heads=8, n_layers=2)
        >>> features = torch.randn(160, 10, 128)  # [batch*n_vins, n_features, d_model]
        >>> output = encoder(features)
        >>> print(output.shape)  # [160, 128] via mean pooling
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 2,
        d_ff: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()

        self.d_model = d_model

        # Create transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,  # Use (batch, seq, feature) format
            norm_first=True    # Pre-norm architecture for better stability
        )

        # Stack multiple layers
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers
        )

    def forward(self, feature_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Process feature tokens through transformer and pool to VIN representation.

        Args:
            feature_embeddings: [batch*n_vins, n_features, d_model]

        Returns:
            vin_representations: [batch*n_vins, d_model]
        """
        # Apply transformer encoder
        # Output: [batch*n_vins, n_features, d_model]
        transformer_out = self.transformer(feature_embeddings)

        # Pool across feature dimension via mean pooling
        # Output: [batch*n_vins, d_model]
        vin_representations = transformer_out.mean(dim=1)

        return vin_representations


# ==============================================================================
# Component 2: Fleet Attention Pooling
# ==============================================================================

class FleetAttentionPooling(nn.Module):
    """
    Hierarchical attention mechanism to aggregate VIN representations to fleet level.

    Learns to weight risky VINs higher than safe VINs using an attention mechanism.
    The attention weights provide interpretability - we can visualize which VINs
    contribute most to the fleet's risk score.

    Args:
        d_model: VIN representation dimension
        attention_dim: Hidden dimension of attention network

    Example:
        >>> attention = FleetAttentionPooling(d_model=128, attention_dim=64)
        >>> vin_repr = torch.randn(32, 10, 128)  # [batch, n_vins, d_model]
        >>> vin_mask = torch.ones(32, 10, dtype=torch.bool)  # All VINs are real
        >>> fleet_repr, attn_weights = attention(vin_repr, vin_mask)
        >>> print(fleet_repr.shape)  # [32, 128]
        >>> print(attn_weights.shape)  # [32, 10]
    """

    def __init__(self, d_model: int = 128, attention_dim: int = 64):
        super().__init__()

        # Attention scoring network
        self.attention_net = nn.Sequential(
            nn.Linear(d_model, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )

    def forward(
        self,
        vin_representations: torch.Tensor,
        vin_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute attention-weighted fleet representation.

        Args:
            vin_representations: [batch_size, n_vins, d_model]
            vin_mask: [batch_size, n_vins] BoolTensor (True=real VIN, False=padding)

        Returns:
            fleet_representation: [batch_size, d_model]
            attention_weights: [batch_size, n_vins] (sums to 1, interpretable)
        """
        # Compute attention scores for each VIN
        # Shape: [batch_size, n_vins, 1]
        scores = self.attention_net(vin_representations)
        scores = scores.squeeze(-1)  # [batch_size, n_vins]

        # Mask padding VINs by setting their scores to -inf (becomes 0 after softmax)
        scores = scores.masked_fill(~vin_mask, float('-inf'))

        # Softmax to get attention weights that sum to 1
        attention_weights = F.softmax(scores, dim=1)  # [batch_size, n_vins]

        # Compute weighted sum of VIN representations
        # Expand attention_weights to [batch_size, 1, n_vins] for batch matrix multiply
        fleet_representation = torch.bmm(
            attention_weights.unsqueeze(1),  # [batch_size, 1, n_vins]
            vin_representations              # [batch_size, n_vins, d_model]
        ).squeeze(1)  # [batch_size, d_model]

        return fleet_representation, attention_weights


# ==============================================================================
# Component 3: Negative Binomial Loss
# ==============================================================================

class NegativeBinomialLoss(nn.Module):
    """
    Negative Binomial loss for zero-inflated count data.

    The Negative Binomial distribution is appropriate for count data with
    overdispersion (variance > mean), which is common in accident frequency data.

    Loss: -log P(y | μ, r) where:
        - y: observed count
        - μ: predicted mean (model output)
        - r: dispersion parameter (learnable)

    Args:
        eps: Small constant for numerical stability

    Example:
        >>> criterion = NegativeBinomialLoss()
        >>> predictions = torch.randn(32)  # Raw predictions (will be softplus'd)
        >>> targets = torch.tensor([0, 1, 0, 2, ...])  # Actual counts
        >>> loss = criterion(predictions, targets)
        >>> print(f"Loss: {loss.item():.4f}")
    """

    def __init__(self, eps: float = 1e-8):
        super().__init__()

        # Learnable dispersion parameter (in log space for positivity)
        # Initialize to log(1) = 0 (dispersion r = 1)
        self.log_r = nn.Parameter(torch.zeros(1))
        self.eps = eps

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute negative binomial negative log-likelihood.

        Args:
            predictions: [batch_size] Raw predictions (will be transformed to positive)
            targets: [batch_size] Actual counts (non-negative integers)

        Returns:
            loss: Scalar negative log-likelihood
        """
        # Ensure predictions are positive using softplus
        mu = F.softplus(predictions) + self.eps

        # Get dispersion parameter (positive via exp)
        r = torch.exp(self.log_r) + self.eps

        # Negative Binomial log-likelihood
        # log P(y|μ,r) = log Γ(y+r) - log Γ(r) - log Γ(y+1)
        #                 + r*log(r/(μ+r)) + y*log(μ/(μ+r))
        #
        # We compute the negative log-likelihood (NLL) to minimize

        log_likelihood = (
            torch.lgamma(targets + r)           # log Γ(y+r)
            - torch.lgamma(r)                   # - log Γ(r)
            - torch.lgamma(targets + 1)         # - log Γ(y+1)
            + r * torch.log(r / (mu + r))       # + r*log(r/(μ+r))
            + targets * torch.log(mu / (mu + r))  # + y*log(μ/(μ+r))
        )

        # Return negative log-likelihood (we want to minimize NLL)
        nll = -log_likelihood.mean()

        return nll


# ==============================================================================
# Component 4: Complete HI-TAN Model
# ==============================================================================

class HITAN(nn.Module):
    """
    Complete HI-TAN model: Hierarchical attention-based risk scoring.

    Architecture pipeline:
        1. FeatureTokenizer: Embed features as tokens
        2. Linear projection: Project to d_model dimension
        3. VINTransformerEncoder: Intra-VIN feature interactions
        4. FleetAttentionPooling: Inter-VIN hierarchical aggregation
        5. Prediction head: MLP to predict accident count

    Args:
        cat_feature_names: List of categorical feature names
        cat_vocab_sizes: Dict mapping categorical features to vocab sizes
        num_feature_names: List of numerical feature names
        num_bins: Number of bins for numerical features
        embedding_dim: Feature embedding dimension
        d_model: Transformer model dimension
        n_heads: Number of attention heads
        n_layers: Number of transformer layers
        d_ff: Feed-forward dimension
        dropout: Dropout probability
        attention_dim: Fleet attention hidden dimension

    Returns:
        predictions: [batch_size] Predicted accident counts
        attention_weights: [batch_size, n_vins] VIN-level attention weights (interpretability)

    Example:
        >>> model = HITAN(
        ...     cat_feature_names=['vehicle_type', 'region'],
        ...     cat_vocab_sizes={'vehicle_type': 10, 'region': 50},
        ...     num_feature_names=['miles_binned', 'speed_binned'],
        ...     num_bins=10,
        ...     d_model=128,
        ...     n_layers=2
        ... )
        >>> # Create fake batch
        >>> batch = {
        ...     'categorical_features': torch.randint(0, 10, (32, 10, 2)),
        ...     'numerical_features': torch.randint(0, 10, (32, 10, 2)),
        ...     'vin_mask': torch.ones(32, 10, dtype=torch.bool)
        ... }
        >>> predictions, attention_weights = model(batch)
        >>> print(predictions.shape)  # [32]
        >>> print(attention_weights.shape)  # [32, 10]
    """

    def __init__(
        self,
        cat_feature_names,
        cat_vocab_sizes,
        num_feature_names,
        num_bins,
        embedding_dim=32,
        d_model=128,
        n_heads=8,
        n_layers=2,
        d_ff=512,
        dropout=0.1,
        attention_dim=64
    ):
        super().__init__()

        # 1. Feature tokenizer
        self.tokenizer = FeatureTokenizer(
            cat_feature_names=cat_feature_names,
            cat_vocab_sizes=cat_vocab_sizes,
            num_feature_names=num_feature_names,
            num_bins=num_bins,
            embedding_dim=embedding_dim
        )

        # 2. Projection from embedding_dim to d_model
        self.projection = nn.Linear(embedding_dim, d_model)

        # 3. VIN-level transformer
        self.vin_transformer = VINTransformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout
        )

        # 4. Fleet attention pooling
        self.fleet_attention = FleetAttentionPooling(
            d_model=d_model,
            attention_dim=attention_dim
        )

        # 5. Prediction head (MLP)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

        print(f"\nCreated HI-TAN model:")
        print(f"  Feature embedding dim: {embedding_dim}")
        print(f"  Transformer d_model: {d_model}")
        print(f"  Transformer layers: {n_layers}")
        print(f"  Attention heads: {n_heads}")

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through HI-TAN.

        Args:
            batch: Dict with keys:
                - categorical_features: [batch_size, n_vins, n_cat_features]
                - numerical_features: [batch_size, n_vins, n_num_features]
                - vin_mask: [batch_size, n_vins]

        Returns:
            predictions: [batch_size] Predicted accident counts
            attention_weights: [batch_size, n_vins] Interpretable VIN weights
        """
        # 1. Tokenize features
        # Output: [batch_size, n_vins, n_features, embedding_dim]
        feature_tokens = self.tokenizer(
            batch['categorical_features'],
            batch['numerical_features']
        )

        # 2. Project to d_model
        # Output: [batch_size, n_vins, n_features, d_model]
        feature_tokens = self.projection(feature_tokens)

        # 3. Reshape and apply VIN-level transformer
        # Process each VIN independently
        batch_size, n_vins, n_features, d_model = feature_tokens.shape
        feature_tokens = feature_tokens.view(batch_size * n_vins, n_features, d_model)

        # Apply transformer
        # Output: [batch_size * n_vins, d_model]
        vin_representations = self.vin_transformer(feature_tokens)

        # Reshape back
        # Output: [batch_size, n_vins, d_model]
        vin_representations = vin_representations.view(batch_size, n_vins, d_model)

        # 4. Fleet attention pooling
        # Output: fleet_repr [batch_size, d_model], attention_weights [batch_size, n_vins]
        fleet_representation, attention_weights = self.fleet_attention(
            vin_representations,
            batch['vin_mask']
        )

        # 5. Predict risk score
        # Output: [batch_size, 1] -> [batch_size]
        predictions = self.predictor(fleet_representation).squeeze(-1)

        return predictions, attention_weights


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("Testing HI-TAN Model Components")
    print("="*70)

    # Test VINTransformerEncoder
    print("\n1. Testing VINTransformerEncoder...")
    encoder = VINTransformerEncoder(d_model=128, n_heads=8, n_layers=2)
    features = torch.randn(160, 10, 128)  # [batch*n_vins, n_features, d_model]
    vin_repr = encoder(features)
    print(f"   Input shape: {features.shape}")
    print(f"   Output shape: {vin_repr.shape}")
    assert vin_repr.shape == (160, 128), "VINTransformerEncoder output shape mismatch"
    print("   ✓ VINTransformerEncoder working correctly")

    # Test FleetAttentionPooling
    print("\n2. Testing FleetAttentionPooling...")
    attention = FleetAttentionPooling(d_model=128, attention_dim=64)
    vin_repr = torch.randn(32, 10, 128)
    vin_mask = torch.ones(32, 10, dtype=torch.bool)
    fleet_repr, attn_weights = attention(vin_repr, vin_mask)
    print(f"   Input shape: {vin_repr.shape}")
    print(f"   Fleet repr shape: {fleet_repr.shape}")
    print(f"   Attention weights shape: {attn_weights.shape}")
    print(f"   Attention weights sum: {attn_weights.sum(dim=1).mean():.4f} (should be ~1.0)")
    assert fleet_repr.shape == (32, 128), "Fleet representation shape mismatch"
    assert attn_weights.shape == (32, 10), "Attention weights shape mismatch"
    print("   ✓ FleetAttentionPooling working correctly")

    # Test NegativeBinomialLoss
    print("\n3. Testing NegativeBinomialLoss...")
    criterion = NegativeBinomialLoss()
    predictions = torch.randn(32)
    targets = torch.tensor([0, 1, 0, 2, 1, 0, 3, 0] * 4, dtype=torch.float)
    loss = criterion(predictions, targets)
    print(f"   Loss: {loss.item():.4f}")
    print(f"   Dispersion parameter (r): {torch.exp(criterion.log_r).item():.4f}")
    assert loss.item() > 0, "Loss should be positive"
    print("   ✓ NegativeBinomialLoss working correctly")

    # Test complete HI-TAN model
    print("\n4. Testing complete HI-TAN model...")
    model = HITAN(
        cat_feature_names=['vehicle_type', 'region'],
        cat_vocab_sizes={'vehicle_type': 10, 'region': 50},
        num_feature_names=['miles_binned', 'speed_binned'],
        num_bins=10,
        embedding_dim=32,
        d_model=128,
        n_heads=8,
        n_layers=2
    )

    # Create fake batch
    batch = {
        'categorical_features': torch.randint(0, 10, (8, 5, 2)),
        'numerical_features': torch.randint(0, 10, (8, 5, 2)),
        'vin_mask': torch.ones(8, 5, dtype=torch.bool)
    }

    predictions, attention_weights = model(batch)
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Attention weights shape: {attention_weights.shape}")
    print(f"   Sample predictions: {predictions[:3]}")
    print(f"   Sample attention weights sum: {attention_weights[:3].sum(dim=1)}")
    assert predictions.shape == (8,), "Predictions shape mismatch"
    assert attention_weights.shape == (8, 5), "Attention weights shape mismatch"
    print("   ✓ Complete HI-TAN model working correctly")

    print("\n" + "="*70)
    print("All model components tested successfully!")
    print("="*70)
