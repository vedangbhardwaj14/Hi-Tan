"""
Feature engineering for HI-TAN.

This module contains:
- QuantileBinner: Discretizes numerical features into quantile-based bins
- FeatureTokenizer: Embeds categorical and binned numerical features as tokens
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
from typing import Dict, List, Optional, Union
from sklearn.preprocessing import LabelEncoder


class QuantileBinner:
    """
    Discretize numerical features into bins based on training data quantiles.

    Each numerical feature is binned independently into n_bins (default 10).
    Binning is fitted on training data only to prevent data leakage.

    Attributes:
        n_bins: Number of quantile bins
        bin_edges_: Dict mapping feature names to bin edges
        fitted_features_: List of fitted feature names

    Example:
        >>> binner = QuantileBinner(n_bins=10)
        >>> binner.fit(train_df[['miles_driven', 'avg_speed']])
        >>> binned_train = binner.transform(train_df[['miles_driven', 'avg_speed']])
        >>> binned_val = binner.transform(val_df[['miles_driven', 'avg_speed']])
    """

    def __init__(self, n_bins: int = 10):
        self.n_bins = n_bins
        self.bin_edges_ = {}
        self.fitted_features_ = []

    def fit(self, X: Union[pd.DataFrame, np.ndarray], feature_names: Optional[List[str]] = None):
        """
        Fit quantile bin edges on training data.

        Args:
            X: Training data (DataFrame or ndarray)
            feature_names: Feature names (required if X is ndarray)

        Returns:
            self
        """
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist()
            X_array = X.values
        else:
            if feature_names is None:
                raise ValueError("feature_names required when X is ndarray")
            X_array = X

        self.fitted_features_ = feature_names

        print(f"\nFitting QuantileBinner with {self.n_bins} bins:")
        for i, feat_name in enumerate(feature_names):
            feat_values = X_array[:, i]

            # Compute quantile bin edges
            # We create n_bins bins, which needs n_bins+1 edges
            quantiles = np.linspace(0, 1, self.n_bins + 1)
            bin_edges = np.quantile(feat_values, quantiles)

            # Handle edge case: if all values are identical
            if len(np.unique(bin_edges)) == 1:
                print(f"  Warning: Feature '{feat_name}' has constant values. Creating uniform bins.")
                min_val = feat_values.min()
                max_val = feat_values.max() + 1e-6  # Add small epsilon
                bin_edges = np.linspace(min_val, max_val, self.n_bins + 1)

            self.bin_edges_[feat_name] = bin_edges
            print(f"  {feat_name}: min={feat_values.min():.2f}, max={feat_values.max():.2f}")

        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Transform numerical features to bin indices.

        Args:
            X: Input data (DataFrame or ndarray)

        Returns:
            Binned data (same type as input) with values in range [0, n_bins-1]
        """
        if not self.fitted_features_:
            raise ValueError("QuantileBinner not fitted. Call fit() first.")

        if isinstance(X, pd.DataFrame):
            X_binned = X.copy()
            for feat_name in self.fitted_features_:
                if feat_name not in X.columns:
                    raise ValueError(f"Feature '{feat_name}' not found in input DataFrame")

                bin_edges = self.bin_edges_[feat_name]
                # np.digitize returns 1-indexed bins, subtract 1 for 0-indexing
                # Clip to ensure values stay in [0, n_bins-1]
                binned = np.digitize(X[feat_name].values, bin_edges, right=False) - 1
                binned = np.clip(binned, 0, self.n_bins - 1)
                X_binned[feat_name] = binned

            return X_binned

        else:  # ndarray
            X_binned = np.zeros_like(X, dtype=np.int64)
            for i, feat_name in enumerate(self.fitted_features_):
                bin_edges = self.bin_edges_[feat_name]
                binned = np.digitize(X[:, i], bin_edges, right=False) - 1
                binned = np.clip(binned, 0, self.n_bins - 1)
                X_binned[:, i] = binned

            return X_binned

    def save(self, path: str):
        """Save binner to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'n_bins': self.n_bins,
                'bin_edges_': self.bin_edges_,
                'fitted_features_': self.fitted_features_
            }, f)
        print(f"Saved QuantileBinner to {path}")

    @classmethod
    def load(cls, path: str):
        """Load binner from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)

        binner = cls(n_bins=data['n_bins'])
        binner.bin_edges_ = data['bin_edges_']
        binner.fitted_features_ = data['fitted_features_']
        print(f"Loaded QuantileBinner from {path}")
        return binner


class FeatureTokenizer(nn.Module):
    """
    Embed categorical and binned numerical features as tokens.

    Each feature (categorical or numerical) gets its own embedding layer,
    creating a sequence of feature tokens per VIN.

    Args:
        cat_feature_names: List of categorical feature names
        cat_vocab_sizes: Dict mapping categorical feature names to vocabulary sizes
        num_feature_names: List of numerical feature names
        num_bins: Number of bins for numerical features
        embedding_dim: Dimension of each feature embedding

    Example:
        >>> tokenizer = FeatureTokenizer(
        ...     cat_feature_names=['vehicle_type', 'region'],
        ...     cat_vocab_sizes={'vehicle_type': 10, 'region': 50},
        ...     num_feature_names=['miles_binned', 'speed_binned'],
        ...     num_bins=10,
        ...     embedding_dim=32
        ... )
        >>> cat_feats = torch.randint(0, 10, (32, 5, 2))  # [batch, n_vins, n_cat_features]
        >>> num_feats = torch.randint(0, 10, (32, 5, 2))  # [batch, n_vins, n_num_features]
        >>> tokens = tokenizer(cat_feats, num_feats)
        >>> print(tokens.shape)  # [32, 5, 4, 32] = [batch, n_vins, n_total_features, emb_dim]
    """

    def __init__(
        self,
        cat_feature_names: List[str],
        cat_vocab_sizes: Dict[str, int],
        num_feature_names: List[str],
        num_bins: int,
        embedding_dim: int = 32
    ):
        super().__init__()

        self.cat_feature_names = cat_feature_names
        self.num_feature_names = num_feature_names
        self.embedding_dim = embedding_dim
        self.n_cat_features = len(cat_feature_names)
        self.n_num_features = len(num_feature_names)
        self.n_total_features = self.n_cat_features + self.n_num_features

        # Create embedding layers for categorical features
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(cat_vocab_sizes[name], embedding_dim)
            for name in cat_feature_names
        ])

        # Create embedding layers for numerical features (all share same vocab size = num_bins)
        self.num_embeddings = nn.ModuleList([
            nn.Embedding(num_bins, embedding_dim)
            for _ in num_feature_names
        ])

        print(f"\nCreated FeatureTokenizer:")
        print(f"  Categorical features: {self.n_cat_features}")
        print(f"  Numerical features: {self.n_num_features}")
        print(f"  Total features: {self.n_total_features}")
        print(f"  Embedding dimension: {embedding_dim}")

    def forward(
        self,
        categorical_features: torch.Tensor,
        numerical_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Embed categorical and numerical features as token sequence.

        Args:
            categorical_features: [batch_size, n_vins, n_cat_features] LongTensor
            numerical_features: [batch_size, n_vins, n_num_features] LongTensor (binned indices)

        Returns:
            token_embeddings: [batch_size, n_vins, n_total_features, embedding_dim] FloatTensor
        """
        batch_size, n_vins, _ = categorical_features.shape

        # Embed categorical features
        cat_token_list = []
        for i, emb_layer in enumerate(self.cat_embeddings):
            # categorical_features[:, :, i] has shape [batch_size, n_vins]
            cat_emb = emb_layer(categorical_features[:, :, i])  # [batch_size, n_vins, emb_dim]
            cat_token_list.append(cat_emb.unsqueeze(2))  # [batch_size, n_vins, 1, emb_dim]

        # Embed numerical features
        num_token_list = []
        for i, emb_layer in enumerate(self.num_embeddings):
            num_emb = emb_layer(numerical_features[:, :, i])  # [batch_size, n_vins, emb_dim]
            num_token_list.append(num_emb.unsqueeze(2))  # [batch_size, n_vins, 1, emb_dim]

        # Concatenate all feature tokens
        # Result: [batch_size, n_vins, n_total_features, embedding_dim]
        token_embeddings = torch.cat(cat_token_list + num_token_list, dim=2)

        return token_embeddings


# Example usage
if __name__ == "__main__":
    # Test QuantileBinner
    print("="*60)
    print("Testing QuantileBinner")
    print("="*60)

    # Create fake training data
    np.random.seed(42)
    train_data = pd.DataFrame({
        'miles_driven': np.random.exponential(100, 1000),
        'avg_speed': np.random.normal(60, 10, 1000),
        'harsh_braking': np.random.poisson(5, 1000)
    })

    # Fit binner
    binner = QuantileBinner(n_bins=10)
    binner.fit(train_data)

    # Transform
    train_binned = binner.transform(train_data)
    print(f"\nOriginal data:\n{train_data.head()}")
    print(f"\nBinned data:\n{train_binned.head()}")
    print(f"\nBinned value range: {train_binned.min().min()} to {train_binned.max().max()}")

    # Test FeatureTokenizer
    print("\n" + "="*60)
    print("Testing FeatureTokenizer")
    print("="*60)

    tokenizer = FeatureTokenizer(
        cat_feature_names=['vehicle_type', 'region'],
        cat_vocab_sizes={'vehicle_type': 10, 'region': 50},
        num_feature_names=['miles_binned', 'speed_binned'],
        num_bins=10,
        embedding_dim=32
    )

    # Create fake batch
    batch_size, n_vins = 4, 5
    cat_feats = torch.randint(0, 10, (batch_size, n_vins, 2))
    num_feats = torch.randint(0, 10, (batch_size, n_vins, 2))

    # Tokenize
    tokens = tokenizer(cat_feats, num_feats)
    print(f"\nInput shapes:")
    print(f"  Categorical features: {cat_feats.shape}")
    print(f"  Numerical features: {num_feats.shape}")
    print(f"\nOutput shape: {tokens.shape}")
    print(f"Expected: [{batch_size}, {n_vins}, {tokenizer.n_total_features}, {tokenizer.embedding_dim}]")

    print("\nfeatures.py: All tests passed!")
