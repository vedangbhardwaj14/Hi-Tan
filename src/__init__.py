"""
HI-TAN: Hierarchical Telematics Attention Network
==================================================

A PyTorch-based deep learning model for predicting fleet accident frequency
from VIN-level quarterly telematics data using hierarchical attention mechanisms.

Modules:
    data_loader: Snowflake data loading and preprocessing
    dataset: PyTorch Dataset and collate function
    features: QuantileBinner and FeatureTokenizer
    model: HITAN model (VIN Transformer + Fleet Attention + NB Loss)
    utils: Training, metrics, and visualization utilities

Quick Start:
    >>> from src.data_loader import load_data_from_snowflake
    >>> from src.model import HITAN, NegativeBinomialLoss
    >>> # See train_hitan.ipynb for complete example
"""

__version__ = "0.1.0"
__author__ = "Your Name"

# Import main classes for convenience
from .model import HITAN, NegativeBinomialLoss
from .features import QuantileBinner, FeatureTokenizer
from .dataset import FleetDataset, fleet_collate_fn

__all__ = [
    "HITAN",
    "NegativeBinomialLoss",
    "QuantileBinner",
    "FeatureTokenizer",
    "FleetDataset",
    "fleet_collate_fn",
]
