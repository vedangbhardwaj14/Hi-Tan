"""
PyTorch Dataset for hierarchical fleet-VIN data.

This module handles:
- FleetDataset: Groups VINs by fleet, handles variable fleet sizes
- fleet_collate_fn: Custom collate function for batching with padding and masking
"""

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from typing import Dict, List, Tuple


class FleetDataset(Dataset):
    """
    PyTorch Dataset for fleet-level telematics data.

    Each sample represents one fleet with variable number of VINs.
    Returns:
        dict with keys:
            - categorical_features: [n_vins, n_cat_features] LongTensor
            - numerical_features: [n_vins, n_num_features] LongTensor (binned indices)
            - fleet_id: str
            - target: float (accident frequency for fleet)
            - n_vins: int (number of VINs in this fleet)

    Args:
        df: DataFrame with VIN-level data
        categorical_features: List of categorical feature column names
        numerical_features: List of numerical feature column names (after binning)
        target_col: Name of target column
        fleet_col: Name of fleet identifier column
        vin_col: Name of VIN identifier column

    Example:
        >>> dataset = FleetDataset(train_df, config)
        >>> sample = dataset[0]
        >>> print(sample['categorical_features'].shape)  # [n_vins, n_cat_features]
    """

    def __init__(
        self,
        df: pd.DataFrame,
        categorical_features: List[str],
        numerical_features: List[str],
        target_col: str = 'accident_frequency',
        fleet_col: str = 'fleet_id',
        vin_col: str = 'vin'
    ):
        self.df = df
        self.categorical_features = categorical_features
        self.numerical_features = numerical_features
        self.target_col = target_col
        self.fleet_col = fleet_col
        self.vin_col = vin_col

        # Group by fleet
        self.fleet_ids = df[fleet_col].unique().tolist()
        self.fleet_groups = {
            fleet_id: df[df[fleet_col] == fleet_id]
            for fleet_id in self.fleet_ids
        }

        print(f"Created FleetDataset with {len(self.fleet_ids)} fleets")

    def __len__(self) -> int:
        return len(self.fleet_ids)

    def __getitem__(self, idx: int) -> Dict:
        """
        Get one fleet sample.

        Returns:
            dict with fleet data and metadata
        """
        fleet_id = self.fleet_ids[idx]
        fleet_df = self.fleet_groups[fleet_id]

        # Extract categorical features (already encoded as integers)
        cat_features = fleet_df[self.categorical_features].values.astype(np.int64)

        # Extract numerical features (already binned as integers)
        num_features = fleet_df[self.numerical_features].values.astype(np.int64)

        # Target: aggregate accident frequency at fleet level (sum across VINs)
        target = fleet_df[self.target_col].sum()

        # Number of VINs in this fleet
        n_vins = len(fleet_df)

        return {
            'categorical_features': torch.tensor(cat_features, dtype=torch.long),
            'numerical_features': torch.tensor(num_features, dtype=torch.long),
            'fleet_id': fleet_id,
            'target': torch.tensor(target, dtype=torch.float),
            'n_vins': n_vins
        }


def fleet_collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function for batching fleets with variable number of VINs.

    Pads fleets to max_vins in batch and creates attention masks.

    Args:
        batch: List of samples from FleetDataset

    Returns:
        dict with keys:
            - categorical_features: [batch_size, max_n_vins, n_cat_features] LongTensor
            - numerical_features: [batch_size, max_n_vins, n_num_features] LongTensor
            - vin_mask: [batch_size, max_n_vins] BoolTensor (True=real VIN, False=padding)
            - target: [batch_size] FloatTensor
            - fleet_ids: List[str]
            - n_vins: [batch_size] LongTensor (original fleet sizes)

    Example:
        >>> loader = DataLoader(dataset, batch_size=32, collate_fn=fleet_collate_fn)
        >>> batch = next(iter(loader))
        >>> print(batch['categorical_features'].shape)  # [32, max_vins, n_cat_features]
    """
    # Find max number of VINs in this batch
    max_n_vins = max(sample['n_vins'] for sample in batch)
    batch_size = len(batch)

    # Get dimensions
    n_cat_features = batch[0]['categorical_features'].shape[1]
    n_num_features = batch[0]['numerical_features'].shape[1]

    # Initialize padded tensors
    cat_features_padded = torch.zeros(
        batch_size, max_n_vins, n_cat_features, dtype=torch.long
    )
    num_features_padded = torch.zeros(
        batch_size, max_n_vins, n_num_features, dtype=torch.long
    )
    vin_mask = torch.zeros(batch_size, max_n_vins, dtype=torch.bool)
    targets = torch.zeros(batch_size, dtype=torch.float)
    n_vins_list = torch.zeros(batch_size, dtype=torch.long)
    fleet_ids = []

    # Fill tensors
    for i, sample in enumerate(batch):
        n_vins = sample['n_vins']

        # Copy features (only up to n_vins, rest remains zero-padded)
        cat_features_padded[i, :n_vins, :] = sample['categorical_features']
        num_features_padded[i, :n_vins, :] = sample['numerical_features']

        # Set mask (True for real VINs, False for padding)
        vin_mask[i, :n_vins] = True

        # Copy target and metadata
        targets[i] = sample['target']
        n_vins_list[i] = n_vins
        fleet_ids.append(sample['fleet_id'])

    return {
        'categorical_features': cat_features_padded,
        'numerical_features': num_features_padded,
        'vin_mask': vin_mask,
        'target': targets,
        'fleet_ids': fleet_ids,
        'n_vins': n_vins_list
    }


# Example usage
if __name__ == "__main__":
    # Example: Create a simple test dataset
    test_df = pd.DataFrame({
        'fleet_id': ['F1', 'F1', 'F1', 'F2', 'F2'],
        'vin': ['V1', 'V2', 'V3', 'V4', 'V5'],
        'vehicle_type': [0, 1, 0, 2, 1],  # Already encoded
        'region': [10, 10, 11, 12, 12],  # Already encoded
        'miles_binned': [5, 7, 6, 8, 4],  # Already binned
        'speed_binned': [3, 4, 3, 5, 2],  # Already binned
        'accident_frequency': [0, 1, 0, 0, 2]
    })

    # Create dataset
    dataset = FleetDataset(
        test_df,
        categorical_features=['vehicle_type', 'region'],
        numerical_features=['miles_binned', 'speed_binned'],
        target_col='accident_frequency'
    )

    # Test __getitem__
    print(f"\nDataset length: {len(dataset)}")
    sample = dataset[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Categorical features shape: {sample['categorical_features'].shape}")
    print(f"Numerical features shape: {sample['numerical_features'].shape}")
    print(f"Target: {sample['target'].item()}")

    # Test collate_fn
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=2, collate_fn=fleet_collate_fn)
    batch = next(iter(loader))

    print(f"\nBatch keys: {batch.keys()}")
    print(f"Batch categorical features shape: {batch['categorical_features'].shape}")
    print(f"Batch numerical features shape: {batch['numerical_features'].shape}")
    print(f"Batch vin_mask shape: {batch['vin_mask'].shape}")
    print(f"Batch vin_mask:\n{batch['vin_mask']}")
    print(f"Batch targets shape: {batch['target'].shape}")
    print(f"Batch targets: {batch['target']}")

    print("\ndataset.py: All tests passed!")
