"""
Data loading and preprocessing for HI-TAN.

This module handles:
- Snowflake database connections
- Data loading from SQL queries
- Train/val/test splitting by quarters
- Fleet-level grouping

You can replace the Snowflake connection code with your existing implementation.
"""

import os
import pandas as pd
import snowflake.connector
from typing import Dict, List, Tuple, Optional
from dotenv import load_dotenv


def load_data_from_snowflake(
    query: str,
    conn_params: Optional[Dict] = None
) -> pd.DataFrame:
    """
    Load VIN-level quarterly telematics data from Snowflake.

    Args:
        query: SQL query to execute
        conn_params: Snowflake connection parameters. If None, loads from environment variables.

    Returns:
        DataFrame with VIN-level quarterly data

    Example:
        >>> query = "SELECT * FROM telematics_vin_quarterly WHERE quarter >= '2020Q1'"
        >>> df = load_data_from_snowflake(query)
    """
    # Load environment variables
    load_dotenv()

    # Use provided conn_params or load from environment
    if conn_params is None:
        conn_params = {
            'account': os.getenv('SNOWFLAKE_ACCOUNT'),
            'user': os.getenv('SNOWFLAKE_USER'),
            'password': os.getenv('SNOWFLAKE_PASSWORD'),
            'warehouse': os.getenv('SNOWFLAKE_WAREHOUSE'),
            'database': os.getenv('SNOWFLAKE_DATABASE'),
            'schema': os.getenv('SNOWFLAKE_SCHEMA')
        }

    # Validate connection parameters
    missing_params = [k for k, v in conn_params.items() if v is None]
    if missing_params:
        raise ValueError(f"Missing Snowflake connection parameters: {missing_params}")

    try:
        # Connect to Snowflake
        conn = snowflake.connector.connect(**conn_params)
        cursor = conn.cursor()

        print(f"Connected to Snowflake: {conn_params['database']}.{conn_params['schema']}")

        # Execute query
        print(f"Executing query...")
        cursor.execute(query)

        # Fetch results
        df = cursor.fetch_pandas_all()
        print(f"Loaded {len(df):,} rows from Snowflake")

        # Close connection
        cursor.close()
        conn.close()

        return df

    except Exception as e:
        print(f"Error connecting to Snowflake: {str(e)}")
        raise


def prepare_train_val_test_split(
    df: pd.DataFrame,
    quarters_dict: Dict[str, List[str]],
    quarter_col: str = 'quarter'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data by quarters for temporal validation.

    Args:
        df: Input DataFrame with a quarter column
        quarters_dict: Dictionary with 'train', 'val', 'test' keys mapping to list of quarters
        quarter_col: Name of the quarter column

    Returns:
        Tuple of (train_df, val_df, test_df)

    Example:
        >>> quarters = {
        ...     'train': ['2020Q1', '2020Q2', '2020Q3', '2020Q4'],
        ...     'val': ['2021Q1', '2021Q2'],
        ...     'test': ['2021Q3', '2021Q4']
        ... }
        >>> train_df, val_df, test_df = prepare_train_val_test_split(df, quarters)
    """
    train_quarters = quarters_dict.get('train', [])
    val_quarters = quarters_dict.get('val', [])
    test_quarters = quarters_dict.get('test', [])

    # Split by quarter
    train_df = df[df[quarter_col].isin(train_quarters)].copy()
    val_df = df[df[quarter_col].isin(val_quarters)].copy()
    test_df = df[df[quarter_col].isin(test_quarters)].copy()

    print(f"\nData split:")
    print(f"  Train: {len(train_df):,} rows ({len(train_df[quarter_col].unique())} quarters)")
    print(f"  Val:   {len(val_df):,} rows ({len(val_df[quarter_col].unique())} quarters)")
    print(f"  Test:  {len(test_df):,} rows ({len(test_df[quarter_col].unique())} quarters)")

    # Validate no overlap
    all_quarters = set(train_quarters + val_quarters + test_quarters)
    if len(all_quarters) != len(train_quarters) + len(val_quarters) + len(test_quarters):
        print("Warning: Overlapping quarters detected in train/val/test splits!")

    return train_df, val_df, test_df


def group_vins_by_fleet(
    df: pd.DataFrame,
    fleet_col: str = 'fleet_id',
    vin_col: str = 'vin'
) -> Dict[str, pd.DataFrame]:
    """
    Group VIN records by fleet_id.

    Args:
        df: Input DataFrame with fleet_id and VIN columns
        fleet_col: Name of fleet identifier column
        vin_col: Name of VIN identifier column

    Returns:
        Dictionary mapping fleet_id to DataFrame of VINs in that fleet

    Example:
        >>> fleet_groups = group_vins_by_fleet(df)
        >>> print(f"Number of fleets: {len(fleet_groups)}")
        >>> for fleet_id, fleet_df in fleet_groups.items():
        ...     print(f"Fleet {fleet_id}: {len(fleet_df)} VINs")
    """
    # Group by fleet
    fleet_groups = {}
    for fleet_id, group_df in df.groupby(fleet_col):
        fleet_groups[fleet_id] = group_df

    # Statistics
    fleet_sizes = [len(group_df[vin_col].unique()) for group_df in fleet_groups.values()]

    print(f"\nFleet statistics:")
    print(f"  Total fleets: {len(fleet_groups):,}")
    print(f"  Avg VINs per fleet: {sum(fleet_sizes) / len(fleet_sizes):.1f}")
    print(f"  Min VINs per fleet: {min(fleet_sizes)}")
    print(f"  Max VINs per fleet: {max(fleet_sizes)}")

    return fleet_groups


def handle_missing_values(
    df: pd.DataFrame,
    categorical_features: List[str],
    numerical_features: List[str],
    cat_fill_value: str = 'MISSING',
    num_fill_value: float = -99999.0
) -> pd.DataFrame:
    """
    Handle missing values in categorical and numerical features.

    Args:
        df: Input DataFrame
        categorical_features: List of categorical feature column names
        numerical_features: List of numerical feature column names
        cat_fill_value: Value to fill for missing categoricals
        num_fill_value: Value to fill for missing numericals

    Returns:
        DataFrame with missing values filled

    Example:
        >>> df_clean = handle_missing_values(
        ...     df,
        ...     categorical_features=['vehicle_type', 'region'],
        ...     numerical_features=['miles_driven', 'avg_speed']
        ... )
    """
    df = df.copy()

    # Fill categorical missing values
    for col in categorical_features:
        if col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                df[col] = df[col].fillna(cat_fill_value)
                print(f"  Filled {missing_count} missing values in '{col}' with '{cat_fill_value}'")

    # Fill numerical missing values
    for col in numerical_features:
        if col in df.columns:
            missing_count = df[col].isna().sum()
            if missing_count > 0:
                df[col] = df[col].fillna(num_fill_value)
                print(f"  Filled {missing_count} missing values in '{col}' with {num_fill_value}")

    return df


def get_categorical_vocab_sizes(
    df: pd.DataFrame,
    categorical_features: List[str]
) -> Dict[str, int]:
    """
    Compute vocabulary sizes for categorical features.

    Args:
        df: Input DataFrame
        categorical_features: List of categorical feature column names

    Returns:
        Dictionary mapping feature name to vocabulary size

    Example:
        >>> vocab_sizes = get_categorical_vocab_sizes(df, ['vehicle_type', 'region'])
        >>> print(vocab_sizes)
        {'vehicle_type': 10, 'region': 50}
    """
    vocab_sizes = {}

    print("\nCategorical vocabulary sizes:")
    for col in categorical_features:
        if col in df.columns:
            n_unique = df[col].nunique()
            vocab_sizes[col] = n_unique + 1  # +1 for padding/unknown
            print(f"  {col}: {n_unique} unique values → vocab_size={vocab_sizes[col]}")
        else:
            print(f"  Warning: Column '{col}' not found in DataFrame")

    return vocab_sizes


# Example usage
if __name__ == "__main__":
    # Example: Load data from Snowflake
    query = """
    SELECT
        fleet_id,
        vin,
        quarter,
        accident_frequency,
        vehicle_type,
        driver_age_group,
        region,
        miles_driven,
        avg_speed,
        harsh_braking_count
    FROM telematics_vin_quarterly
    WHERE quarter >= '2020Q1'
    ORDER BY fleet_id, vin, quarter
    """

    # Load data
    # df = load_data_from_snowflake(query)

    # Example: Split data
    # quarters = {
    #     'train': ['2020Q1', '2020Q2', '2020Q3', '2020Q4'],
    #     'val': ['2021Q1', '2021Q2'],
    #     'test': ['2021Q3', '2021Q4']
    # }
    # train_df, val_df, test_df = prepare_train_val_test_split(df, quarters)

    # Example: Group by fleet
    # fleet_groups = group_vins_by_fleet(train_df)

    print("data_loader.py: All functions defined successfully")
