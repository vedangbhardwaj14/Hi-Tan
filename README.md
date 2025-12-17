# HI-TAN - Hierarchical Telematics Attention Network

A PyTorch-based deep learning model for predicting fleet accident frequency from VIN-level quarterly telematics data using hierarchical attention mechanisms.

## Architecture

**HI-TAN** uses a 4-stage hierarchical architecture:

1. **Feature Tokenization**: Categorical embeddings + quantile-binned numerical embeddings
2. **VIN-Level Transformer**: Self-attention over feature tokens to learn intra-vehicle patterns
3. **Fleet Attention Pooling**: Hierarchical attention to weight risky drivers higher
4. **Negative Binomial Loss**: Handles zero-inflated count data with learnable dispersion

```
VIN Features → Tokenizer → VIN Transformer → Fleet Attention → Risk Score
```

## Quick Start

### Installation

```bash
# Clone repository
cd Hi-TAN

# Create conda environment (recommended)
mamba env create -f environment.yml
conda activate hitan

# Alternative: pip install
pip install -r requirements.txt
```

### Configuration

1. Create `.env` file with Snowflake credentials:
```bash
SNOWFLAKE_ACCOUNT=your_account
SNOWFLAKE_USER=your_user
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_WAREHOUSE=your_warehouse
SNOWFLAKE_DATABASE=your_database
SNOWFLAKE_SCHEMA=your_schema
```

2. Update `config.yaml` with your feature names and data splits

### Training

```bash
# Launch Jupyter Lab
jupyter lab

# Open and run train_hitan.ipynb
```

Or run programmatically:
```python
from src.data_loader import load_data_from_snowflake
from src.model import HITAN, NegativeBinomialLoss
# ... see train_hitan.ipynb for complete example
```

## Project Structure

```
Hi-TAN/
├── train_hitan.ipynb         # Main training notebook
├── config.yaml               # Hyperparameters and settings
├── environment.yml           # Conda environment
├── requirements.txt          # Pip dependencies
│
├── src/                      # Helper modules (~730 lines total)
│   ├── data_loader.py        # Snowflake data loading
│   ├── dataset.py            # PyTorch Dataset + collate function
│   ├── features.py           # QuantileBinner + FeatureTokenizer
│   ├── model.py              # All 4 model components
│   └── utils.py              # Training, metrics, visualization
│
├── data/                     # Data storage (git-ignored)
│   ├── processed/            # Processed data from Snowflake
│   └── checkpoints/          # Training checkpoints
│
└── outputs/                  # Training outputs (git-ignored)
    ├── models/               # Saved model weights
    └── figures/              # Visualizations
```

## Model Components

### 1. Feature Tokenization
- Each feature (categorical or numerical) becomes an embedded token
- Numerical features are quantile-binned then embedded
- Creates a sequence of feature vectors per VIN

### 2. VIN-Level Transformer
- 2-layer transformer encoder (configurable)
- Learns feature interactions within each vehicle
- Outputs a single VIN representation via mean pooling

### 3. Fleet Attention Pooling
- Learns attention weights over VINs in a fleet
- High-risk VINs receive higher attention weights
- Enables interpretability: see which drivers contribute to fleet risk

### 4. Negative Binomial Loss
- Appropriate for zero-inflated count data
- Learnable dispersion parameter
- Handles overdispersion (variance > mean)

## Key Features

- **Notebook-centric**: All experimentation in `train_hitan.ipynb`
- **Minimal helpers**: Only 5 modules (~730 lines total) in `src/`
- **Fork-friendly**: Clone, create environment, run notebook
- **Interpretable**: Attention weights show which VINs drive risk
- **Flexible**: Easy to modify features and hyperparameters in `config.yaml`

## Example Usage

```python
# Load and preprocess data
from src.data_loader import load_data_from_snowflake, prepare_train_val_test_split
df = load_data_from_snowflake(query, conn_params)
train_df, val_df, test_df = prepare_train_val_test_split(df, quarters)

# Create datasets
from src.dataset import FleetDataset, fleet_collate_fn
train_dataset = FleetDataset(train_df, config)
train_loader = DataLoader(train_dataset, collate_fn=fleet_collate_fn)

# Initialize model
from src.model import HITAN, NegativeBinomialLoss
model = HITAN(cat_vocab_sizes, num_bins=10, d_model=128, n_layers=2)
criterion = NegativeBinomialLoss()

# Train
from src.utils import train_epoch, validate
for epoch in range(epochs):
    train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, metrics = validate(model, val_loader, criterion, device)

# Visualize attention
from src.utils import visualize_fleet_attention
visualize_fleet_attention(model, sample_batch)
```

## Configuration

Edit `config.yaml` to customize:
- Snowflake query and data splits
- Feature names (categorical and numerical)
- Model hyperparameters (embedding_dim, d_model, n_heads, n_layers)
- Training settings (batch_size, learning_rate, epochs)

## Requirements

- Python 3.10+
- PyTorch 2.1+
- CUDA 11.8+ (for GPU training, optional)
- Snowflake account for data loading

## License

MIT License

## Citation

If you use HI-TAN in your research, please cite:
```
@software{hitan2024,
  title={HI-TAN: Hierarchical Telematics Attention Network for Risk Scoring},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/Hi-TAN}
}
```

## Contributing

Contributions welcome! Please open an issue or pull request.

## Support

For questions or issues, please open a GitHub issue.
