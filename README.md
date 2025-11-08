# Next-Bar-Up: Production ML for 1-Minute Candle Prediction

A production-quality machine learning system for predicting 1-minute candle characteristics in liquid futures markets (e.g., NQ). Predicts:
1. **Direction** (Up/Down) - Classification
2. **Body %** - Regression
3. **Upper/Lower Wick %** - Regression

Built with Python 3.11, LightGBM, and Streamlit for real-time inference and backtesting.

## Features

- **Leakage-Free Pipeline**: Strict time-based splits with grouped cross-validation
- **Order Flow Features**: Aggregates ~0.25s tick data into minute-level features with rolling statistics
- **Advanced Models**: LightGBM with Optuna hyperparameter tuning and probability calibration
- **Comprehensive Evaluation**: ROC/PR curves, calibration plots, SHAP analysis, feature importance
- **Interactive Web App**: Streamlit dashboard for nowcasting, backtesting, and trade simulation
- **Production Ready**: Type-hinted code, logging, versioned model artifacts, metadata tracking

## Repository Structure

```
next-bar-up/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── config.yaml                # Configuration parameters
├── app.py                     # Streamlit web application
│
├── src/
│   ├── data/
│   │   ├── load.py            # PKL data loading with timezone handling
│   │   ├── minute_bars.py     # OHLCV bar construction
│   │   ├── features.py        # Feature engineering (rolling stats, order flow)
│   │   ├── labels.py          # Label generation (direction, body%, wick%)
│   │   └── splits.py          # Time-based splits & grouped CV
│   │
│   ├── models/
│   │   ├── utils.py           # Model persistence, metadata, evaluation
│   │   ├── tuning.py          # Optuna hyperparameter optimization
│   │   ├── train_classifier.py  # Direction classifier training
│   │   ├── train_regressor.py   # Body/wick regressor training
│   │   └── infer.py           # Batch inference & latest-bar prediction
│   │
│   └── viz/
│       └── plots.py           # ROC, PR, calibration, SHAP plots
│
├── models/                    # Saved model artifacts
│   ├── direction_classifier/
│   │   ├── model.pkl
│   │   ├── metadata.json
│   │   └── feature_importance.csv
│   └── body_wick_regressor/
│       ├── model.pkl
│       └── metadata.json
│
├── predictions/               # Model predictions
│   └── test_predictions.parquet
│
├── cache/                     # Intermediate processed data
│   ├── raw.parquet
│   ├── minute.parquet
│   ├── features.parquet
│   └── labels.parquet
│
└── notebooks/                 # Optional EDA notebooks
    └── EDA.ipynb
```

## Installation

### Prerequisites
- Python 3.11
- 12GB RAM (for training)
- PKL files with ~0.25s order flow snapshots

### Setup

```bash
# Clone repository
cd next-bar-up

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Configure Paths

Edit `config.yaml` to point to your PKL files:

```yaml
paths:
  pkl_glob: "/home/ewindsor/order-flo-pro/ml-absorption/market_data_downloads/*.pkl"
  cache_dir: "cache"
  models_dir: "models"
  predictions_dir: "predictions"

timezone:
  input_tz: "UTC"
  output_tz: "America/New_York"  # or Pacific/Honolulu
```

### 2. Data Pipeline

Run the data processing pipeline:

```bash
# Step 1: Load PKL files and unify timezone
python -m src.data.load \
  --pkl_glob "data/*.pkl" \
  --out "cache/raw.parquet" \
  --timezone "America/New_York" \
  --tz_in "UTC"

# Step 2: Build 1-minute OHLCV bars
python -m src.data.minute_bars \
  --in "cache/raw.parquet" \
  --out "cache/minute.parquet"

# Step 3: Engineer features
python -m src.data.features \
  --in "cache/minute.parquet" \
  --tick_data "cache/raw.parquet" \
  --out "cache/features.parquet"

# Step 4: Generate labels
python -m src.data.labels \
  --in "cache/minute.parquet" \
  --out "cache/labels.parquet"
```

### 3. Train Models

```bash
# Train direction classifier (with optional tuning)
python -m src.models.train_classifier \
  --X "cache/features.parquet" \
  --y "cache/labels.parquet" \
  --out_dir "models/" \
  --tune \
  --n_trials 50 \
  --calibrate isotonic

# Train body/wick regressor
python -m src.models.train_regressor \
  --X "cache/features.parquet" \
  --y "cache/labels.parquet" \
  --out_dir "models/" \
  --tune \
  --n_trials 50
```

### 4. Generate Predictions

```bash
# Inference on test set
python -m src.models.infer \
  --X "cache/features.parquet" \
  --y "cache/labels.parquet" \
  --models_dir "models/" \
  --out "predictions/test_predictions.parquet"
```

### 5. Launch Streamlit App

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501` to access the web interface.

## Web Application

The Streamlit app provides 5 interactive panels:

### 1. Nowcast 🔮
- Shows latest N predictions
- Direction probability gauge
- Predicted body/wick percentages
- Real-time confidence metrics

### 2. Backtest Summary 📊
- Accuracy, Precision, Recall, F1, ROC AUC, PR AUC
- ROC and Precision-Recall curves
- Confusion matrix
- Calibration curve
- Threshold-based filtering

### 3. Body/Wick Quality 📏
- Predicted vs Actual scatter plots
- Distribution comparisons
- MAE, RMSE, correlation metrics
- Per-target analysis

### 4. Feature Insights 🔍
- Feature importance rankings (gain-based)
- SHAP summary plots (optional, memory-capped)
- Top-N feature tables
- Interactive feature selection

### 5. Trade Simulation 💰
- Simple long/short/flat strategy
- Configurable confidence thresholds
- Transaction cost modeling
- Cumulative PnL curve
- Win rate and expectancy metrics

## Configuration

Key parameters in `config.yaml`:

```yaml
# Time windows for feature engineering
feature_windows:
  short_term: [5, 15, 30, 60]    # seconds
  medium_term: [120, 300, 900]    # 2m, 5m, 15m

# Statistics to compute
feature_stats:
  - mean
  - std
  - min
  - max
  - last
  - ema
  - slope

# Train/Valid/Test split
model:
  train_ratio: 0.70
  valid_ratio: 0.15
  test_ratio: 0.15

# Optuna tuning budget
optuna_trials: 100
optuna_timeout_hours: 2

# Calibration
calibration_method: "isotonic"  # or "sigmoid"
```

## Data Requirements

### Input PKL Schema

Expected columns (non-exhaustive):
- `timestamp`: Timezone-aware datetime
- `price_delta_5s`, `price_delta_15s`, ..., `price_delta_15m`
- `volume_5s`, ..., `volume_15m`
- `volume_bid_*`, `volume_ask_*`
- `volume_bid_pct_*`, `volume_ask_pct_*`
- `cvd_*` (Cumulative Volume Delta)
- `delta_bid_*`, `delta_ask_*`
- `trade_bid_pct_*`, `trade_ask_pct_*`

The system handles:
- Variable sampling intervals (~0.25s cadence)
- Timezone conversion
- Missing values
- Duplicate timestamps

## Model Architecture

### Direction Classifier
- **Algorithm**: LightGBM binary classifier
- **Calibration**: Isotonic regression on validation set
- **Hyperparameters**: Tuned with Optuna (num_leaves, max_depth, learning_rate, etc.)
- **Target**: Binary (1 = up, 0 = down)

### Body/Wick Regressor
- **Algorithm**: Multi-output LightGBM regressor
- **Targets**: 3 continuous values (body_pct, upper_wick_pct, lower_wick_pct)
- **Constraint**: Sum to 1.0 (normalized percentages)

### Feature Engineering

For each 1-minute bar:
- **Price features**: OHLC, range, body%, wicks, returns, ROC
- **Volume features**: Ratios, moving averages, spikes
- **Order flow**: Bid/ask imbalance, CVD slopes, trade distributions
- **Rolling stats**: 1m, 2m, 5m, 15m, 30m windows
- **Regime flags**: Volatility terciles, session phase (RTH/Globex)
- **Time features**: Cyclical encoding of hour/minute

### Evaluation Metrics

**Classifier**:
- Accuracy, Precision, Recall, F1
- ROC AUC, PR AUC
- Calibration error
- Confusion matrix
- Lift curves by threshold

**Regressor**:
- MAE, RMSE, MAPE per target
- Predicted vs actual distributions
- Correlation coefficients

## Avoiding Data Leakage

Critical safeguards:
1. **Time-based splits**: Train → Valid → Test (no shuffling)
2. **Purged CV**: Gap between train/test folds
3. **Feature alignment**: Only data up to bar close used
4. **Forward-only**: No future information in feature engineering

## Memory Management

For 12GB RAM constraint:
- Process data in chunks if needed
- Cap feature count (priority order flow features)
- Limit SHAP samples (default: 1000)
- Use Parquet for efficient I/O
- Cache intermediate results

## Model Artifacts

Each trained model saves:
- `model.pkl`: Serialized model object
- `metadata.json`: Train/valid/test date ranges, hyperparameters, metrics
- `features.json`: Feature names and schema
- `feature_importance.csv`: Ranked feature importances

Example metadata:
```json
{
  "model_type": "classifier",
  "model_name": "direction_classifier",
  "train_date_range": ["2024-01-01", "2024-03-01"],
  "valid_date_range": ["2024-03-01", "2024-03-15"],
  "test_date_range": ["2024-03-15", "2024-04-01"],
  "n_features": 127,
  "performance_metrics": {
    "accuracy": 0.612,
    "f1": 0.598,
    "roc_auc": 0.651
  },
  "created_at": "2024-04-01T10:30:00"
}
```

## MODEL_CARD.md

See `MODEL_CARD.md` for detailed model documentation including:
- Training data characteristics
- Performance on held-out test set
- Known limitations and caveats
- Recommended use cases

## Advanced Usage

### Custom Feature Engineering

Add your own features in `src/data/features.py`:

```python
# Example: Add custom indicator
df['custom_feature'] = compute_my_indicator(df['price'], df['volume'])
```

### Hyperparameter Tuning

Adjust tuning budget:
```bash
python -m src.models.train_classifier \
  --X cache/features.parquet \
  --y cache/labels.parquet \
  --out_dir models/ \
  --tune \
  --n_trials 200  # More trials for better optimization
```

### Session Filtering

Filter by RTH/Globex in config:
```yaml
sessions:
  rth_start: "09:30"
  rth_end: "16:00"
```

### Timezone Options

Supported timezones:
- `America/New_York` (default)
- `Pacific/Honolulu`
- Any valid pytz timezone

## Troubleshooting

### Out of Memory
- Reduce feature count in `features.py`
- Process data in smaller chunks
- Disable SHAP analysis
- Use `max_files` parameter in load.py

### Poor Model Performance
- Check for data leakage
- Verify timestamp alignment
- Increase feature engineering windows
- Tune hyperparameters longer
- Collect more training data

### Prediction Errors
- Ensure features match trained model schema
- Check for missing/infinite values
- Verify timezone consistency

## Performance Expectations

Typical performance on NQ futures (1-minute bars):

**Direction Classifier**:
- Accuracy: 55-65%
- ROC AUC: 0.60-0.70
- F1 Score: 0.55-0.65

**Body/Wick Regressor**:
- Body % MAE: 0.08-0.12
- Upper Wick % MAE: 0.06-0.10
- Lower Wick % MAE: 0.06-0.10

Note: Performance varies by market regime, data quality, and feature engineering.

## Citation

If you use this code, please cite:

```
Next-Bar-Up: Production ML System for 1-Minute Candle Prediction
Author: [Your Name]
Year: 2025
Repository: https://github.com/[username]/next-bar-up
```

## License

MIT License - See LICENSE file

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## Support

For issues or questions:
- Open a GitHub issue
- Check documentation in `docs/`
- Review MODEL_CARD.md for known limitations

## Acknowledgments

- Built with LightGBM, Optuna, Streamlit, and scikit-learn
- Order flow data pipeline inspired by professional trading systems
- Feature engineering techniques from academic quant research

---

**Disclaimer**: This software is for educational and research purposes only. Not financial advice. Trading involves risk of loss. Past performance does not guarantee future results. Always test thoroughly on paper before live trading.
