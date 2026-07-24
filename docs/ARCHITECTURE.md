# Architecture

The project is a local-first multi-asset crypto market-risk monitor.

```text
Binance public 1h OHLCV candles
        |
        v
raw parquet file
        |
        v
feature builder
        |
        v
processed feature parquet
        |
        v
chronological train / validation / test split
        |
        v
model comparison + selected risk classifiers
        |
        v
saved model bundle + reports
        |
        v
Streamlit dashboard
```

## Main Components

## Data Download

File:

```text
src/data/fetch_binance.py
```

Responsibility:

- download Binance monthly kline zip files
- read the CSV inside each zip
- normalize fields into `symbol`, `timestamp`, `open`, `high`, `low`, `close`, `volume`
- save the combined dataset as parquet

## Feature Build

File:

```text
src/features/build.py
```

Responsibility:

- build features independently per symbol
- calculate returns, volatility, volume ratio, moving-average distance, and hour features
- create next-hour target labels
- save processed features as parquet

## Training

File:

```text
src/models/train.py
```

Responsibility:

- load processed feature data
- remove rows that do not have enough rolling-history context
- split chronologically into train, validation, and test
- train majority-class baseline, logistic regression, and XGBoost
- choose validation winner
- write saved model files and reports

## Prediction

File:

```text
src/models/predict.py
```

Responsibility:

- load saved models
- score rows in batches
- calculate probabilities and combined risk score
- map risk score to `normal`, `warning`, or `high risk`

## Dashboard

File:

```text
app.py
```

Responsibility:

- load feature data and model bundle
- score market history
- show latest risk state per asset
- show selected asset chart and recent warnings
- show selected model and threshold information

## Why This Architecture Works

- Each stage can be run independently.
- Generated artifacts are saved to disk.
- The dashboard does not retrain models.
- The model report can be reviewed without running the app.
- Tests can check important stages without external services.

## Boundaries

This architecture is for a portfolio-grade local ML dashboard. It is not yet a production system.

Missing production concerns:

- scheduler
- deployment
- monitoring
- alert delivery
- data-quality checks
- model drift tracking
- secrets management
- production database

## Interview Explanation

Say:

```text
I separated the project into data, features, training, prediction, and dashboard layers. That makes the workflow reproducible and keeps the dashboard simple because it only loads saved artifacts instead of retraining models.
```
