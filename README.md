# Crypto Market Risk Monitor

Small ML dashboard for checking **crypto market risk** from free Binance public data.

It does not say "buy" or "sell". It also does not try to predict the exact future price.

It does this:

- downloads free Binance `1h` OHLCV candles
- builds technical features with pandas
- creates next-hour volatility/spike-risk labels
- compares simple models with XGBoost
- saves the validation winner
- shows latest risk status in a Streamlit dashboard

## Data Source

Chosen source: **Binance public market data**.

No API key is required for the planned version.

Default assets:

- `BTCUSDT`
- `ETHUSDT`
- `SOLUSDT`
- `BNBUSDT`

Default interval:

- `1h`

## Quick Start

```bash
python3 -m venv myvenv
source myvenv/bin/activate
pip install -r requirements.txt
```

Build data, features, models, and dashboard:

```bash
python -m src.data.fetch_binance
python -m src.features.build
python -m src.models.train
streamlit run app.py
```

## Pipeline

```text
Binance public 1h candles
    -> normalize OHLCV schema
    -> build features
    -> create next-hour risk labels
    -> chronological train/validation/test split
    -> compare majority baseline, logistic regression, XGBoost
    -> save selected models and reports
    -> Streamlit dashboard
```

## What The App Shows

- current market risk table
- risk status per asset
- spike-risk probability
- volatility-regime probability
- recent price chart
- historical risk score
- selected model per target

## Commands

Fetch default Binance sample:

```bash
python -m src.data.fetch_binance
```

Fetch a custom sample:

```bash
python -m src.data.fetch_binance --symbols BTCUSDT ETHUSDT --interval 1h --start 2024-01 --end 2024-12
```

Build features:

```bash
python -m src.features.build
```

Train models:

```bash
python -m src.models.train
```

Run dashboard:

```bash
streamlit run app.py
```

## Generated Files

- `data/sample/crypto_1h.parquet`
- `data/processed/features.parquet`
- `models/config.json`
- `models/volatility_regime_model.joblib`
- `models/spike_risk_model.joblib`
- `reports/metrics.json`
- `reports/model_report.md`

## Validation

```bash
pytest
python -m compileall src app.py
```

## Public Docs

- [Architecture](docs/ARCHITECTURE.md)
- [Data Card](docs/DATA_CARD.md)
- [Model Card](docs/MODEL_CARD.md)

## Limitations

- This is a risk monitor, not a trading bot.
- It uses OHLCV only, not news/order-book/funding/on-chain data.
- False warnings and missed risk events are expected.
- Model quality depends on the selected data range and target definition.

## CV Description

Built a multi-asset crypto market-risk dashboard using free Binance hourly OHLCV data, pandas, scikit-learn, XGBoost, and Streamlit. Implemented data ingestion, time-series feature engineering, chronological validation, model comparison, alert-threshold tuning, and reproducible reports.
