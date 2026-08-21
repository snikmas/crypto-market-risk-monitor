# Crypto Market Risk Monitor

An interactive Streamlit dashboard and reproducible machine-learning pipeline
for exploring elevated volatility and spike-risk conditions across four crypto
assets.

The repository opens with a bundled **historical 2024 demo snapshot**. You do
not need an API key, a data download, or model retraining to run it.

![Crypto Market Risk Monitor dashboard](assets/dashboard.png)

> Educational portfolio demonstration only. It is not financial advice, a
> trading signal, or an automated trading system.

## What the demo shows

- Historical risk scores for BTCUSDT, ETHUSDT, SOLUSDT, and BNBUSDT
- Next-hour volatility-regime and spike-risk probabilities
- A clear normal/warning/high-risk classification
- Plain-language context for the selected snapshot
- Price and risk history for each asset
- Downloadable CSV risk snapshot
- Honest held-out model metrics and limitations

## Run it locally

Python 3.11+ is recommended.

```bash
git clone https://github.com/snikmas/crypto-market-risk-monitor.git
cd crypto-market-risk-monitor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. The tracked sample data and small saved model
artifacts make the dashboard work immediately after installation.

## Product modes

| Mode | Purpose | Network required? |
| --- | --- | --- |
| Historical demo | Review the bundled 2024 dashboard and model results | No |
| Rebuild features | Recreate engineered features from bundled raw candles | No |
| Retrain | Recompare baselines and regenerate saved models/reports | No |
| Refresh archive | Download another bounded Binance monthly dataset | Yes |

The dashboard never describes the bundled snapshot as live or current.

## Reproduce the pipeline

Build features and retrain from the bundled sample:

```bash
python -m src.features.build
python -m src.models.train
```

Download a different bounded archive sample:

```bash
python -m src.data.fetch_binance \
  --symbols BTCUSDT ETHUSDT \
  --interval 1h \
  --start 2024-01 \
  --end 2024-12
```

Binance's public monthly kline archive requires no API key. Retraining is a
deliberate CLI action and never happens during dashboard startup.

## How it works

```text
Binance public hourly OHLCV
        ↓
schema normalization and per-asset feature engineering
        ↓
chronological train / validation / test split
        ↓
majority baseline vs logistic regression vs XGBoost
        ↓
validation-winner selection and held-out evaluation
        ↓
saved model bundle, reports, and Streamlit dashboard
```

The model uses returns, rolling volatility, relative volume, moving-average
distance, and hour-of-day features. It estimates two labels:

- **Volatility regime:** whether the following hour is unusually volatile
- **Spike risk:** whether the following hour has an unusually large absolute move

## Measured results

The bundled model report records:

| Target | Model | Precision | Recall | F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Volatility regime | XGBoost | 0.374 | 0.580 | 0.454 | 0.684 |
| Spike risk | XGBoost | 0.230 | 0.603 | 0.333 | 0.729 |

These results show limited signal, not reliable trading performance. False
warnings and missed events are expected. See the [model
card](docs/MODEL_CARD.md) for the intended-use boundary.

## Project structure

```text
app.py                  Streamlit buyer-facing dashboard
src/data/               Binance archive ingestion and schema
src/features/           time-series feature and label generation
src/models/             training, selection, persistence, and scoring
models/                 bundled saved demo classifiers
data/sample/            bundled historical candles
reports/                machine-readable and human-readable evaluation
tests/                  regression tests
```

More detail:

- [Architecture](docs/ARCHITECTURE.md)
- [Data card](docs/DATA_CARD.md)
- [Model card](docs/MODEL_CARD.md)
- [Model report](reports/model_report.md)
- [Release notes](RELEASE_NOTES.md)

## Quality checks

```bash
python -m pytest -q
python -m compileall -q src app.py tests
```

GitHub Actions runs these checks on every push and pull request.

## What can be customized for a client

- Alternative market, business, or operational datasets
- Private REST APIs and authenticated data sources
- Client-specific risk definitions and thresholds
- Branded dashboards, filters, and charts
- Scheduled refresh workflows
- CSV/PDF reporting and alert delivery
- Deployment and access controls

The transferable product is the full data-to-dashboard workflow; crypto is the
safe public demonstration domain.

## Limitations

- The bundled dataset covers 2024 only.
- Features use OHLCV, not news, order books, funding, or on-chain data.
- Evaluation uses one chronological split rather than walk-forward validation.
- Alert thresholds are demonstration choices, not financial risk limits.
- The local demo is not a production monitoring service.

## License

MIT. See [LICENSE](LICENSE).
