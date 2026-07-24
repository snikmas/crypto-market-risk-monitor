# Data Card

## Source

The project uses free Binance public market data from the Binance archive.

Default archive source:

```text
https://data.binance.vision/data/spot/monthly/klines
```

No API key is required for the default historical download path.

## Current Local Sample

Current local raw sample:

```text
data/sample/crypto_1h.parquet
```

Scope:

- rows: 35,136
- symbols: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`
- interval: `1h`
- start: `2024-01-01 00:00 UTC`
- end: `2024-12-31 23:00 UTC`

Current processed feature file:

```text
data/processed/features.parquet
```

It has the same symbol/date coverage, with engineered features and target labels added.

## Raw Schema

The downloader normalizes Binance kline files into:

- `symbol`
- `timestamp`
- `open`
- `high`
- `low`
- `close`
- `volume`

`timestamp` is Unix seconds in UTC.

## Binance Kline Fields

The original Binance files include:

- open time
- open
- high
- low
- close
- volume
- close time
- quote volume
- trade count
- taker-buy base volume
- taker-buy quote volume

This project keeps only the fields needed for the current OHLCV model.

## Why This Data Is Good Enough For The Project

- It is free.
- It is reproducible.
- It has real exchange candles.
- It supports hourly data.
- It supports multiple assets.
- It does not require private credentials.

## Data Limitations

- It only contains OHLCV data.
- It does not include order-book depth.
- It does not include funding rates.
- It does not include liquidation data.
- It does not include news or social sentiment.
- It does not include on-chain data.
- The local sample covers only one year, so it may not represent all market regimes.

## Interview Explanation

Say:

```text
I used Binance public hourly OHLCV candles because they are free, reproducible, and close to real exchange data. I normalized them into a simple schema so the rest of the pipeline does not depend on Binance-specific column names.
```
