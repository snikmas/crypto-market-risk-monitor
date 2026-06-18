RAW_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

FEATURE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "return_1h",
    "return_24h",
    "return_7d",
    "log_return",
    "volatility_24h",
    "volatility_7d",
    "volatility_30d",
    "volatility_lag_24h",
    "volume_ma_24h",
    "volume_ratio",
    "ma_50",
    "distance_ma_50",
    "hour",
    "hour_sin",
    "hour_cos",
]

TARGET_COLUMNS = ["target_volatility_regime", "target_spike_risk"]
