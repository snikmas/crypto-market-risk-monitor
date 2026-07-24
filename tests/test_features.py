import pandas as pd

from src.data.schema import FEATURE_COLUMNS, TARGET_COLUMNS
from src.features.build import build_features


def test_build_features_adds_expected_columns_without_cross_symbol_leakage():
    raw = pd.DataFrame(
        [
            {
                "symbol": "BTCUSDT",
                "timestamp": 1_700_000_000 + i * 3600,
                "open": 10 + i,
                "high": 11 + i,
                "low": 9 + i,
                "close": 10 + i,
                "volume": 100 + i,
            }
            for i in range(60)
        ]
        + [
            {
                "symbol": "ETHUSDT",
                "timestamp": 1_700_000_000 + i * 3600,
                "open": 20 + i,
                "high": 21 + i,
                "low": 19 + i,
                "close": 20 + i,
                "volume": 200 + i,
            }
            for i in range(60)
        ]
    )

    features = build_features(raw)

    for column in FEATURE_COLUMNS + TARGET_COLUMNS:
        assert column in features.columns
    btc_first = (
        features[features["symbol"] == "BTCUSDT"].sort_values("timestamp").iloc[0]
    )
    eth_first = (
        features[features["symbol"] == "ETHUSDT"].sort_values("timestamp").iloc[0]
    )
    assert pd.isna(btc_first["return_1h"])
    assert pd.isna(eth_first["return_1h"])


def test_last_row_targets_are_missing_because_next_hour_is_unknown(
    hourly_ohlcv_factory,
):
    features = build_features(hourly_ohlcv_factory(symbols=("BTCUSDT",), hours=900))
    last = features.sort_values("timestamp").iloc[-1]

    assert pd.isna(last["target_volatility_regime"])
    assert pd.isna(last["target_spike_risk"])
