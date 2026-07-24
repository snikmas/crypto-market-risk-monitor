from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def daily_ohlcv_factory():
    def _make(
        symbols: tuple[str, ...] = ("BTC", "ETH"), days: int = 950
    ) -> pd.DataFrame:
        rows = []
        start = 1_700_000_000
        for symbol_idx, symbol in enumerate(symbols):
            base = 100 + symbol_idx * 25
            for day in range(days):
                wave = np.sin(day / 12) * 2
                trend = day * 0.02
                jump = 8 if day % 211 == 0 else 0
                close = base + trend + wave + jump
                open_price = close * (1 - 0.001)
                rows.append(
                    {
                        "symbol": symbol,
                        "timestamp": start + day * 86_400,
                        "open": open_price,
                        "high": close * 1.01,
                        "low": close * 0.99,
                        "close": close,
                        "volume": 1000 + (day % 7) * 20 + symbol_idx * 100,
                    }
                )
        return pd.DataFrame(rows)

    return _make


@pytest.fixture
def hourly_ohlcv_factory():
    def _make(
        symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT"), hours: int = 950
    ) -> pd.DataFrame:
        rows = []
        start = 1_700_000_000
        for symbol_idx, symbol in enumerate(symbols):
            base = 100 + symbol_idx * 25
            for hour in range(hours):
                wave = np.sin(hour / 12) * 2
                trend = hour * 0.02
                jump = 8 if hour % 211 == 0 else 0
                close = base + trend + wave + jump
                rows.append(
                    {
                        "symbol": symbol,
                        "timestamp": start + hour * 3600,
                        "open": close * 0.999,
                        "high": close * 1.01,
                        "low": close * 0.99,
                        "close": close,
                        "volume": 1000 + (hour % 24) * 20 + symbol_idx * 100,
                    }
                )
        return pd.DataFrame(rows)

    return _make
