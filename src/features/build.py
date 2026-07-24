import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import RAW_COLUMNS
from src.paths import PROCESSED_FEATURES_PATH, SAMPLE_DATA_PATH


def load_raw_ohlcv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing raw OHLCV data: {path}.")
    if path.suffix == ".csv":
        data = pd.read_csv(path, encoding="utf-8-sig")
        if {"Start", "Open", "High", "Low", "Close", "Volume"}.issubset(data.columns):
            timestamps = pd.to_datetime(data["Start"], utc=True)
            data = pd.DataFrame(
                {
                    "symbol": "BTC",
                    "timestamp": timestamps.map(lambda value: int(value.timestamp())),
                    "open": data["Open"],
                    "high": data["High"],
                    "low": data["Low"],
                    "close": data["Close"],
                    "volume": data["Volume"],
                }
            )
    else:
        data = pd.read_parquet(path)
    missing = set(RAW_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")
    return data[RAW_COLUMNS].copy()


def add_features_for_symbol(group: pd.DataFrame) -> pd.DataFrame:
    df = group.sort_values("timestamp").copy()
    df["return_1h"] = df["close"].pct_change(1)
    df["return_24h"] = df["close"].pct_change(24)
    df["return_7d"] = df["close"].pct_change(168)
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    df["volatility_24h"] = df["return_1h"].rolling(24, min_periods=24).std()
    df["volatility_7d"] = df["return_1h"].rolling(168, min_periods=168).std()
    df["volatility_30d"] = df["return_1h"].rolling(720, min_periods=720).std()
    df["volatility_lag_24h"] = df["volatility_24h"].shift(24)

    df["volume_ma_24h"] = df["volume"].rolling(24, min_periods=24).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_24h"]

    df["ma_50"] = df["close"].rolling(50, min_periods=50).mean()
    df["distance_ma_50"] = (df["close"] - df["ma_50"]) / df["ma_50"]

    timestamps = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    df["hour"] = timestamps.dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df


def add_targets_for_symbol(group: pd.DataFrame) -> pd.DataFrame:
    df = group.sort_values("timestamp").copy()
    abs_return = df["return_1h"].abs()
    next_abs_return = abs_return.shift(-1)

    volatility_threshold = abs_return.rolling(168, min_periods=168).quantile(0.75)
    spike_threshold = abs_return.rolling(720, min_periods=720).quantile(0.90)

    df["target_volatility_regime"] = (next_abs_return > volatility_threshold).astype(
        "Int64"
    )
    df["target_spike_risk"] = (next_abs_return > spike_threshold).astype("Int64")
    df.loc[
        next_abs_return.isna(), ["target_volatility_regime", "target_spike_risk"]
    ] = pd.NA
    return df


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.sort_values(["symbol", "timestamp"]).drop_duplicates(
        ["symbol", "timestamp"]
    )
    featured = pd.concat(
        [add_features_for_symbol(group) for _, group in data.groupby("symbol")],
        ignore_index=True,
    )
    targeted = pd.concat(
        [add_targets_for_symbol(group) for _, group in featured.groupby("symbol")],
        ignore_index=True,
    )
    return targeted.reset_index(drop=True)


def save_features(features: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build hourly crypto risk-monitoring features from OHLCV data."
    )
    parser.add_argument("--input", type=Path, default=SAMPLE_DATA_PATH)
    parser.add_argument("--output", type=Path, default=PROCESSED_FEATURES_PATH)
    args = parser.parse_args()

    raw = load_raw_ohlcv(args.input)
    features = build_features(raw)
    save_features(features, args.output)
    print(f"Saved {len(features):,} rows to {args.output}")


if __name__ == "__main__":
    main()
