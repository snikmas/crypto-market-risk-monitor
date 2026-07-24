import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.data.schema import DEFAULT_SYMBOLS, RAW_COLUMNS
from src.paths import SAMPLE_DATA_PATH

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def month_range(start: str, end: str) -> list[str]:
    months = pd.period_range(start=start, end=end, freq="M")
    return [str(month) for month in months]


def fetch_month(symbol: str, interval: str, month: str) -> pd.DataFrame:
    url = f"{BASE_URL}/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_name = archive.namelist()[0]
        with archive.open(csv_name) as csv_file:
            raw = pd.read_csv(csv_file, header=None, names=KLINE_COLUMNS)
    normalized = pd.DataFrame(
        {
            "symbol": symbol,
            "timestamp": (raw["open_time"].astype("int64") // 1000).astype("int64"),
            "open": raw["open"].astype(float),
            "high": raw["high"].astype(float),
            "low": raw["low"].astype(float),
            "close": raw["close"].astype(float),
            "volume": raw["volume"].astype(float),
        }
    )
    return normalized[RAW_COLUMNS]


def fetch_archive(
    symbols: list[str], interval: str, start: str, end: str, output: Path
) -> pd.DataFrame:
    frames = []
    for symbol in symbols:
        for month in month_range(start, end):
            print(f"Downloading {symbol} {interval} {month}")
            frames.append(fetch_month(symbol, interval, month))
    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["symbol", "timestamp"]).drop_duplicates(
        ["symbol", "timestamp"]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(output, index=False)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download free Binance public kline data."
    )
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--start", default="2024-01")
    parser.add_argument("--end", default="2024-12")
    parser.add_argument("--output", type=Path, default=SAMPLE_DATA_PATH)
    args = parser.parse_args()

    data = fetch_archive(args.symbols, args.interval, args.start, args.end, args.output)
    print(f"Saved {len(data):,} rows to {args.output}")


if __name__ == "__main__":
    main()
