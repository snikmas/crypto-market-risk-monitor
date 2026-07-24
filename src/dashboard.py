from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class SnapshotMetadata:
    start: pd.Timestamp
    end: pd.Timestamp
    row_count: int
    symbols: tuple[str, ...]

    @property
    def date_range(self) -> str:
        return f"{self.start:%Y-%m-%d} to {self.end:%Y-%m-%d}"


def snapshot_metadata(frame: pd.DataFrame) -> SnapshotMetadata:
    required = {"symbol", "timestamp"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Snapshot is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Snapshot contains no rows.")

    timestamps = pd.to_datetime(frame["timestamp"], unit="s", utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Snapshot contains invalid timestamps.")

    symbols = tuple(sorted(frame["symbol"].dropna().astype(str).unique()))
    if not symbols:
        raise ValueError("Snapshot contains no symbols.")
    return SnapshotMetadata(
        start=timestamps.min(),
        end=timestamps.max(),
        row_count=len(frame),
        symbols=symbols,
    )


def warning_context(row: pd.Series) -> list[str]:
    """Describe observable drivers without claiming model causality."""
    details = []
    volume_ratio = float(row["volume_ratio"])
    return_24h = float(row["return_24h"])
    distance_ma_50 = float(row["distance_ma_50"])
    volatility_24h = float(row["volatility_24h"])

    if volume_ratio >= 1.5:
        details.append(f"Trading volume is {volume_ratio:.1f}x its 24-hour average.")
    elif volume_ratio <= 0.7:
        details.append(
            f"Trading volume is only {volume_ratio:.1f}x its 24-hour average."
        )
    else:
        details.append(
            f"Trading volume is near its recent average ({volume_ratio:.1f}x)."
        )

    if abs(return_24h) >= 0.05:
        direction = "up" if return_24h > 0 else "down"
        details.append(f"Price moved {direction} {abs(return_24h):.1%} over 24 hours.")
    else:
        details.append(f"The 24-hour price move is {return_24h:+.1%}.")

    if abs(distance_ma_50) >= 0.03:
        position = "above" if distance_ma_50 > 0 else "below"
        details.append(
            f"Price is {abs(distance_ma_50):.1%} {position} its 50-hour average."
        )
    else:
        details.append("Price remains close to its 50-hour moving average.")

    details.append(f"Observed 24-hour return volatility is {volatility_24h:.2%}.")
    return details


def load_metrics(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def risk_table_csv(scores: pd.DataFrame) -> bytes:
    columns = [
        "symbol",
        "timestamp",
        "risk_status",
        "risk_score",
        "target_spike_risk_probability",
        "target_volatility_regime_probability",
        "return_24h",
        "volume_ratio",
        "distance_ma_50",
    ]
    table = scores.loc[:, columns].copy()
    table["timestamp"] = pd.to_datetime(table["timestamp"], unit="s", utc=True)
    return table.to_csv(index=False).encode("utf-8")
