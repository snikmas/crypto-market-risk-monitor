from pathlib import Path

import pandas as pd
import pytest

from src.dashboard import (
    load_metrics,
    risk_table_csv,
    snapshot_metadata,
    warning_context,
)


def test_snapshot_metadata_describes_bundled_period():
    frame = pd.DataFrame(
        {
            "symbol": ["BTCUSDT", "ETHUSDT"],
            "timestamp": [1704067200, 1735686000],
        }
    )

    metadata = snapshot_metadata(frame)

    assert metadata.date_range == "2024-01-01 to 2024-12-31"
    assert metadata.row_count == 2
    assert metadata.symbols == ("BTCUSDT", "ETHUSDT")


def test_snapshot_metadata_rejects_invalid_input():
    with pytest.raises(ValueError, match="missing columns"):
        snapshot_metadata(pd.DataFrame({"symbol": ["BTCUSDT"]}))

    with pytest.raises(ValueError, match="no rows"):
        snapshot_metadata(pd.DataFrame(columns=["symbol", "timestamp"]))


def test_warning_context_is_plain_language_and_non_causal():
    row = pd.Series(
        {
            "volume_ratio": 1.8,
            "return_24h": -0.06,
            "distance_ma_50": -0.04,
            "volatility_24h": 0.02,
        }
    )

    context = warning_context(row)

    assert len(context) == 4
    assert "1.8x" in context[0]
    assert "down 6.0%" in context[1]
    assert "below" in context[2]
    assert "2.00%" in context[3]


def test_risk_table_csv_has_stable_columns():
    scores = pd.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "timestamp": [1735686000],
            "risk_status": ["normal"],
            "risk_score": [0.3],
            "target_spike_risk_probability": [0.2],
            "target_volatility_regime_probability": [0.3],
            "return_24h": [0.01],
            "volume_ratio": [1.1],
            "distance_ma_50": [0.02],
        }
    )

    output = risk_table_csv(scores).decode("utf-8")

    assert output.startswith("symbol,timestamp,risk_status,risk_score")
    assert "BTCUSDT,2024-12-31 23:00:00+00:00,normal" in output


def test_load_metrics_handles_missing_and_invalid_files(tmp_path: Path):
    assert load_metrics(tmp_path / "missing.json") == {}
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{", encoding="utf-8")
    assert load_metrics(invalid) == {}

    valid = tmp_path / "valid.json"
    valid.write_text('{"targets": {}}', encoding="utf-8")
    assert load_metrics(valid) == {"targets": {}}
