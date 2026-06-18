import json
from pathlib import Path

import joblib
import pandas as pd

from src.data.schema import FEATURE_COLUMNS
from src.paths import MODELS_DIR


def load_model_bundle(models_dir: Path = MODELS_DIR) -> dict:
    config_path = models_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing model config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    targets = {}
    for target, target_config in config["targets"].items():
        model_path = models_dir / target_config["model_file"]
        targets[target] = {
            "model": joblib.load(model_path),
            "threshold": target_config["threshold"],
            "display_name": target_config["display_name"],
            "selected_model": target_config.get("selected_model", "unknown"),
        }
    return {"feature_columns": config["feature_columns"], "targets": targets}


def _add_risk_status(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return scored
    scored["risk_score"] = scored[
        ["target_volatility_regime_probability", "target_spike_risk_probability"]
    ].max(axis=1)
    scored["risk_status"] = pd.cut(
        scored["risk_score"],
        bins=[-0.01, 0.35, 0.65, 1.0],
        labels=["normal", "warning", "high risk"],
    ).astype(str)
    return scored.sort_values(["symbol", "timestamp"])


def score_frame(features: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    scoreable = features.dropna(subset=FEATURE_COLUMNS).sort_values(["symbol", "timestamp"])
    rows = []
    for _, row in scoreable.iterrows():
        model_input = pd.DataFrame([row[FEATURE_COLUMNS].astype(float).to_dict()])
        result = {
            "symbol": row["symbol"],
            "timestamp": int(row["timestamp"]),
            "close": float(row["close"]),
            "return_24h": float(row["return_24h"]),
            "volatility_24h": float(row["volatility_24h"]),
            "volume_ratio": float(row["volume_ratio"]),
            "distance_ma_50": float(row["distance_ma_50"]),
        }
        for target, target_bundle in bundle["targets"].items():
            probability = float(target_bundle["model"].predict_proba(model_input)[0, 1])
            threshold = float(target_bundle["threshold"])
            result[f"{target}_probability"] = probability
            result[f"{target}_warning"] = probability >= threshold
        rows.append(result)
    return _add_risk_status(pd.DataFrame(rows))


def score_latest(features: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    scored = score_frame(features, bundle)
    if scored.empty:
        return scored
    return scored.groupby("symbol").tail(1).sort_values("risk_score", ascending=False)
