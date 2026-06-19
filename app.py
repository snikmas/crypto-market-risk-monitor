from pathlib import Path

import pandas as pd
import streamlit as st

from src.features.build import build_features, load_raw_ohlcv
from src.models.predict import load_model_bundle, score_frame
from src.paths import MODELS_DIR, PROCESSED_FEATURES_PATH, SAMPLE_DATA_PATH


st.set_page_config(page_title="Crypto Market Risk Monitor", layout="wide")


@st.cache_data
def load_features() -> pd.DataFrame:
    if PROCESSED_FEATURES_PATH.exists():
        return pd.read_parquet(PROCESSED_FEATURES_PATH)
    raw = load_raw_ohlcv(SAMPLE_DATA_PATH)
    return build_features(raw)


def show_setup_block() -> None:
    st.title("Crypto Market Risk Monitor")
    st.info("The app is installed, but the local data/model artifacts are not ready yet.")
    st.code(
        "\n".join(
            [
                "python -m src.data.fetch_binance",
                "python -m src.features.build",
                "python -m src.models.train",
                "streamlit run app.py",
            ]
        ),
        language="bash",
    )
    st.caption("The dashboard uses free Binance public hourly candles and does not require API credentials.")


def status_color(status: str) -> str:
    return {
        "normal": "background-color: #e8f5e9",
        "warning": "background-color: #fff8e1",
        "high risk": "background-color: #ffebee",
    }.get(status, "")


def main() -> None:
    try:
        features = load_features()
        bundle = load_model_bundle(MODELS_DIR)
        history = score_frame(features, bundle)
        scores = (
            history.groupby("symbol").tail(1).sort_values("risk_score", ascending=False)
            if not history.empty
            else history
        )
    except Exception as exc:
        show_setup_block()
        st.error(str(exc))
        return

    st.title("Crypto Market Risk Monitor")
    st.caption("Multi-asset hourly crypto risk monitor. This is an ML demo, not financial advice or an automated trading system.")

    if scores.empty:
        st.warning("No scoreable rows found after feature cleanup.")
        return

    latest_ts = pd.to_datetime(scores["timestamp"].max(), unit="s", utc=True)
    current = scores.iloc[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Latest snapshot", latest_ts.strftime("%Y-%m-%d %H:%M UTC"))
    col2.metric("Top risk asset", current["symbol"])
    col3.metric("Risk score", f"{current['risk_score']:.1%}")

    st.subheader("Current Market Risk")
    display_columns = [
        "symbol",
        "risk_status",
        "risk_score",
        "target_spike_risk_probability",
        "target_volatility_regime_probability",
        "return_24h",
        "volume_ratio",
        "distance_ma_50",
    ]
    st.dataframe(
        scores[display_columns]
        .style.format(
            {
                "risk_score": "{:.2%}",
                "target_spike_risk_probability": "{:.2%}",
                "target_volatility_regime_probability": "{:.2%}",
                "return_24h": "{:.2%}",
                "volume_ratio": "{:.2f}x",
                "distance_ma_50": "{:.2%}",
            }
        )
        .map(status_color, subset=["risk_status"]),
        width="stretch",
    )

    selected_symbol = st.selectbox("Coin", scores["symbol"].tolist())
    coin_features = features[features["symbol"] == selected_symbol].sort_values("timestamp").tail(24 * 30).copy()
    coin_history = history[history["symbol"] == selected_symbol].sort_values("timestamp").tail(24 * 30).copy()
    coin_features["datetime"] = pd.to_datetime(coin_features["timestamp"], unit="s", utc=True)
    coin_history["datetime"] = pd.to_datetime(coin_history["timestamp"], unit="s", utc=True)

    st.subheader(f"{selected_symbol} Price and Risk Drivers")
    price_col, feature_col = st.columns([2, 1])
    price_col.line_chart(coin_features.set_index("datetime")["close"])
    latest = scores[scores["symbol"] == selected_symbol].iloc[0]
    feature_col.metric("Spike-risk probability", f"{latest['target_spike_risk_probability']:.1%}")
    feature_col.metric("Volatility probability", f"{latest['target_volatility_regime_probability']:.1%}")
    feature_col.metric("24h return", f"{latest['return_24h']:.2%}")
    feature_col.metric("Volume ratio", f"{latest['volume_ratio']:.2f}x")
    feature_col.metric("Distance from MA50", f"{latest['distance_ma_50']:.2%}")

    st.subheader("Historical Warnings")
    st.line_chart(coin_history.set_index("datetime")["risk_score"])
    recent_warnings = coin_history[coin_history["risk_status"].isin(["warning", "high risk"])].tail(10)
    st.dataframe(
        recent_warnings[["datetime", "risk_status", "risk_score", "target_spike_risk_probability"]],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Selected Models")
    model_rows = []
    for target, target_bundle in bundle["targets"].items():
        model_rows.append(
            {
                "target": target.replace("target_", "").replace("_", " "),
                "selected_model": target_bundle["selected_model"],
                "threshold": target_bundle["threshold"],
            }
        )
    st.dataframe(pd.DataFrame(model_rows), width="stretch", hide_index=True)

    st.subheader("Interpretation")
    st.write(
        "A warning means recent technical features look similar to historical periods that were followed by high "
        "volatility or unusually large next-hour moves. The threshold is constrained so the monitor does not warn all the time."
    )


if __name__ == "__main__":
    main()
