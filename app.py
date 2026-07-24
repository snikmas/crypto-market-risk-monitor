import pandas as pd
import streamlit as st

from src.dashboard import (
    load_metrics,
    risk_table_csv,
    snapshot_metadata,
    warning_context,
)
from src.features.build import build_features, load_raw_ohlcv
from src.models.predict import load_model_bundle, score_frame
from src.paths import MODELS_DIR, PROCESSED_FEATURES_PATH, REPORTS_DIR, SAMPLE_DATA_PATH

st.set_page_config(
    page_title="Crypto Market Risk Monitor",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_features() -> pd.DataFrame:
    if PROCESSED_FEATURES_PATH.exists():
        return pd.read_parquet(PROCESSED_FEATURES_PATH)
    return build_features(load_raw_ohlcv(SAMPLE_DATA_PATH))


def show_setup_block() -> None:
    st.title("Crypto Market Risk Monitor")
    st.error("The bundled demo artifacts are unavailable.")
    st.write(
        "Restore the tracked `models/` files, or rebuild the complete local pipeline:"
    )
    st.code(
        """python -m src.features.build
python -m src.models.train
streamlit run app.py""",
        language="bash",
    )


def status_color(status: str) -> str:
    return {
        "normal": "background-color: #e8f5e9; color: #1b5e20",
        "warning": "background-color: #fff3cd; color: #664d03",
        "high risk": "background-color: #f8d7da; color: #842029",
    }.get(status, "")


def metric_value(metrics: dict, target: str, key: str) -> str:
    value = metrics.get("targets", {}).get(target, {}).get("test", {}).get(key)
    return "Unavailable" if value is None else f"{float(value):.3f}"


def main() -> None:
    try:
        features = load_features()
        metadata = snapshot_metadata(features)
        bundle = load_model_bundle(MODELS_DIR)
        history = score_frame(features, bundle)
        scores = (
            history.groupby("symbol").tail(1).sort_values("risk_score", ascending=False)
            if not history.empty
            else history
        )
    except Exception as exc:  # noqa: BLE001 - UI boundary must show recoverable setup state
        show_setup_block()
        st.exception(exc)
        return

    st.title("Crypto Market Risk Monitor")
    st.write(
        "A reproducible ML dashboard that compares historical crypto market conditions "
        "and highlights elevated next-hour volatility or spike risk."
    )
    st.info(
        f"**Historical demo snapshot** · {metadata.date_range} · "
        f"{metadata.row_count:,} hourly candles · {len(metadata.symbols)} assets. "
        "These are archived observations, not live market signals."
    )
    st.caption(
        "Educational portfolio demonstration only—not financial advice, a trading signal, "
        "or an automated execution system."
    )

    if scores.empty:
        st.warning("No scoreable rows remain after feature cleanup.")
        return

    latest_ts = pd.to_datetime(scores["timestamp"].max(), unit="s", utc=True)
    current = scores.iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Snapshot date", latest_ts.strftime("%Y-%m-%d"))
    col2.metric("Highest-risk asset", current["symbol"])
    col3.metric("Historical risk score", f"{current['risk_score']:.1%}")
    col4.metric("Status", str(current["risk_status"]).title())

    st.subheader("Risk snapshot")
    st.caption(
        "Normal: below 35% · Warning: 35–65% · High risk: above 65%. "
        "The combined score is the larger of the two model probabilities."
    )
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
    display = scores[display_columns].rename(
        columns={
            "symbol": "Asset",
            "risk_status": "Status",
            "risk_score": "Combined risk",
            "target_spike_risk_probability": "Spike risk",
            "target_volatility_regime_probability": "Volatility risk",
            "return_24h": "24h return",
            "volume_ratio": "Relative volume",
            "distance_ma_50": "Distance from MA50",
        }
    )
    st.dataframe(
        display.style.format(
            {
                "Combined risk": "{:.2%}",
                "Spike risk": "{:.2%}",
                "Volatility risk": "{:.2%}",
                "24h return": "{:.2%}",
                "Relative volume": "{:.2f}x",
                "Distance from MA50": "{:.2%}",
            }
        ).map(status_color, subset=["Status"]),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download risk snapshot (CSV)",
        data=risk_table_csv(scores),
        file_name="historical_crypto_risk_snapshot.csv",
        mime="text/csv",
    )

    selected_symbol = st.selectbox("Explore an asset", scores["symbol"].tolist())
    coin_features = (
        features[features["symbol"] == selected_symbol]
        .sort_values("timestamp")
        .tail(24 * 30)
        .copy()
    )
    coin_history = (
        history[history["symbol"] == selected_symbol]
        .sort_values("timestamp")
        .tail(24 * 30)
        .copy()
    )
    coin_features["datetime"] = pd.to_datetime(
        coin_features["timestamp"], unit="s", utc=True
    )
    coin_history["datetime"] = pd.to_datetime(
        coin_history["timestamp"], unit="s", utc=True
    )

    st.subheader(f"{selected_symbol} historical view")
    price_col, feature_col = st.columns([2, 1])
    price_col.line_chart(
        coin_features.set_index("datetime")["close"],
        x_label="UTC",
        y_label="Close price",
    )
    latest = scores[scores["symbol"] == selected_symbol].iloc[0]
    feature_col.metric(
        "Spike-risk probability",
        f"{latest['target_spike_risk_probability']:.1%}",
    )
    feature_col.metric(
        "Volatility probability",
        f"{latest['target_volatility_regime_probability']:.1%}",
    )
    feature_col.metric("24h return", f"{latest['return_24h']:.2%}")
    feature_col.metric("Volume ratio", f"{latest['volume_ratio']:.2f}x")

    st.subheader("Why does this snapshot look this way?")
    st.caption(
        "These plain-language observations provide context for the selected row; "
        "they are not causal feature-attribution claims."
    )
    for explanation in warning_context(latest):
        st.markdown(f"- {explanation}")

    st.subheader("Historical warning timeline")
    st.line_chart(
        coin_history.set_index("datetime")["risk_score"],
        x_label="UTC",
        y_label="Risk score",
    )
    recent_warnings = coin_history[
        coin_history["risk_status"].isin(["warning", "high risk"])
    ].tail(10)
    if recent_warnings.empty:
        st.success("No warnings occurred in the displayed 30-day window.")
    else:
        st.dataframe(
            recent_warnings[
                [
                    "datetime",
                    "risk_status",
                    "risk_score",
                    "target_spike_risk_probability",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    metrics = load_metrics(REPORTS_DIR / "metrics.json")
    with st.expander("Model quality and limitations"):
        st.write(
            "Precision answers “how many warnings were correct?” Recall answers "
            "“how many historical risk events were caught?” Neither metric proves "
            "trading profitability."
        )
        metric_rows = []
        for target, target_bundle in bundle["targets"].items():
            metric_rows.append(
                {
                    "target": target.replace("target_", "").replace("_", " "),
                    "selected model": target_bundle["selected_model"],
                    "threshold": target_bundle["threshold"],
                    "test precision": metric_value(metrics, target, "precision"),
                    "test recall": metric_value(metrics, target, "recall"),
                    "test F1": metric_value(metrics, target, "f1"),
                }
            )
        st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)
        st.warning(
            "Warnings are noisy, some risk events are missed, and the model uses "
            "only one year of OHLCV data with a single chronological split."
        )

    st.divider()
    st.caption(
        "Pipeline: Binance public archive → validated OHLCV → time-series features → "
        "chronological evaluation → saved classifiers → Streamlit dashboard."
    )


if __name__ == "__main__":
    main()
