from src.features.build import build_features, save_features
from src.models.train import chronological_split, clean_training_frame, train_all


def test_chronological_split_preserves_time_order(hourly_ohlcv_factory):
    features = clean_training_frame(build_features(hourly_ohlcv_factory(hours=950)))
    splits = chronological_split(features)

    assert splits.train["timestamp"].max() <= splits.validation["timestamp"].min()
    assert splits.validation["timestamp"].max() <= splits.test["timestamp"].min()


def test_train_all_writes_model_package(tmp_path, hourly_ohlcv_factory):
    features_path = tmp_path / "features.parquet"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    features = build_features(hourly_ohlcv_factory(hours=950))
    save_features(features, features_path)

    metrics = train_all(features_path, models_dir, reports_dir)

    assert (models_dir / "config.json").exists()
    assert (models_dir / "volatility_regime_model.joblib").exists()
    assert (models_dir / "spike_risk_model.joblib").exists()
    assert (reports_dir / "metrics.json").exists()
    assert (reports_dir / "model_report.md").exists()
    assert "selected_model" in (models_dir / "config.json").read_text(encoding="utf-8")
    assert metrics["splits"]["train_rows"] > 0


def test_generated_reports_do_not_leak_local_project_paths(
    tmp_path, hourly_ohlcv_factory
):
    features_path = tmp_path / "features.parquet"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    save_features(build_features(hourly_ohlcv_factory(hours=950)), features_path)

    train_all(features_path, models_dir, reports_dir)

    report_text = (reports_dir / "model_report.md").read_text(encoding="utf-8")
    metrics_text = (reports_dir / "metrics.json").read_text(encoding="utf-8")
    assert "/home/snikmas" not in report_text
    assert "/home/snikmas" not in metrics_text
