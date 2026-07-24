from pathlib import Path


def test_app_imports():
    import app

    assert hasattr(app, "main")


def test_app_labels_the_bundled_data_as_historical():
    source = Path("app.py").read_text(encoding="utf-8")

    assert "Historical demo snapshot" in source
    assert "not live market signals" in source
    assert "Download risk snapshot (CSV)" in source
