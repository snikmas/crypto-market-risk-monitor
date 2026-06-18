def test_app_imports():
    import app

    assert hasattr(app, "main")
