def test_package_importable():
    import p05_lv
    assert p05_lv.__all__ is not None
