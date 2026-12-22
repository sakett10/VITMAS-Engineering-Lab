def test_package_importable():
    import p02_gd
    assert p02_gd.__all__ is not None