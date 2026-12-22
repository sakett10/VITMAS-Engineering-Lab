def test_package_importable():
    import p04_env
    assert p04_env.__all__ is not None