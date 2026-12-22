def test_package_importable():
    import p01_sim
    assert p01_sim.__all__ is not None