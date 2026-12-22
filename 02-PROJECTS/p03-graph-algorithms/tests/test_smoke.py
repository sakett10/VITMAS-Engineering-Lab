def test_package_importable():
    import p03_graph
    assert p03_graph.__all__ is not None