"""
Smoke test: verify that the lafed package imports cleanly and that the
expected top-level functions exist.
"""

import pytest


def test_package_imports():
    import lafed
    assert hasattr(lafed, "__version__")


def test_feature_modules_expose_extractors():
    from lafed.features import base, stylometric, proxy
    assert callable(getattr(base, "extract_features", None))
    assert callable(getattr(stylometric, "extract_v7_features", None))
    assert callable(getattr(proxy, "extract_v8_features", None))


def test_pipeline_helpers_importable():
    from lafed.features.pipeline import compute_all_features, align_features_with_original
    assert callable(compute_all_features)
    assert callable(align_features_with_original)


def test_extractors_run_on_minimal_input():
    """Make sure the extractors don't crash on a tiny synthetic snippet."""
    from lafed.features import base, stylometric, proxy

    code = "def add(a, b):\n    return a + b\n"
    feats_base = base.extract_features(code, "Python")
    feats_stylo = stylometric.extract_v7_features(code)
    feats_proxy = proxy.extract_v8_features(code)

    assert isinstance(feats_base, dict) and len(feats_base) > 0
    assert isinstance(feats_stylo, dict) and len(feats_stylo) > 0
    assert isinstance(feats_proxy, dict) and len(feats_proxy) > 0
