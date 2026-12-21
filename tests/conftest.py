"""Shared pytest configuration.

Tests that need a CUDA device carry the ``cuda`` marker, so that
``pytest -m cuda`` runs the device-specific tests alone (the simulated-GPU
workflow, ``.github/workflows/gpu-sim.yml``, does that). A test guarded by
``skipif(not torch.cuda.is_available(), reason="... CUDA ...")``, the usual
guard in this suite, gets the marker here. A test that picks its device or
skips inside its body has to be marked ``@pytest.mark.cuda`` by hand.
"""
import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("cuda") is not None:
            continue
        for mark in item.iter_markers(name="skipif"):
            if "cuda" in str(mark.kwargs.get("reason", "")).lower():
                item.add_marker(pytest.mark.cuda)
                break
