"""Smoke test for GEPA integration.

This test verifies the import path and basic functionality of the GEPA integration.
It uses a minimal configuration to ensure the integration works end-to-end.
"""

import pytest

try:
    from gepa.adapters.default_adapter.default_adapter import DefaultAdapter

    from bespokelabs.curator.gepa_integration import run_gepa_optimization
except ImportError:
    pytest.skip("GEPA not installed", allow_module_level=True)


def test_gepa_smoke():
    """Smoke test that verifies the GEPA integration works end-to-end."""
    adapter = DefaultAdapter(model="gpt-4o-mini")
    ds = run_gepa_optimization(
        prompt_template="Tell me a fact about {topic}",
        initial_dataset_size=10,
        full_dataset_size=20,
        model="gpt-4o-mini",
        adapter=adapter,
        max_metric_calls=5,
    )
    assert len(ds) == 20
    assert "response" in ds[0] or len(ds[0]) > 0  # Check that we got some data
