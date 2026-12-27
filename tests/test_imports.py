"""Smoke-import tests for core topobridge modules."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "topobridge.cli",
        "topobridge.adapters.stage4_velocity_adapter",
        "topobridge.io.bundle_writer",
        "topobridge.io.schema_validate",
    ],
)
def test_module_smoke_import(module_name: str) -> None:
    """Ensure core modules import cleanly without NameError or missing symbols."""
    mod = importlib.import_module(module_name)
    assert mod is not None
