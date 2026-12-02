"""Shared fixtures for every test: the installed configuration files."""

import pytest
from tcs.inputs.load_config import DEFAULT_CONFIG_DIR, load_configs
from tcs.settings import Configs


@pytest.fixture(scope="session")
def configs() -> Configs:
    """The settings of the installed configs/ folder, loaded without findings."""
    loaded = load_configs(DEFAULT_CONFIG_DIR)
    assert loaded.findings == ()
    assert loaded.value is not None
    return loaded.value
