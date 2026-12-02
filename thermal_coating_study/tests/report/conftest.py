"""Shared fixtures for the page tests: configs with a reduced trace."""

import dataclasses

import pytest
from tcs.settings import Configs


@pytest.fixture(scope="session")
def reduced_configs(configs: Configs) -> Configs:
    """The installed configs with few rays, map directions and sample points."""
    geometry = dataclasses.replace(
        configs.geometry,
        rays_per_surface=2000,
        visibility_directions=200,
        visibility_points_per_surface=36,
    )
    return dataclasses.replace(configs, geometry=geometry)
