"""Shared fixtures for the page and table tests: configs with a reduced trace, a run folder."""

import dataclasses
from pathlib import Path

import pytest
from tcs.settings import Configs
from tests.report.run_folder import CASES, GRAPH, build_run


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


@pytest.fixture(scope="session")
def synthetic_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic run folder (``tests/report/run_folder.py``); do not write into it."""
    run_dir = tmp_path_factory.mktemp("runs") / GRAPH / CASES
    build_run(run_dir)
    return run_dir


@pytest.fixture(scope="session")
def synthetic_run_inputs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic run folder with the installed inputs copied in; do not write into it."""
    run_dir = tmp_path_factory.mktemp("runs_inputs") / GRAPH / CASES
    build_run(run_dir, inputs=True)
    return run_dir
