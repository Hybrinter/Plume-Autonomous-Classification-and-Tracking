"""Shared fixtures for every test: the installed configuration files and the kernel choice.

The thread variables are set here because the tests import ``tcs`` directly and
``thermal.py`` (which sets them for the command line) never runs under pytest.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from collections.abc import Iterator  # noqa: E402

import pytest  # noqa: E402
from tcs import accel  # noqa: E402
from tcs.inputs.load_config import DEFAULT_CONFIG_DIR, load_configs  # noqa: E402
from tcs.settings import Configs  # noqa: E402


@pytest.fixture(scope="session")
def configs() -> Configs:
    """The settings of the installed configs/ folder, loaded without findings."""
    loaded = load_configs(DEFAULT_CONFIG_DIR)
    assert loaded.findings == ()
    assert loaded.value is not None
    return loaded.value


@pytest.fixture(params=["compiled", "numpy"])
def kernel(request: pytest.FixtureRequest) -> Iterator[str]:
    """The kernel set of the test: compiled (skipped without Numba) or the numpy fallback."""
    name: str = request.param
    if name == "compiled":
        if not accel.numba_available():
            pytest.skip(f"Numba is not available: {accel.fallback_reason()}")
        yield name
        return
    accel.set_disabled(True)
    try:
        yield name
    finally:
        accel.set_disabled(False)
