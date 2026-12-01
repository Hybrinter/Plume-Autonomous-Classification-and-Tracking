"""Tests of tcs.cases.outputs: heat-flow points and state files of a steady point."""

import json
from dataclasses import replace
from pathlib import Path

from tcs.cases.assemble import EnvSetup
from tcs.cases.outputs import heatflow_points, write_life
from tcs.cases.runner import RunOptions, make_env_run, solve_all
from tcs.cases.work import Executor
from tcs.resolve.exchange import Life


def test_steady_heatflow_point(chain_setup: EnvSetup, tmp_path: Path) -> None:
    """--steady: the heat-flow point of the orbit case is its steady state."""
    options = RunOptions((Life.EOL,), ("orb",), True, tmp_path)
    er = make_env_run(chain_setup, options)
    with Executor(1, (chain_setup,)) as executor:
        solve_all([er], options, executor)
    ((state, point),) = heatflow_points(er, "eol")
    assert state.case.id == "orb" and point.name == "beta+0"
    write_life(er, Life.EOL, tmp_path, "f" * 64)
    data = json.loads((tmp_path / "states" / "orb__beta+0.json").read_text("utf-8"))
    assert data["at"] == "steady state" and data["coating_life"] == "eol"
    assert abs(data["temps_c"]["az93"]["a"] - 38.0) < 1e-6
    assert not (tmp_path / "tables" / "orb__beta+0_history.csv").exists()
    assert replace(state, rows=[]).rows == []
