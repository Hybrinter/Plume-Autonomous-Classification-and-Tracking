"""Tests of tcs.cases.state: state files and rule I1."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from tcs.cases.assemble import EnvSetup
from tcs.cases.state import (
    StateFile,
    check_state_start,
    read_state,
    start_vector,
    state_json,
    state_path,
    write_state,
)
from tcs.inputs.env_schema import Case, Environment, Start, StartKind
from tcs.types import Severity


def _state(graph: str, nodes: dict[str, float], coatings: list[str]) -> StateFile:
    """A state file of the chain."""
    return StateFile(graph, "0" * 64, "bench", "bol", "tr", "run", "end of the run",
                     {c: dict(nodes) for c in coatings})  # fmt: skip


def test_round_trip_and_layout(tmp_path: Path) -> None:
    """Write and read back; fixed key order; same content gives the same bytes."""
    state = _state("chain", {"a": 12.3456789, "b": -0.0}, ["x"])
    path = state_path(tmp_path, "tr", "run")
    write_state(path, state)
    assert path == tmp_path / "states" / "tr__run.json"
    back = read_state(path)
    assert back.temps_c["x"]["a"] == 12.345679 and back.at == "end of the run"
    text = path.read_text("utf-8")
    assert text == state_json(state) and text.index('"schema"') < text.index('"temps_c"')


def _setup_case(setup: EnvSetup, start: Start) -> tuple[Environment, Case]:
    """The transient of the chain with another start."""
    case = replace(setup.env.cases[2], start=start)
    return replace(setup.env, cases=(*setup.env.cases[:2], case)), case


def test_rule_i1(tmp_path: Path, chain_setup: EnvSetup) -> None:
    """Missing file, missing node, missing coating, another graph."""
    coatings = [c.id for c in chain_setup.study.coatings]
    nodes = ("a", "b")
    path = tmp_path / "s.json"
    start = Start(StartKind.STATE_FILE, None, str(path), None)
    env, case = _setup_case(chain_setup, start)
    found, state = check_state_start(env, case, "chain", chain_setup.study, nodes, tmp_path)
    assert [f.rule for f in found] == ["I1"] and state is None
    write_state(path, _state("chain", {"a": 1.0}, coatings))
    found, state = check_state_start(env, case, "chain", chain_setup.study, nodes, tmp_path)
    assert {f.severity for f in found} == {Severity.ERROR} and state is None
    write_state(path, _state("other", {"a": 1.0, "b": 2.0, "tray": 3.0}, coatings[:1]))
    found, _ = check_state_start(env, case, "chain", chain_setup.study, nodes, tmp_path)
    severities = sorted(f.severity.value for f in found)
    assert severities.count("ERROR") == len(coatings) - 1 and "WARN" in severities
    default = Start(StartKind.STATE_FILE, None, str(path), 280.0)
    write_state(path, _state("chain", {"a": 1.0}, coatings))
    env, case = _setup_case(chain_setup, default)
    found, state = check_state_start(env, case, "chain", chain_setup.study, nodes, tmp_path)
    assert found == [] and state is not None
    vec = start_vector(state, coatings[0], ("a", "b", "sink"), default, 300.0)
    assert np.allclose(vec, [274.15, 280.0, 280.0])
