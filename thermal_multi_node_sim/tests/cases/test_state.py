"""Tests of tcs.cases.state: the tcs-state/2 format, reading, rule I1 and a transient
chained through a state file."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.solve_case import OrbitSolution, TransientSolution, solve_case
from tcs.cases.state import (
    STATE_KEYS,
    StateFile,
    check_state_starts,
    read_state,
    state_json,
    state_of,
    write_state,
)
from tcs.inputs.case_schema import CaseDef, CaseFile, resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.settings import Configs
from tcs.types import Severity

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "title": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "eol"}  # fmt: skip
GRAPH = ("chain", "ab" * 32)
STATE = StateFile("chain", "ab" * 32, "bench", "o", "bol", {"a": 1.23456789, "b": -0.0000001})


def _case_file(folder: Path, *cases: dict[str, Any]) -> tuple[CaseFile, tuple[CaseDef, ...]]:
    """A case file read from text with its source in a folder; its resolved cases."""
    text = json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": list(cases)})
    loaded = cases_from_text(text, "t.json")
    assert loaded.value is not None, loaded.findings
    case_file = CaseFile(folder / "t.json", "t", "", loaded.value.cases)
    return case_file, resolve_cases(case_file)


def _from_file(path: str, stop: dict[str, Any] | None = None) -> dict[str, Any]:
    """A transient like o from a state file (one orbit unless a stop is given)."""
    return {"id": "t", "title": "t", "kind": "transient", "like": "o",
            "start": {"state_file": path, "default_c": 0.0},
            **(stop or {"duration_orbits": 1})}  # fmt: skip


def test_text_layout() -> None:
    """Keys in order, rounding to 1e-6, two-space indentation, final line end."""
    text = state_json(STATE)
    data = json.loads(text)
    assert tuple(data) == STATE_KEYS and data["schema"] == "tcs-state/2"
    assert data["temps_c"] == {"a": 1.234568, "b": 0.0}
    assert text.endswith("}\n") and '\n  "graph": "chain",' in text
    assert "-0.0" not in text


def test_round_trip(tmp_path: Path) -> None:
    """Write then read gives the same values to 1e-6."""
    path = tmp_path / "x" / "state.json"
    write_state(path, STATE)
    back = read_state(path)
    assert (back.graph, back.graph_sha256, back.environment, back.case, back.life) == (
        "chain", "ab" * 32, "bench", "o", "bol",
    )  # fmt: skip
    for node, value in STATE.temps_c.items():
        assert back.temps_c[node] == pytest.approx(value, abs=1e-6)


def test_old_and_bad_files_are_rejected(tmp_path: Path) -> None:
    """tcs-state/1, bad JSON, other schemas and bad values fail."""
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"schema": "tcs-state/1", "temps_c": {"c": {"a": 1.0}}}), "utf-8")
    with pytest.raises(ValueError, match="schema is 'tcs-state/1', not 'tcs-state/2'"):
        read_state(old)
    bad = tmp_path / "bad.json"
    bad.write_text("{", "utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_state(bad)
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema": "x"}), "utf-8")
    with pytest.raises(ValueError, match="not 'tcs-state/2'"):
        read_state(other)
    data = json.loads(state_json(STATE))
    data["temps_c"]["a"] = "warm"
    other.write_text(json.dumps(data), "utf-8")
    with pytest.raises(ValueError, match="temps_c.a"):
        read_state(other)


def test_rule_i1(tmp_path: Path) -> None:
    """Missing and old files are ERROR; another graph is WARN with its extra nodes; a file
    of this graph with extra nodes is silent; the path is relative to the case file."""
    folder = tmp_path / "cases"
    folder.mkdir()
    nodes = {"bench": ("a", "b")}
    case_file, cases = _case_file(folder, ORBIT, _from_file("s.json"))
    found, temps = check_state_starts(case_file, cases, GRAPH, nodes)
    assert [(f.rule, f.severity) for f in found] == [("I1", Severity.ERROR)]
    assert found[0].obj == "t.json:cases[t].start.state_file" and temps == {}
    (folder / "s.json").write_text(json.dumps({"schema": "tcs-state/1"}), "utf-8")
    found, _ = check_state_starts(case_file, cases, GRAPH, nodes)
    assert found[0].severity is Severity.ERROR
    assert "schema is 'tcs-state/1', not 'tcs-state/2'" in found[0].message
    same = StateFile(*GRAPH, "other_env", "x", "bol", {"a": 5.0, "tray": 7.0})
    write_state(folder / "s.json", same)
    found, temps = check_state_starts(case_file, cases, GRAPH, nodes)
    assert found == [] and temps == {"t": {"a": 5.0, "tray": 7.0}}
    write_state(folder / "s.json", StateFile("old", "cd" * 32, "bench", "x", "bol", same.temps_c))
    found, temps = check_state_starts(case_file, cases, GRAPH, nodes)
    assert [f.severity for f in found] == [Severity.WARN, Severity.WARN]
    assert "graph 'old'" in found[0].message and "['tray']" in found[1].message
    assert temps["t"]["a"] == 5.0


def test_state_of(chain_setup: EnvSetup, configs: Configs) -> None:
    """The state of an orbit is its last row over the diffusion nodes; none for a bound."""
    _, cases = _case_file(Path("."), ORBIT)
    orbit = solve_case(Assembler(chain_setup, ViewStore()), cases[0], configs, {}, None)
    assert isinstance(orbit, OrbitSolution)
    state = state_of(orbit, *GRAPH)
    assert state is not None
    assert (state.environment, state.case, state.life) == ("bench", "o", "eol")
    last = orbit.result.series.temps_k[-1]
    assert list(state.temps_c) == ["a", "b"]
    assert state.temps_c["a"] == pytest.approx(float(last[0]) - 273.15, abs=1e-12)


def test_chain_through_a_state_file_equals_end_of(
    chain_setup: EnvSetup, configs: Configs, tmp_path: Path
) -> None:
    """A transient started from the written end state of an orbit ends within 1e-6 K of
    the same transient started with end_of."""
    _, cases = _case_file(
        tmp_path,
        ORBIT,
        {"id": "e", "title": "e", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "duration_h": 2.5},
        _from_file("s.json", {"duration_h": 2.5}),
    )  # fmt: skip
    by_id = {c.id: c for c in cases}
    asm = Assembler(chain_setup, ViewStore())
    orbit = solve_case(asm, by_id["o"], configs, {}, None)
    state = state_of(orbit, *GRAPH)
    assert state is not None
    write_state(tmp_path / "s.json", state)
    temps = read_state(tmp_path / "s.json").temps_c
    via_end = solve_case(asm, by_id["e"], configs, {"o": orbit}, None)
    via_file = solve_case(asm, by_id["t"], configs, {}, temps)
    assert isinstance(via_end, TransientSolution) and isinstance(via_file, TransientSolution)
    np.testing.assert_allclose(via_file.run.final_k, via_end.run.final_k, rtol=0, atol=1e-6)
