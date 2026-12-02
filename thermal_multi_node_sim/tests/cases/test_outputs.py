"""Tests of tcs.cases.outputs: case files per kind, peaks rows, input copies and
findings.md."""

import json
from pathlib import Path
from typing import Any

import pytest
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.outputs import (
    InputFiles,
    copy_inputs,
    findings_md,
    peak_rows,
    write_case_files,
)
from tcs.cases.solve_case import CaseSolution, Failed, TransientSolution, solve_case
from tcs.inputs.case_schema import resolve_cases
from tcs.inputs.load import cases_from_text
from tcs.inputs.load_config import CONFIG_FILES, DEFAULT_CONFIG_DIR
from tcs.report.tables import read_history
from tcs.settings import Configs
from tcs.types import Finding, Severity

PLACE: dict[str, Any] = {"environment": "bench", "pose": "p", "attitude": "XVV_POS"}
ORBIT: dict[str, Any] = {**PLACE, "id": "o", "kind": "orbit", "beta_deg": 0.0,
                         "flux": "bench_low", "schedule": "win", "life": "bol"}  # fmt: skip
GRAPH = ("chain", "0" * 64)


def _solve(setup: EnvSetup, configs: Configs, *entries: dict[str, Any]) -> dict[str, CaseSolution]:
    """Solve the cases in file order."""
    items = [{"title": e["id"], **e} for e in entries]
    loaded = cases_from_text(json.dumps({"schema": "tcs-cases/1", "name": "t", "cases": items}),
                             "t.json")  # fmt: skip
    assert loaded.value is not None, loaded.findings
    asm = Assembler(setup, ViewStore())
    out: dict[str, CaseSolution] = {}
    for case in resolve_cases(loaded.value):
        out[case.id] = solve_case(asm, case, configs, out, None)
    return out


def _names(folder: Path) -> set[str]:
    """File names in a folder."""
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def test_case_files_per_kind(tray_setup: EnvSetup, configs: Configs, tmp_path: Path) -> None:
    """Orbit: history and state; transient: peaks and state, history on request; bound
    and failed: nothing."""
    sols = _solve(
        tray_setup, configs, ORBIT,
        {**PLACE, "id": "cold", "kind": "bound_cold", "mode": "off"},
        {"id": "d", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "duration_h": 2.0},
        {"id": "h", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "duration_orbits": 1, "history": True},
    )  # fmt: skip
    sols["f"] = Failed(sols["o"].case, "boom", None)
    for sol in sols.values():
        write_case_files(tmp_path, sol, GRAPH)
    cases = tmp_path / "cases"
    assert _names(cases / "o") == {"history.csv", "state.json"}
    assert _names(cases / "d") == {"peaks.csv", "state.json"}
    assert _names(cases / "h") == {"peaks.csv", "state.json", "history.csv"}
    assert not (cases / "cold").exists() and not (cases / "f").exists()
    hist = read_history(cases / "o" / "history.csv")
    assert hist.nodes == ("a", "b", "tray")
    assert hist.rows[0].t_s == 0.0 and hist.rows[0].sunlit and hist.rows[0].mode == "on"
    period = sols["o"].problem.plan.period_s  # type: ignore[union-attr]
    assert hist.rows[-1].t_s == pytest.approx(period)
    run_hist = read_history(cases / "h" / "history.csv")
    assert run_hist.rows[-1].t_s == pytest.approx(period)
    state = json.loads((cases / "d" / "state.json").read_text("utf-8"))
    assert state["case"] == "d" and list(state["temps_c"]) == ["a", "b", "tray"]


def test_peak_rows(tray_setup: EnvSetup, configs: Configs) -> None:
    """A set duration with a part orbit has a row for it and no distances; a settle run
    has distances and flags."""
    sols = _solve(
        tray_setup, configs, ORBIT,
        {"id": "d", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "duration_h": 2.0},
        {"id": "s", "kind": "transient", "like": "o", "start": {"end_of": "o"},
         "until_settled": {"reference": "o"}},
    )  # fmt: skip
    d, s = sols["d"], sols["s"]
    assert isinstance(d, TransientSolution) and isinstance(s, TransientSolution)
    rows = peak_rows(d)
    assert d.run.last_is_partial
    assert [r.orbit for r in rows] == [1, 1, 1, 2, 2, 2]
    assert [r.node for r in rows[:3]] == ["a", "b", "tray"]
    assert all(r.d_max_k is None and r.settled is None for r in rows)
    srows = peak_rows(s)
    assert len(srows) == 3 * s.run.orbits_run
    assert all(r.settled is True for r in srows)
    assert srows[0].d_max_k is not None and abs(srows[0].d_max_k) < 0.1


def test_copy_inputs(tmp_path: Path) -> None:
    """Inputs are copied byte for byte under fixed names."""
    src = tmp_path / "src"
    src.mkdir()
    for name in ("g.json", "s.json", "c.json", "e1.json"):
        (src / name).write_text(name, encoding="utf-8")
    files = InputFiles(src / "g.json", src / "s.json", src / "c.json",
                       (("on", src / "e1.json"),), DEFAULT_CONFIG_DIR)  # fmt: skip
    written = copy_inputs(tmp_path / "run", files)
    folder = tmp_path / "run" / "input"
    assert (folder / "graph.json").read_text("utf-8") == "g.json"
    assert (folder / "cases.json").read_text("utf-8") == "c.json"
    assert (folder / "environments" / "on.json").read_text("utf-8") == "e1.json"
    assert _names(folder / "configs") == set(CONFIG_FILES)
    for name in CONFIG_FILES:
        assert (folder / "configs" / name).read_bytes() == (DEFAULT_CONFIG_DIR / name).read_bytes()
    assert len(written) == 4 + len(CONFIG_FILES)


def test_findings_md() -> None:
    """Findings grouped ERROR, WARN, INFO; duplicates once; pipes escaped."""
    found = [
        Finding("E5", Severity.INFO, "t.json:cases[a]", "cold"),
        Finding("E2", Severity.ERROR, "t.json:cases[b]", "x | y"),
        Finding("E8", Severity.WARN, "t.json:cases[c]", "slow"),
        Finding("E2", Severity.ERROR, "t.json:cases[b]", "x | y"),
    ]
    text = findings_md("g / t", found)
    lines = text.splitlines()
    assert lines[0] == "# Findings of the cases: g / t"
    assert "1 ERROR, 1 WARN, 1 INFO." in lines
    rows = [line for line in lines if line.startswith("| E")]
    assert rows == [
        "| E2 | ERROR | t.json:cases[b] | x \\| y |",
        "| E8 | WARN | t.json:cases[c] | slow |",
        "| E5 | INFO | t.json:cases[a] | cold |",
    ]
    assert findings_md("g / t", []).endswith("No findings.\n")
