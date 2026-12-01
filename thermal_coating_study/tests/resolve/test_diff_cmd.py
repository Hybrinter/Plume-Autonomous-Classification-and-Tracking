"""Tests of the ``diff`` command: stale resolved graphs, run variants, the written report."""

import argparse
import hashlib
import json
from pathlib import Path

import pytest
from tcs.report.tables import SummaryRow, summary_path, write_summary
from tcs.resolve.diff_cmd import Side, cmd_diff, diff_report, read_side, report_path

ROOT = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    """SHA-256 as the tool computes it."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _graph_file(folder: Path, name: str, mass: float) -> Path:
    """A tiny graph file."""
    path = folder / f"{name}.json"
    data = {"name": name, "nodes": [{"id": "box", "mass": [{"what": "body", "mass_kg": mass}]}]}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _resolved(run_dir: Path, side: Side, env_file: Path, c_j_per_k: float) -> None:
    """Write one resolved graph that matches the side and the environment file."""
    data = {
        "graph": {"name": side.name, "sha256": side.sha256},
        "environment": {"name": env_file.stem, "sha256": _sha(env_file)},
        "nodes": [{"id": "box", "kind": "diffusion", "c_j_per_k": c_j_per_k}],
    }
    path = run_dir / env_file.stem / "resolved" / "operating.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _summary(run_dir: Path, t_max: float, quick: bool | None) -> None:
    """Write summary.csv (and run.json when quick is given)."""
    row = SummaryRow(
        "env1", "bol", "hot", "az93", "box", t_max, "beta+0", 0.0, "beta+0",
        None, None, None, None, None, None, None, None, None,
    )  # fmt: skip
    write_summary(summary_path(run_dir), [row])
    if quick is not None:
        (run_dir / "run.json").write_text(json.dumps({"quick": quick}), encoding="utf-8")


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Side, Side, Path, Path]:
    """Two graph files, an environment folder with one file, an empty runs folder."""
    a = read_side(_graph_file(tmp_path, "parent", 1.0))
    b = read_side(_graph_file(tmp_path, "child", 2.0))
    env_dir = tmp_path / "environments"
    env_dir.mkdir()
    (env_dir / "env1.json").write_text('{"name": "env1"}', encoding="utf-8")
    return a, b, tmp_path / "runs", env_dir


class FakeCheck:
    """Writes fresh resolved graphs for one side and returns a fixed code."""

    def __init__(self, out_root: Path, env_file: Path, code: int) -> None:
        self.out_root, self.env_file, self.code = out_root, env_file, code
        self.calls: list[str] = []

    def check(self, graph_path: Path) -> int:
        """Record the call and write the resolved graph."""
        side = read_side(graph_path)
        self.calls.append(side.name)
        _resolved(self.out_root / side.name, side, self.env_file, 100.0)
        return self.code


def test_missing_resolved_without_runner_is_skipped(setup: tuple[Side, Side, Path, Path]) -> None:
    """No resolved graphs and no runner: the report says which comparison was skipped."""
    a, b, runs, env_dir = setup
    text = diff_report(a, b, runs, env_dir, None)
    assert "Skipped: runs/parent has no resolved graphs; run 'check parent.json' first" in text
    assert "- CHANGED `box/body`" in text
    assert "## 3. Summaries" in text and "(a: none; b: none)" in text


def test_fresh_resolved_are_compared(setup: tuple[Side, Side, Path, Path]) -> None:
    """Current resolved graphs of both sides are compared per environment and pose."""
    a, b, runs, env_dir = setup
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    _resolved(runs / "child", b, env_dir / "env1.json", 200.0)
    text = diff_report(a, b, runs, env_dir, None)
    assert "Compared (environment / pose): env1 / operating." in text
    assert "## 3. Resolved graph env1 / operating" in text
    assert "`c_j_per_k`: 100 J/K -> 200 J/K  (+100 J/K, +100.0 %)" in text


def test_stale_side_runs_check(setup: tuple[Side, Side, Path, Path]) -> None:
    """A resolved graph of another graph version triggers check; an ERROR is noted."""
    a, b, runs, env_dir = setup
    old = Side(b.path, b.name, "0" * 64, b.data)
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    _resolved(runs / "child", old, env_dir / "env1.json", 100.0)
    runner = FakeCheck(runs, env_dir / "env1.json", 1)
    text = diff_report(a, b, runs, env_dir, runner)
    assert runner.calls == ["child"]
    assert "'check child.json' found an ERROR" in text and "are compared" in text
    assert "nodes: no change" in text


def test_stale_environment_without_runner(setup: tuple[Side, Side, Path, Path]) -> None:
    """An environment file changed after check makes the side stale."""
    a, b, runs, env_dir = setup
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    _resolved(runs / "child", b, env_dir / "env1.json", 100.0)
    (env_dir / "env1.json").write_text('{"name": "env1", "x": 1}', encoding="utf-8")
    text = diff_report(a, b, runs, env_dir, None)
    assert "was made from another version of env1.json" in text


def test_summary_variant_and_quick_note(setup: tuple[Side, Side, Path, Path]) -> None:
    """The first variant on both sides is used; a quick flag that differs is stated."""
    a, b, runs, env_dir = setup
    _summary(runs / "parent", 40.0, False)
    _summary(runs / "parent__steady", 40.0, False)
    _summary(runs / "child__steady", 45.0, True)
    text = diff_report(a, b, runs, env_dir, None)
    assert "a: runs/parent__steady (quick: no)." in text
    assert "b: runs/child__steady (quick: yes)." in text
    assert "One run is a quick run and the other is not" in text
    assert "`t_max_c`: 40.000 C at beta+0 -> 45.000 C at beta+0  (+5.000 K)" in text


def test_run_json_as_run_writes_it(setup: tuple[Side, Side, Path, Path]) -> None:
    """quick and graph.sha256 are read from run.json in the layout run writes."""
    a, b, runs, env_dir = setup
    _summary(runs / "parent", 40.0, None)
    _summary(runs / "child", 41.0, None)
    for side, sha, quick in ((a, a.sha256, True), (b, "0" * 64, True)):
        data = {"schema": "tcs-run/1", "graph": {"name": side.name, "file": side.path.name,
                "sha256": sha}, "quick": quick}  # fmt: skip
        (runs / side.name / "run.json").write_text(json.dumps(data), encoding="utf-8")
    text = diff_report(a, b, runs, env_dir, None)
    assert "a: runs/parent (quick: yes)." in text
    assert "b: runs/child (quick: yes), made from an earlier version of child.json." in text
    assert "One run is a quick run" not in text


def test_cmd_diff_writes_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command prints the report and writes runs/<b>/diff_against_<a>.md, same bytes
    twice."""
    a_path = _graph_file(tmp_path, "parent", 1.0)
    b_path = _graph_file(tmp_path, "child", 1.5)
    runs = tmp_path / "runs"
    for path in (a_path, b_path):
        side = read_side(path)
        for env_file in sorted((ROOT / "environments").glob("*.json")):
            _resolved(runs / side.name, side, env_file, 100.0)
    args = argparse.Namespace(
        graph_a=str(a_path), graph_b=str(b_path), study=None, out=str(runs), workers=1,
        no_cache=False,
    )  # fmt: skip
    assert cmd_diff(args) == 0
    out = report_path(runs, read_side(a_path), read_side(b_path))
    assert out == runs / "child" / "diff_against_parent.md"
    first = out.read_bytes()
    assert first.isascii() and b"\r\n" not in first
    assert "running check" not in capsys.readouterr().out
    assert cmd_diff(args) == 0
    assert out.read_bytes() == first


def test_cmd_diff_bad_file(tmp_path: Path) -> None:
    """An unreadable graph file gives exit code 1."""
    args = argparse.Namespace(
        graph_a=str(tmp_path / "none.json"), graph_b=str(tmp_path / "none.json"), study=None,
        out=str(tmp_path), workers=1, no_cache=False,
    )  # fmt: skip
    assert cmd_diff(args) == 1
