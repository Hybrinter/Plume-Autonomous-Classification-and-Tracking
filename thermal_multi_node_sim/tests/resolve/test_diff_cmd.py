"""Tests of the ``diff`` command: stale resolved graphs, the check it runs, the results."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pytest
import tcs.check_cmd as check_cmd
from tcs.cases.envload import ViewStore
from tcs.check_cmd import CheckInputs, GeometryRun
from tcs.inputs.case_schema import CaseFile, CaseKind
from tcs.inputs.load import load_cases
from tcs.report.limits import Regime
from tcs.report.tables import SummaryRow, summary_path, write_summary
from tcs.resolve import diff_cmd
from tcs.resolve.diff_cmd import (
    CliCheck,
    GraphSide,
    cmd_diff,
    diff_report,
    expected_pairs,
    read_side,
    report_path,
)

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENTS = ROOT / "environments"

type Setup = tuple[GraphSide, GraphSide, Path, Path]


def _sha(path: Path) -> str:
    """SHA-256 as the tool computes it."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _graph_file(folder: Path, name: str, mass: float) -> Path:
    """A tiny graph file with two poses."""
    path = folder / f"{name}.json"
    data = {
        "name": name,
        "poses": {"operating": {}, "stowed": {}},
        "nodes": [{"id": "box", "mass": [{"what": "body", "mass_kg": mass}]}],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _resolved(
    run_dir: Path, side: GraphSide, env_file: Path, c_j_per_k: float, pose: str = "operating"
) -> None:
    """Write one resolved graph that matches the side and the environment file."""
    data = {
        "graph": {"name": side.name, "sha256": side.sha256},
        "environment": {"name": env_file.stem, "sha256": _sha(env_file)},
        "nodes": [{"id": "box", "kind": "diffusion", "c_j_per_k": c_j_per_k}],
    }
    path = run_dir / env_file.stem / "resolved" / f"{pose}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _case_file(folder: Path, env: str, pose: str) -> Path:
    """A case file ``mini.json`` with one cold bound in one environment and pose."""
    path = folder / "mini.json"
    case = {
        "id": "cold", "title": "Cold.", "kind": "bound_cold", "environment": env,
        "pose": pose, "attitude": "XVV_POS", "mode": "off",
    }  # fmt: skip
    data = {"schema": "tcs-cases/1", "name": "mini", "cases": [case]}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _cases(folder: Path, env: str = "env1", pose: str = "operating") -> CaseFile:
    """The loaded case file of ``_case_file``."""
    loaded = load_cases(_case_file(folder, env, pose))
    assert loaded.value is not None
    return loaded.value


def _row(flux: str, t_max: float) -> SummaryRow:
    """A summary row of a cold bound."""
    return SummaryRow(
        "env1", "cold", CaseKind.BOUND_COLD, Regime.SURVIVAL, flux, None, "operating",
        "XVV_POS", None, None, None, None, None, "off", "box", t_max, t_max, None, None, None,
        -40.0, 85.0, 10.0, 30.0, None, None, None, None, None, None, None, None, None, None,
    )  # fmt: skip


def _summary(run_dir: Path, rows: list[SummaryRow], graph_sha: str | None = None) -> None:
    """Write summary.csv, and run.json when a graph hash is given."""
    write_summary(summary_path(run_dir), rows)
    if graph_sha is not None:
        data = {"graph": {"sha256": graph_sha}}
        (run_dir / "run.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    """Two graph files, an environment folder with one file, an empty runs folder."""
    a = read_side(_graph_file(tmp_path, "parent", 1.0))
    b = read_side(_graph_file(tmp_path, "child", 2.0))
    env_dir = tmp_path / "environments"
    env_dir.mkdir()
    (env_dir / "env1.json").write_text('{"name": "env1", "poses": ["operating"]}', "utf-8")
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


def test_missing_resolved_without_runner_is_skipped(setup: Setup) -> None:
    """No resolved graphs and no runner: the report says which comparison was skipped."""
    a, b, runs, env_dir = setup
    text = diff_report(a, b, runs, env_dir, None, None)
    assert "Skipped: runs/parent has no resolved graphs; run 'check parent.json' first" in text
    assert "- CHANGED `box/body`" in text
    assert "## 3." not in text and "Results" not in text


def test_fresh_resolved_are_compared(setup: Setup) -> None:
    """Current resolved graphs of both sides are compared per environment and pose."""
    a, b, runs, env_dir = setup
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    _resolved(runs / "child", b, env_dir / "env1.json", 200.0)
    text = diff_report(a, b, runs, env_dir, None, None)
    assert "Compared (environment / pose): env1 / operating." in text
    assert "## 3. Resolved graph env1 / operating" in text
    assert "`c_j_per_k`: 100 J/K -> 200 J/K  (+100 J/K, +100.0 %)" in text


def test_expected_pairs_follow_check(setup: Setup, tmp_path: Path) -> None:
    """Declared poses, else every graph pose; with cases only the pairs they use."""
    a, _, _, env_dir = setup
    assert list(expected_pairs(a, env_dir, None)) == [("env1", "operating")]
    (env_dir / "env2.json").write_text('{"name": "env2"}', encoding="utf-8")
    assert list(expected_pairs(a, env_dir, None)) == [
        ("env1", "operating"),
        ("env2", "operating"),
        ("env2", "stowed"),
    ]
    cases = _cases(tmp_path, "env2", "stowed")
    assert list(expected_pairs(a, env_dir, cases)) == [("env2", "stowed")]


def test_missing_pose_makes_side_stale(setup: Setup) -> None:
    """A pose the side needs without a resolved graph makes the side stale."""
    a, b, runs, env_dir = setup
    (env_dir / "env1.json").write_text('{"name": "env1"}', encoding="utf-8")
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    _resolved(runs / "child", b, env_dir / "env1.json", 100.0)
    text = diff_report(a, b, runs, env_dir, None, None)
    assert "runs/parent has no resolved graph for env1 / stowed" in text


def test_stale_side_runs_check(setup: Setup) -> None:
    """A resolved graph of another graph version triggers check; an ERROR is noted."""
    a, b, runs, env_dir = setup
    old = GraphSide(b.path, b.name, "0" * 64, b.data)
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    _resolved(runs / "child", old, env_dir / "env1.json", 100.0)
    runner = FakeCheck(runs, env_dir / "env1.json", 1)
    text = diff_report(a, b, runs, env_dir, None, runner)
    assert runner.calls == ["child"]
    assert "'check child.json' found an ERROR" in text and "are compared" in text
    assert "nodes: no change" in text


def test_stale_environment_without_runner(setup: Setup) -> None:
    """An environment file changed after check makes the side stale."""
    a, b, runs, env_dir = setup
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    _resolved(runs / "child", b, env_dir / "env1.json", 100.0)
    (env_dir / "env1.json").write_text('{"name": "env1", "poses": ["operating"], "x": 1}', "utf-8")
    text = diff_report(a, b, runs, env_dir, None, None)
    assert "was made from another version of env1.json" in text


def test_cli_check_passes_options_on(
    setup: Setup, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale side runs check with the workers, config folder, cases and cache option."""
    a, b, runs, env_dir = setup
    _resolved(runs / "parent", a, env_dir / "env1.json", 100.0)
    seen: list[argparse.Namespace] = []

    def fake_check(ns: argparse.Namespace) -> int:
        """Record the namespace and write the resolved graph."""
        seen.append(ns)
        side = read_side(Path(ns.graph))
        _resolved(runs / side.name, side, env_dir / "env1.json", 100.0)
        return 0

    monkeypatch.setattr(diff_cmd, "cmd_check", fake_check)
    cases_path = _case_file(tmp_path, "env1", "operating")
    runner = CliCheck(str(cases_path), "my_configs", 3, True, "s.json", str(runs))
    text = diff_report(a, b, runs, env_dir, _cases(tmp_path), runner)
    assert len(seen) == 1
    ns = seen[0]
    assert (ns.graph, ns.cases, ns.env) == (str(b.path), str(cases_path), None)
    assert (ns.config_dir, ns.workers, ns.no_cache) == ("my_configs", 3, True)
    assert (ns.study, ns.out) == ("s.json", str(runs))
    assert "Compared (environment / pose): env1 / operating." in text


def test_results_matched_by_flux_set(setup: Setup, tmp_path: Path) -> None:
    """With cases, summary.csv of both runs is compared by (environment, case, flux set,
    node)."""
    a, b, runs, env_dir = setup
    _summary(runs / "parent" / "mini", [_row("low_combined", -20.0), _row("low_solar", -25.0)])
    rows_b = [_row("low_combined", -20.05), _row("low_solar", -24.0)]
    _summary(runs / "child" / "mini", rows_b, "0" * 64)
    text = diff_report(a, b, runs, env_dir, _cases(tmp_path), None)
    assert "## 3. Results" in text
    assert "a: runs/parent/mini." in text
    assert "b: runs/child/mini, made from an earlier version of child.json." in text
    assert "env1 / cold / low_combined: no change" in text
    assert "### env1 / cold / low_solar (1 changed, 0 added, 0 removed)" in text
    assert "`t_max_c`: -25.000 C -> -24.000 C  (+1.000 K)" in text


def test_results_missing_summary_says_run_it(setup: Setup, tmp_path: Path) -> None:
    """A side without summary.csv: the report says that run must be called for it."""
    a, b, runs, env_dir = setup
    _summary(runs / "parent" / "mini", [_row("low_combined", -20.0)])
    text = diff_report(a, b, runs, env_dir, _cases(tmp_path), None)
    assert "Not compared." in text
    assert "runs/child/mini/summary.csv is missing; call 'run child.json mini.json' for it." in (
        text
    )
    assert "runs/parent/mini/summary.csv is missing" not in text


def _args(a_path: Path, b_path: Path, runs: Path, cases: Path | None) -> argparse.Namespace:
    """The namespace cli.py gives the handler."""
    return argparse.Namespace(
        graph_a=str(a_path), graph_b=str(b_path), cases=str(cases) if cases else None,
        config_dir=None, workers=2, no_cache=False, study=None, out=str(runs),
    )  # fmt: skip


def test_cmd_diff_writes_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command prints the report and writes runs/<b>/diff_against_<a>.md, same bytes
    twice."""
    a_path = _graph_file(tmp_path, "parent", 1.0)
    b_path = _graph_file(tmp_path, "child", 1.5)
    runs = tmp_path / "runs"
    for path in (a_path, b_path):
        side = read_side(path)
        for env, pose in expected_pairs(side, ENVIRONMENTS, None):
            _resolved(runs / side.name, side, ENVIRONMENTS / f"{env}.json", 100.0, pose)
    args = _args(a_path, b_path, runs, None)
    assert cmd_diff(args) == 0
    out = report_path(runs, read_side(a_path), read_side(b_path))
    assert out == runs / "child" / "diff_against_parent.md"
    first = out.read_bytes()
    assert first.isascii() and b"\r\n" not in first
    assert "running check" not in capsys.readouterr().out
    assert cmd_diff(args) == 0
    assert out.read_bytes() == first


def test_cmd_diff_stale_runs_check_with_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command hands workers, config folder and the case file to check."""
    a_path = _graph_file(tmp_path, "parent", 1.0)
    b_path = _graph_file(tmp_path, "child", 1.5)
    runs = tmp_path / "runs"
    env_file = ENVIRONMENTS / "on_facility.json"
    seen: list[argparse.Namespace] = []

    def fake_check(ns: argparse.Namespace) -> int:
        """Record the namespace and write the resolved graph."""
        seen.append(ns)
        side = read_side(Path(ns.graph))
        _resolved(runs / side.name, side, env_file, 100.0)
        return 0

    monkeypatch.setattr(diff_cmd, "cmd_check", fake_check)
    cases_path = _case_file(tmp_path, "on_facility", "operating")
    args = _args(a_path, b_path, runs, cases_path)
    args.config_dir = "cfg"
    assert cmd_diff(args) == 0
    assert [(ns.workers, ns.config_dir, ns.cases) for ns in seen] == [
        (2, "cfg", str(cases_path))
    ] * 2
    text = report_path(runs, read_side(a_path), read_side(b_path)).read_text(encoding="utf-8")
    assert "Compared (environment / pose): on_facility / operating." in text
    assert "runs/parent/mini/summary.csv is missing" in text


def test_cmd_diff_bad_files(tmp_path: Path) -> None:
    """An unreadable graph file or case file gives exit code 1."""
    missing = tmp_path / "none.json"
    assert cmd_diff(_args(missing, missing, tmp_path, None)) == 1
    a_path = _graph_file(tmp_path, "parent", 1.0)
    assert cmd_diff(_args(a_path, a_path, tmp_path, missing)) == 1


def test_no_removed_words_in_diff_modules() -> None:
    """The diff modules no longer know coatings or run variants."""
    for path in sorted((ROOT / "tcs" / "resolve").glob("diff*.py")):
        text = path.read_text(encoding="utf-8")
        assert re.search(r"coating|quick|steady", text, re.IGNORECASE) is None, path.name


def test_cli_check_workers_reach_the_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The workers of diff reach the trace of its check; None takes the default."""
    seen: list[int] = []

    def fake_trace(
        ci: CheckInputs, graph_path: Path, run_dir: Path, cache: tuple[Path, bool],
        views: ViewStore | None = None, workers: int = 1,
    ) -> GeometryRun:  # fmt: skip
        """Record the thread count; trace nothing."""
        seen.append(workers)
        return GeometryRun()

    monkeypatch.setattr(check_cmd, "trace_and_resolve", fake_trace)
    monkeypatch.setenv("TCS_WORKERS", "5")
    graph = ROOT / "graphs" / "baseline.json"
    out = str(tmp_path / "runs")
    CliCheck(None, None, 3, True, None, out).check(graph)
    CliCheck(None, None, None, True, None, out).check(graph)
    assert seen == [3, 5]
