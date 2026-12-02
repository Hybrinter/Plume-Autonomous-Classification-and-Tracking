"""Tests of tcs.cli: the parser, the options and dispatch of every command, and fmt."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
from tcs.cli import build_parser, default_workers, main, workers_of

ROOT = Path(__file__).resolve().parents[1]
INSTALLED = (
    "graphs/baseline.json",
    "environments/on_facility.json",
    "environments/transfer.json",
    "environments/worksite.json",
    "study.json",
    "cases/baseline.json",
    "configs/geometry.json",
    "configs/checks.json",
)


def test_check_options() -> None:
    """check takes the case file, environments, configs folder and the common options."""
    args = build_parser().parse_args(
        ["check", "g.json", "--cases", "c.json", "--env", "a,b", "--config-dir", "cfg",
         "--study", "s.json", "--out", "o", "--workers", "2", "--no-cache"]
    )  # fmt: skip
    assert (args.graph, args.cases, args.env, args.config_dir) == ("g.json", "c.json", "a,b", "cfg")
    assert (args.study, args.out, args.workers, args.no_cache) == ("s.json", "o", 2, True)
    args = build_parser().parse_args(["check", "g.json"])
    assert args.cases is None and args.env is None and args.config_dir is None
    assert not args.no_cache


def test_check_is_dispatched(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """check reaches its command: a missing graph is an S1 ERROR and exit 1."""
    out = tmp_path / "runs"
    assert main(["check", str(tmp_path / "none.json"), "--out", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "ERROR S1 none.json:(file)" in printed and "not traced" in printed
    assert (out / "none" / "validation.md").is_file()


def test_run_options() -> None:
    """run takes the graph, the case file, the configs folder and the common options."""
    args = build_parser().parse_args(
        ["run", "g.json", "c.json", "--config-dir", "cfg", "--workers", "3", "--no-cache",
         "--study", "s.json", "--out", "o"]
    )  # fmt: skip
    assert (args.graph, args.cases, args.config_dir, args.workers) == ("g.json", "c.json", "cfg", 3)
    assert (args.no_cache, args.study, args.out) == (True, "s.json", "o")
    args = build_parser().parse_args(["run", "g.json", "c.json"])
    assert args.config_dir is None and args.workers is None and not args.no_cache


@pytest.mark.parametrize(
    "extra",
    [["--quick"], ["--steady"], ["--only", "a"], ["--life", "bol"], ["--coating", "x"],
     ["--env", "a"]],
)  # fmt: skip
def test_run_rejects_removed_options(extra: list[str]) -> None:
    """The options of the old run are gone."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "g.json", "c.json", *extra])


def test_no_charts_is_an_option_of_run_only() -> None:
    """run takes --no-charts (default off); every other command rejects it."""
    assert build_parser().parse_args(["run", "g.json", "c.json", "--no-charts"]).no_charts
    assert not build_parser().parse_args(["run", "g.json", "c.json"]).no_charts
    others = (["check", "g.json"], ["plot", "runs/g/c"], ["heatflow", "g", "c", "--case", "x"],
              ["diff", "a.json", "b.json"], ["fmt", "f.json"])  # fmt: skip
    for args in others:
        with pytest.raises(SystemExit):
            build_parser().parse_args([*args, "--no-charts"])


def test_run_needs_the_case_file() -> None:
    """run without a case file is a usage error."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "g.json"])


def test_plot_heatflow_diff_options() -> None:
    """plot, heatflow and diff take their new arguments; old ones are rejected."""
    args = build_parser().parse_args(["plot", "runs/g/c", "--all-nodes"])
    assert (args.run_dir, args.all_nodes) == ("runs/g/c", True)
    args = build_parser().parse_args(
        ["heatflow", "g.json", "c.json", "--case", "hot", "--flux", "high_olr",
         "--config-dir", "cfg", "--workers", "2", "--no-cache", "--study", "s", "--out", "o"]
    )  # fmt: skip
    assert (args.graph, args.cases, args.case, args.flux) == ("g.json", "c.json", "hot", "high_olr")
    assert (args.config_dir, args.workers, args.no_cache) == ("cfg", 2, True)
    assert build_parser().parse_args(["heatflow", "g", "c", "--case", "x"]).flux is None
    for old in (["--env", "e"], ["--life", "bol"], ["--beta", "0"], ["--coating", "x"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["heatflow", "g", "c", "--case", "x", *old])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["heatflow", "g", "c"])
    args = build_parser().parse_args(
        ["diff", "a.json", "b.json", "c.json", "--config-dir", "cfg", "--workers", "4"]
    )
    assert (args.graph_a, args.graph_b, args.cases) == ("a.json", "b.json", "c.json")
    assert (args.config_dir, args.workers) == ("cfg", 4)
    assert build_parser().parse_args(["diff", "a.json", "b.json"]).cases is None


def _fake(monkeypatch: pytest.MonkeyPatch, module: str, name: str, seen: list[str]) -> None:
    """Put a module with one handler into sys.modules; the handler records its command."""

    def handler(args: argparse.Namespace) -> int:
        """Record and return 7."""
        seen.append(args.command)
        return 7

    fake = types.ModuleType(module)
    setattr(fake, name, handler)
    monkeypatch.setitem(sys.modules, module, fake)


def test_dispatch(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """run, heatflow and diff reach their handlers; plot reaches draw_run."""
    seen: list[str] = []
    _fake(monkeypatch, "tcs.cases.run_cmd", "cmd_run", seen)
    _fake(monkeypatch, "tcs.cases.heatflow_cmd", "cmd_heatflow", seen)
    _fake(monkeypatch, "tcs.resolve.diff_cmd", "cmd_diff", seen)
    assert main(["run", "g.json", "c.json"]) == 7
    assert main(["heatflow", "g.json", "c.json", "--case", "x"]) == 7
    assert main(["diff", "a.json", "b.json"]) == 7
    assert seen == ["run", "heatflow", "diff"]
    drawn: list[tuple[Path, bool]] = []

    def draw_run(run_dir: Path, all_nodes: bool) -> list[Path]:
        """Record the call."""
        drawn.append((run_dir, all_nodes))
        return [run_dir / "x.png"]

    plot = types.ModuleType("tcs.report.plot")
    setattr(plot, "draw_run", draw_run)
    monkeypatch.setitem(sys.modules, "tcs.report.plot", plot)
    assert main(["plot", "runs/g/c", "--all-nodes"]) == 0
    assert drawn == [(Path("runs/g/c"), True)]
    assert "1 charts" in capsys.readouterr().out


def test_cli_imports_no_later_command() -> None:
    """Importing the command line loads no run, plot, heatflow or diff module."""
    code = (
        "import sys; import tcs.cli; "
        "bad = [m for m in sys.modules if m.startswith(('tcs.cases', 'tcs.report', "
        "'tcs.resolve.diff', 'tcs.check_cmd'))]; print(bad)"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), check=True
    )
    assert run.stdout.strip() == "[]"


def test_fmt_check_on_installed_files(capsys: pytest.CaptureFixture[str]) -> None:
    """The installed files are canonical."""
    assert main(["fmt", "--check", *(str(ROOT / p) for p in INSTALLED)]) == 0
    assert capsys.readouterr().out.count("canonical") == len(INSTALLED)


def test_fmt_rewrites(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A file out of layout fails --check and is rewritten by fmt."""
    path = tmp_path / "transfer.json"
    shutil.copy(ROOT / "environments" / "transfer.json", path)
    path.write_text(json.dumps(json.loads(path.read_text("utf-8"))), encoding="utf-8")
    assert main(["fmt", "--check", str(path)]) == 1
    assert main(["fmt", str(path)]) == 0
    assert main(["fmt", "--check", str(path)]) == 0
    assert "rewritten" in capsys.readouterr().out


def test_default_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """TCS_WORKERS when it is a positive integer, else half the processors, at least 1."""
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    monkeypatch.delenv("TCS_WORKERS", raising=False)
    assert default_workers() == 12
    monkeypatch.setenv("TCS_WORKERS", " 3 ")
    assert default_workers() == 3
    for bad in ("x", "2.5", "0", "-1", ""):
        monkeypatch.setenv("TCS_WORKERS", bad)
        assert default_workers() == 12, bad
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    assert default_workers() == 1
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert default_workers() == 1


def test_workers_of(monkeypatch: pytest.MonkeyPatch) -> None:
    """A given value wins and is clamped to 1; None takes the default."""
    monkeypatch.setenv("TCS_WORKERS", "7")
    assert (workers_of(None), workers_of(3), workers_of(0), workers_of(-2)) == (7, 3, 1, 1)


@pytest.mark.parametrize("command", ["check", "run", "heatflow", "diff"])
def test_workers_help_names_the_trace(command: str) -> None:
    """Every --workers help text names the trace threads and TCS_WORKERS."""
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices[
        command
    ]
    text = next(a.help for a in sub._actions if "--workers" in a.option_strings)
    assert text is not None and "trace threads" in text and "TCS_WORKERS" in text
