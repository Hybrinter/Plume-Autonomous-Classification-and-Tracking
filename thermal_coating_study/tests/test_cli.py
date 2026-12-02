"""Tests of tcs.cli: the parser, check options and dispatch, and fmt."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from tcs.cli import build_parser, main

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
