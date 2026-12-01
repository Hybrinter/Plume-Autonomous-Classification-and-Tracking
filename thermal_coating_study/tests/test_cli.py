"""Tests of tcs.cli: dispatch of every command (none is a stub), plot and fmt."""

import json
import shutil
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
)


def test_heatflow_is_dispatched(capsys: pytest.CaptureFixture[str]) -> None:
    """heatflow reaches its command: an unknown environment is a clear exit 2."""
    command = ["heatflow", "g.json", "--env", "e", "--life", "eol", "--case", "hot",
               "--beta", "30", "--coating", "az93"]  # fmt: skip
    assert main(command) == 2
    out = capsys.readouterr().out
    assert "--env 'e': no file e.json; known environments: on_facility" in out
    assert "not implemented" not in out


def test_diff_is_dispatched(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """diff reaches its command: unreadable graph files give exit 1."""
    missing = str(tmp_path / "none.json")
    assert main(["diff", missing, missing, "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("diff: ") and "not implemented" not in out


def test_heatflow_options() -> None:
    """heatflow options of spec 5.13; --coating, --duty and --attitude are optional."""
    args = build_parser().parse_args(
        ["heatflow", "g.json", "--env", "on_facility", "--life", "eol", "--case", "hot",
         "--beta", "30"]
    )  # fmt: skip
    assert (args.env, args.life, args.case, args.beta) == ("on_facility", "eol", "hot", 30.0)
    assert args.coating is None and args.duty is None and args.attitude is None
    args = build_parser().parse_args(
        ["heatflow", "g.json", "--env", "transfer", "--life", "bol", "--case", "orbit_hot",
         "--beta", "-45", "--coating", "az93", "--duty", "0.5", "--attitude", "7"]
    )  # fmt: skip
    assert (args.coating, args.duty, args.attitude) == ("az93", 0.5, 7)


def test_plot_of_a_missing_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """plot reports a folder without input copies and exits 1."""
    assert main(["plot", str(tmp_path / "none")]) == 1
    assert "plot" in capsys.readouterr().out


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
