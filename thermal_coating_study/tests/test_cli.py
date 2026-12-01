"""Tests of tcs.cli: the commands check, plot and fmt, the placeholders, hashes and paths.

``check`` runs end to end on the example with a study copy of few rays (2000 per surface,
200 map directions), without the cache and into a temporary folder."""

import json
import shutil
from pathlib import Path

import pytest
from tcs.cli import TOOL_ROOT, env_paths, file_sha256, main

ROOT = Path(__file__).resolve().parents[1]
INSTALLED = (
    "graphs/baseline.json",
    "environments/on_facility.json",
    "environments/transfer.json",
    "environments/worksite.json",
    "study.json",
)


def _quick_study(tmp: Path) -> Path:
    """A copy of study.json with few rays and map directions."""
    raw = json.loads((ROOT / "study.json").read_text("utf-8"))
    raw["numerics"]["rays_per_surface"] = 2000
    raw["numerics"]["visibility_directions"] = 200
    path = tmp / "study.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_check_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """check writes validation.md and the resolved files of every pose and exits 0."""
    study = _quick_study(tmp_path)
    out = tmp_path / "runs"
    code = main(
        ["check", str(ROOT / "graphs" / "baseline.json"), "--study", str(study),
         "--out", str(out), "--no-cache"]
    )  # fmt: skip
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "0 ERROR" in printed and "cache not used" in printed
    run = out / "baseline"
    assert (run / "validation.md").is_file()
    for env, pose in (("on_facility", "operating"), ("on_facility", "stowed"),
                      ("transfer", "stowed"), ("worksite", "stowed")):  # fmt: skip
        data = json.loads((run / env / "resolved" / f"{pose}.json").read_text("utf-8"))
        assert data["schema"] == "tcs-resolved/1" and data["pose"] == pose
        csv = (run / env / "resolved" / f"{pose}.view_factors.csv").read_text("utf-8")
        assert csv.startswith("surface,node,")
    assert not (run / "on_facility" / "eol").exists()


def test_check_stops_before_the_trace_on_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A G1 error writes validation.md, traces nothing and exits 1."""
    raw = (ROOT / "graphs" / "baseline.json").read_text("utf-8")
    bad = raw.replace('"x_m": [-0.1, 0.1], "y_m": -0.075', '"x_m": [0.1, -0.1], "y_m": -0.075', 1)
    assert bad != raw
    graph = tmp_path / "baseline.json"
    graph.write_text(bad, encoding="utf-8")
    out = tmp_path / "runs"
    code = main(["check", str(graph), "--env", "transfer", "--out", str(out), "--no-cache"])
    printed = capsys.readouterr().out
    assert code == 1
    assert "not traced" in printed and "G1" in printed
    assert (out / "baseline" / "validation.md").is_file()
    assert not (out / "baseline" / "transfer").exists()


@pytest.mark.parametrize("command", [
    ["diff", "a.json", "b.json"],
    ["heatflow", "g.json", "--env", "e", "--life", "eol", "--case", "hot", "--beta", "30",
     "--coating", "az93"],
])  # fmt: skip
def test_placeholders(command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """Commands of later steps parse and say they are not implemented yet."""
    assert main(command) == 2
    assert "not implemented yet" in capsys.readouterr().out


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


def test_hash_ignores_windows_line_ends(tmp_path: Path) -> None:
    """CRLF and LF files hash the same."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_bytes(b'{"x": 1}\n')
    b.write_bytes(b'{"x": 1}\r\n')
    assert file_sha256(a) == file_sha256(b)


def test_env_paths() -> None:
    """--env names map into environments/; the default is every file in name order."""
    every = env_paths(None, TOOL_ROOT)
    assert [p.name for p in every] == ["on_facility.json", "transfer.json", "worksite.json"]
    assert env_paths("transfer, x/y.json", TOOL_ROOT) == [
        TOOL_ROOT / "environments" / "transfer.json",
        Path("x/y.json"),
    ]
