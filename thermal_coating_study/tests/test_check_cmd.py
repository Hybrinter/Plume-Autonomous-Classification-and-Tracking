"""Tests of tcs.check_cmd: check end to end, stop on an ERROR, a graph without surfaces,
hashes and paths.

``check`` runs end to end on the example with a study copy of few rays (2000 per surface,
200 map directions), without the cache and into a temporary folder."""

import json
from pathlib import Path

import pytest
from tcs.check_cmd import TOOL_ROOT, env_paths, file_sha256
from tcs.cli import main

ROOT = Path(__file__).resolve().parents[1]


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


T = "ASSUMED"
NO_SURFACE_GRAPH = {
    "schema": "tcs-graph/1", "name": "bare", "description": "conduction only", "frame": "body",
    "materials": {"m": {"cp_j_per_kg_k": 1000.0, "tag": T}}, "finishes": {},
    "poses": {"p": {"note": "as written"}}, "power": [], "mount": {"node": "a"},
    "nodes": [{"id": "a", "mass": [{"material": "m", "mass_kg": 1.0, "tag": T}],
               "surfaces": []}],
    "conductors": [],
}  # fmt: skip
NO_SURFACE_ENV = {
    "schema": "tcs-env/1", "name": "bench", "description": "d", "frame": "f",
    "attitude": {"kind": "station"}, "mount": {"to": "sink", "g_w_per_k": 0.25, "tag": T},
    "finishes": {}, "conductors": [], "sky": [],
    "nodes": [{"id": "sink", "kind": "boundary",
               "temp_c": {"hot": 20.0, "cold": 0.0, "tag": T}, "surfaces": []}],
    "cases": [{"id": "st", "kind": "steady_sweep", "pose": "p", "attitude": "XVV_POS",
               "flux": "hot", "schedule": "off", "beta_deg": [0]}],
    "bars": [], "heatflow": [],
}  # fmt: skip


def test_graph_without_surfaces_is_a_g1_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A conduction-only graph (no surface) gives one G1 ERROR, no traceback, exit 1."""
    graph, env = tmp_path / "bare.json", tmp_path / "bench.json"
    graph.write_text(json.dumps(NO_SURFACE_GRAPH), encoding="utf-8")
    env.write_text(json.dumps(NO_SURFACE_ENV), encoding="utf-8")
    out = tmp_path / "runs"
    code = main(["check", str(graph), "--env", str(env), "--out", str(out), "--no-cache"])
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "ERROR G1 bare.json:nodes: the graph has no surface" in printed
    assert "not traced" in printed
    text = (out / "bare" / "validation.md").read_text("utf-8")
    assert "has no surface" in text
    assert not (out / "bare" / "bench").exists()
    code = main(["run", str(graph), "--env", str(env), "--out", str(out), "--no-cache"])
    assert code == 1
    assert "not solved" in capsys.readouterr().out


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
