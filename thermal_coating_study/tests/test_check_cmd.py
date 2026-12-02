"""Tests of tcs.check_cmd: check end to end on the installed baseline with a reduced
configs folder (2000 rays per surface, 200 map directions, 36 sample points, 4096 rays per
batch), the pairs with and without a case file, the cache, a stop on a config or input
ERROR, a graph without surfaces, hashes and paths.

The geometry cache of every test is a temporary folder (``CACHE_DIR`` is patched), so the
counts of traced and cached geometries do not depend on earlier runs."""

import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
import tcs.check_cmd as check_cmd
import tcs.geometry.cache as geometry_cache
from tcs.check_cmd import TOOL_ROOT, env_paths, file_sha256, load_check_inputs
from tcs.cli import main
from tcs.geometry.cache import GeometryResult, GeometrySettings
from tcs.geometry.shapes import Surface

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "graphs" / "baseline.json"
CASES = ROOT / "cases" / "baseline.json"
REDUCED = {
    "rays_per_surface": 2000,
    "visibility_directions": 200,
    "visibility_points_per_surface": 36,
    "chunk_rays": 4096,
}
ALL_PAIRS = {
    ("on_facility", "operating"),
    ("on_facility", "stowed"),
    ("transfer", "stowed"),
    ("worksite", "stowed"),
}


def _config_dir(tmp: Path, geometry: dict[str, int]) -> Path:
    """A copy of configs/ with the given geometry values."""
    folder = tmp / "configs"
    shutil.copytree(ROOT / "configs", folder)
    path = folder / "geometry.json"
    raw = json.loads(path.read_text("utf-8"))
    raw.update(geometry)
    path.write_text(json.dumps(raw), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def reduced_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The reduced configs folder."""
    return _config_dir(tmp_path_factory.mktemp("reduced"), REDUCED)


@pytest.fixture(scope="module")
def shared_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A geometry cache shared by the tests that do not count traces."""
    return tmp_path_factory.mktemp("cache")


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[list[GeometrySettings]]:
    """Record the settings of every computed geometry; a private cache folder."""
    seen: list[GeometrySettings] = []
    real = geometry_cache.compute_geometry

    def spy(surfaces: tuple[Surface, ...], settings: GeometrySettings) -> GeometryResult:
        """Record and compute."""
        seen.append(settings)
        return real(surfaces, settings)

    monkeypatch.setattr(geometry_cache, "compute_geometry", spy)
    monkeypatch.setattr(check_cmd, "compute_geometry", spy)
    monkeypatch.setattr(check_cmd, "CACHE_DIR", tmp_path / "cache")
    yield seen


def _check(extra: list[str], out: Path, config_dir: Path) -> list[str]:
    """Arguments of a check of the baseline graph."""
    return ["check", str(GRAPH), "--config-dir", str(config_dir), "--out", str(out), *extra]


def _counts(printed: str) -> tuple[int, int]:
    """(traced, from the cache) of the summary."""
    m = re.search(r"geometry: (\d+) traced, (\d+) from the cache", printed)
    assert m is not None, printed
    return int(m.group(1)), int(m.group(2))


def _pairs(run: Path) -> set[tuple[str, str]]:
    """(environment, pose) of every resolved file written."""
    return {(p.parent.parent.name, p.stem) for p in run.glob("*/resolved/*.json")}


def test_check_end_to_end(
    tmp_path: Path,
    reduced_dir: Path,
    calls: list[GeometrySettings],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """check writes the pages and four resolved files from three traces; then the cache."""
    out = tmp_path / "runs"
    assert main(_check([], out, reduced_dir)) == 0
    printed = capsys.readouterr().out
    assert re.search(r"check baseline: 0 ERROR, \d+ WARN, \d+ INFO", printed), printed
    assert _counts(printed) == (3, 0)
    expected = GeometrySettings(2000, 20261125, 200, 36, 4096)
    assert calls == [expected] * 3
    run = out / "baseline"
    assert _pairs(run) == ALL_PAIRS
    for env, pose in ALL_PAIRS:
        data = json.loads((run / env / "resolved" / f"{pose}.json").read_text("utf-8"))
        assert data["schema"] == "tcs-resolved/2" and data["pose"] == pose
        numerics = data["numerics"]
        for key in ("rays_per_surface", "visibility_directions", "visibility_points_per_surface"):
            assert numerics[key] == REDUCED[key]
        assert numerics["ray_seed"] == 20261125
        csv = (run / env / "resolved" / f"{pose}.view_factors.csv").read_text("utf-8")
        assert csv.startswith("surface,node,")
    md = (run / "validation.md").read_text("utf-8")
    assert "Environments: on_facility, transfer, worksite." in md
    assert "Coatings (O4)" not in md and "swept" not in md
    assert "## Payload surfaces and their finishes (O1)" in md
    html = (run / "view.html").read_text("utf-8")
    assert "sel-coating" not in html
    calls.clear()
    assert main(_check([], out, reduced_dir)) == 0
    assert _counts(capsys.readouterr().out) == (0, 3) and calls == []
    assert main(_check(["--no-cache"], out, reduced_dir)) == 0
    assert "geometry: 3 traced, cache not used" in capsys.readouterr().out
    assert len(calls) == 3


def test_check_with_the_baseline_cases(
    tmp_path: Path,
    reduced_dir: Path,
    shared_cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The baseline cases use every pair; --env narrows the traced pairs only."""
    monkeypatch.setattr(check_cmd, "CACHE_DIR", shared_cache)
    out = tmp_path / "a"
    assert main(_check(["--cases", str(CASES)], out, reduced_dir)) == 0
    printed = capsys.readouterr().out
    assert "0 ERROR" in printed and sum(_counts(printed)) == 3
    assert _pairs(out / "baseline") == ALL_PAIRS
    out = tmp_path / "b"
    assert main(_check(["--cases", str(CASES), "--env", "worksite"], out, reduced_dir)) == 0
    printed = capsys.readouterr().out
    assert sum(_counts(printed)) == 1
    assert _pairs(out / "baseline") == {("worksite", "stowed")}
    md = (out / "baseline" / "validation.md").read_text("utf-8")
    assert "Environments: on_facility, transfer, worksite." in md


def test_check_traces_only_what_the_cases_use(
    tmp_path: Path,
    reduced_dir: Path,
    shared_cache: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A case file with transfer cases only loads and traces transfer, pose stowed."""
    monkeypatch.setattr(check_cmd, "CACHE_DIR", shared_cache)
    raw = json.loads(CASES.read_text("utf-8"))
    raw["name"] = "transfer_only"
    raw["cases"] = [c for c in raw["cases"] if c["id"].startswith("tr_")]
    path = tmp_path / "transfer_only.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    ci = load_check_inputs(GRAPH, ROOT / "study.json", reduced_dir, None, path)
    assert ci.pairs == {"transfer": ("stowed",)} and ci.ready
    assert [e.name for e in ci.inputs.environments] == ["transfer"]
    assert {c.id for c in ci.cases} == {"tr_hot_bound", "tr_cold_bound", "tr_off_hot",
                                        "tr_off_cold", "tr_cooldown"}  # fmt: skip
    out = tmp_path / "runs"
    assert main(_check(["--cases", str(path)], out, reduced_dir)) == 0
    printed = capsys.readouterr().out
    assert sum(_counts(printed)) == 1
    assert _pairs(out / "baseline") == {("transfer", "stowed")}
    md = (out / "baseline" / "validation.md").read_text("utf-8")
    assert "Environments: transfer." in md


def test_pairs_without_cases(reduced_dir: Path) -> None:
    """Without cases each environment gives its declared poses, else every graph pose."""
    ci = load_check_inputs(GRAPH, ROOT / "study.json", reduced_dir, None, None)
    assert ci.pairs == {
        "on_facility": ("operating", "stowed"),
        "transfer": ("stowed",),
        "worksite": ("stowed",),
    }
    ci = load_check_inputs(GRAPH, ROOT / "study.json", reduced_dir, "transfer", None)
    assert ci.pairs == {"transfer": ("stowed",)}


def test_case_error_stops_before_the_trace(
    tmp_path: Path, reduced_dir: Path, calls: list[GeometrySettings],
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """A case that names an unknown pose is an ERROR; nothing is traced."""
    raw = json.loads(CASES.read_text("utf-8"))
    raw["cases"][0]["pose"] = "upside_down"
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "runs"
    assert main(_check(["--cases", str(path)], out, reduced_dir)) == 1
    printed = capsys.readouterr().out
    assert "ERROR S4" in printed and "upside_down" in printed and "not traced" in printed
    assert calls == [] and _pairs(out / "baseline") == set()
    assert (out / "baseline" / "validation.md").is_file()


def test_config_error_stops_the_check(
    tmp_path: Path, calls: list[GeometrySettings], capsys: pytest.CaptureFixture[str]
) -> None:
    """A config value out of range is an ERROR like an input ERROR: nothing is traced."""
    bad = _config_dir(tmp_path, {**REDUCED, "visibility_points_per_surface": 50})
    out = tmp_path / "runs"
    assert main(_check([], out, bad)) == 1
    printed = capsys.readouterr().out
    assert "ERROR S5 geometry.json" in printed and "36 k^2" in printed
    assert "not traced" in printed and calls == []
    md = (out / "baseline" / "validation.md").read_text("utf-8")
    assert "visibility_points_per_surface must be 36 k^2" in md
    assert _pairs(out / "baseline") == set()


def test_check_stops_before_the_trace_on_an_error(
    tmp_path: Path, reduced_dir: Path, calls: list[GeometrySettings],
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """A G1 error writes the pages, traces nothing and exits 1."""
    raw = GRAPH.read_text("utf-8")
    bad = raw.replace('"x_m": [-0.1, 0.1], "y_m": -0.075', '"x_m": [0.1, -0.1], "y_m": -0.075', 1)
    assert bad != raw
    graph = tmp_path / "baseline.json"
    graph.write_text(bad, encoding="utf-8")
    out = tmp_path / "runs"
    code = main(["check", str(graph), "--env", "transfer", "--config-dir", str(reduced_dir),
                 "--out", str(out)])  # fmt: skip
    printed = capsys.readouterr().out
    assert code == 1
    assert "not traced" in printed and "G1" in printed and calls == []
    assert (out / "baseline" / "validation.md").is_file()
    assert (out / "baseline" / "view.html").is_file()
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
               "temp_c": {"high": 20.0, "low": 0.0, "tag": T}, "surfaces": []}],
}  # fmt: skip


def test_graph_without_surfaces_is_a_g1_error(
    tmp_path: Path, reduced_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A conduction-only graph (no surface) gives one G1 ERROR, no traceback, exit 1."""
    graph, env = tmp_path / "bare.json", tmp_path / "bench.json"
    graph.write_text(json.dumps(NO_SURFACE_GRAPH), encoding="utf-8")
    env.write_text(json.dumps(NO_SURFACE_ENV), encoding="utf-8")
    out = tmp_path / "runs"
    code = main(["check", str(graph), "--env", str(env), "--config-dir", str(reduced_dir),
                 "--out", str(out), "--no-cache"])  # fmt: skip
    printed = capsys.readouterr().out
    assert code == 1, printed
    assert "ERROR G1 bare.json:nodes: the graph has no surface" in printed
    assert "not traced" in printed
    text = (out / "bare" / "validation.md").read_text("utf-8")
    assert "has no surface" in text
    assert not (out / "bare" / "bench").exists()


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
