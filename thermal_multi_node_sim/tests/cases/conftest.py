"""Shared fixtures of the case tests: small hand-written graphs, environments and studies
in a temporary folder, their EnvSetup (traced with few rays, no cache) and ready points.

Flux sets of the bench study (added to the installed six): ``bench_high`` (side high,
solar 1414 W/m2, no albedo, 1e-9 W/m2 Earth infrared, since rule S5 wants it above 0) and
``bench_low`` (side low, solar 1322 W/m2, albedo 0.16, OLR 200 W/m2).

Benches:
    - ``chain``: payload nodes a (1 kJ/K, 10 W in mode ``on``) and b (2 kJ/K, mount node),
      conductor a-b 0.5 W/K, mount b to boundary ``sink`` 0.25 W/K (20 C high, 0 C low).
      b has one surface with absorptance and emittance 0: conduction only.
    - ``tray``: the chain with an environment diffusion node ``tray`` (3 kJ/K) between the
      mount and the sink: mount b to tray 0.25 W/K, conductor tray-sink 0.5 W/K.
    - ``plate``: one payload node with one 0.1 m x 0.1 m plate facing -y (the Sun at beta
      +90 in XVV_POS), finish ``az93`` (absorptance 0.15 bol, 0.16 eol, emittance 0.87),
      no conductor; flux set ``bench_high``. Equilibrium
      ``(a S / (e sigma) + T_space^4)^(1/4)``.
    - ``corner``: two payload nodes, wall (plate facing -y, 2 W in mode ``on``) and floor
      (plate facing +z in front of the wall), both grey (absorptance 0.3, emittance 0.5),
      conductor 0.02 W/K; the plates see each other, so each absorbs reflections of the
      other's loads. Points at beta 60 and beta 0, schedule ``win``.

Run benches (``RunBench``, ``write_run_bench``, ``write_case_file``, ``write_configs``;
fixtures ``tray_run_bench``, ``tray_run_bench_writer``, ``case_file_writer``,
``configs_writer``): a tool-like folder for whole runs (``run``, ``heatflow``) with
``environments/``, the graph and the study, and a copy of ``configs/`` with reduced
geometry (2000 rays, 200 directions, 36 points) and optional changed keys.

Points (fixtures ``chain_points``, ``plate_points``, ``corner_points``): dicts by name of
``Point`` objects in XVV_POS, pose ``p``, flux ``bench_high``, life ``bol``; the names
are those of the cases the benches had before (``st_<beta>``, ``orb_<beta>``).
``make_point`` builds any other point of a setup.
"""

import copy
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from tcs.cases.assemble import EnvSetup
from tcs.cases.point import Point, schedule_duty
from tcs.geometry.cache import GeometrySettings
from tcs.geometry.place import place
from tcs.inputs.load import load_inputs
from tcs.resolve.build import poses_used
from tcs.settings import Configs
from tcs.types import Attitude, Life, Severity
from tests.geometry.serial import geometry_of

ROOT = Path(__file__).resolve().parents[2]
T = "ASSUMED"
HIGH = "bench_high"
LOW = "bench_low"

CHAIN_GRAPH: dict[str, Any] = {
    "schema": "tcs-graph/1", "name": "chain", "description": "two nodes", "frame": "body",
    "materials": {"m": {"cp_j_per_kg_k": 1000.0, "tag": T}},
    "finishes": {"dead": {"absorptance": 0.0, "emittance": 0.0, "tag": T}},
    "poses": {"p": {"note": "as written"}},
    "power": [{"node": "a", "w": {"on": 10.0}, "tag": T}],
    "mount": {"node": "b"},
    "nodes": [
        {"id": "a", "mass": [{"material": "m", "mass_kg": 1.0, "tag": T}], "surfaces": [],
         "limits": {"cold_operating_c": 0.0, "hot_operating_c": 70.0, "tag": T}},
        {"id": "b", "mass": [{"material": "m", "mass_kg": 2.0, "tag": T}], "surfaces": [
            {"id": "bs", "normal": "+z", "x_m": [0.0, 0.1], "y_m": [0.0, 0.1], "z_m": 0.1,
             "finish": "dead", "tag": T}]},
    ],
    "conductors": [{"id": "ab", "a": "a", "b": "b", "parts": [{"g_w_per_k": 0.5, "tag": T}]}],
}  # fmt: skip

CHAIN_ENV: dict[str, Any] = {
    "schema": "tcs-env/1", "name": "bench", "description": "d", "frame": "f",
    "attitude": {"kind": "station"}, "mount": {"to": "sink", "g_w_per_k": 0.25, "tag": T},
    "finishes": {},
    "nodes": [{"id": "sink", "kind": "boundary",
               "temp_c": {"high": 20.0, "low": 0.0, "tag": T}, "surfaces": []}],
    "conductors": [], "sky": [],
}  # fmt: skip

PLATE_GRAPH: dict[str, Any] = {
    "schema": "tcs-graph/1", "name": "plate", "description": "one plate", "frame": "body",
    "materials": {"m": {"cp_j_per_kg_k": 900.0, "tag": T}},
    "finishes": {"az93": {"absorptance": {"bol": 0.15, "eol": 0.16}, "emittance": 0.87,
                          "tag": T}},
    "poses": {"p": {"note": "as written"}}, "power": [],
    "nodes": [{"id": "pl", "mass": [{"material": "m", "mass_kg": 0.05, "tag": T}],
               "surfaces": [{"id": "face", "normal": "-y", "x_m": [0.0, 0.1], "y_m": 0.0,
                             "z_m": [0.0, 0.1], "finish": "az93", "tag": T}]}],
    "conductors": [],
}  # fmt: skip

PLATE_ENV: dict[str, Any] = {
    "schema": "tcs-env/1", "name": "sun", "description": "d", "frame": "f",
    "attitude": {"kind": "station"}, "finishes": {}, "nodes": [], "conductors": [], "sky": [],
}  # fmt: skip


CORNER_GRAPH: dict[str, Any] = {
    "schema": "tcs-graph/1", "name": "corner", "description": "two plates in an L",
    "frame": "body", "materials": {"m": {"cp_j_per_kg_k": 900.0, "tag": T}},
    "finishes": {"grey": {"absorptance": 0.3, "emittance": 0.5, "tag": T}},
    "poses": {"p": {"note": "as written"}}, "power": [{"node": "wall", "w": {"on": 2.0}, "tag": T}],
    "nodes": [
        {"id": "wall", "mass": [{"material": "m", "mass_kg": 0.05, "tag": T}],
         "surfaces": [{"id": "w", "normal": "-y", "x_m": [0.0, 0.1], "y_m": 0.0,
                       "z_m": [0.0, 0.1], "finish": "grey", "tag": T}]},
        {"id": "floor", "mass": [{"material": "m", "mass_kg": 0.05, "tag": T}],
         "surfaces": [{"id": "f", "normal": "+z", "x_m": [0.0, 0.1], "y_m": [-0.1, 0.0],
                       "z_m": 0.0, "finish": "grey", "tag": T}]},
    ],
    "conductors": [{"id": "wf", "a": "wall", "b": "floor",
                    "parts": [{"g_w_per_k": 0.02, "tag": T}]}],
}  # fmt: skip

CORNER_ENV: dict[str, Any] = {
    "schema": "tcs-env/1", "name": "sun", "description": "d", "frame": "f",
    "attitude": {"kind": "station"}, "finishes": {}, "nodes": [], "conductors": [], "sky": [],
}  # fmt: skip


def study_dict() -> dict[str, Any]:
    """The installed study with the bench schedules and flux sets, no albedo correction."""
    study: dict[str, Any] = json.loads((ROOT / "study.json").read_text("utf-8"))
    study["schedules"] = {
        "off": {"kind": "constant", "mode": "off"},
        "on": {"kind": "constant", "mode": "on"},
        "win": {"kind": "noon_window", "on_mode": "on", "off_mode": "off", "duty": 0.3},
    }
    study["orbit"]["albedo_sza_correction"] = False
    study["flux_sets"][HIGH] = {
        "side": "high",
        "solar_w_per_m2": 1414.0,
        "albedo": 0.0,
        "olr_w_per_m2": 1e-9,
        "tag": T,
    }
    study["flux_sets"][LOW] = {
        "side": "low",
        "solar_w_per_m2": 1322.0,
        "albedo": 0.16,
        "olr_w_per_m2": 200.0,
        "tag": T,
    }
    return study  # fmt: skip


Bench = tuple[Path, Path, Path]
Writer = Callable[[Path, dict[str, Any], dict[str, Any], dict[str, Any]], Bench]


def write_bench(
    folder: Path, graph: dict[str, Any], env: dict[str, Any], study: dict[str, Any]
) -> Bench:
    """Write graph, environment and study files; return their paths."""
    folder.mkdir(parents=True, exist_ok=True)
    g = folder / f"{graph['name']}.json"
    e = folder / f"{env['name']}.json"
    s = folder / "study.json"
    for path, data in ((g, graph), (e, env), (s, study)):
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return g, e, s


def setup_of(bench: Bench, configs: Configs) -> EnvSetup:
    """Load a bench and trace its geometry (2000 rays, 200 directions, no cache)."""
    inputs = load_inputs(bench[0], [bench[1]], bench[2])
    assert not [f for f in inputs.findings if f.severity is Severity.ERROR], inputs.findings
    graph, study = inputs.graph, inputs.study
    assert graph is not None and study is not None and inputs.environments
    env = inputs.environments[0]
    settings = GeometrySettings(2000, 7, 200)
    geometry = {}
    for pose in poses_used(graph, env):
        placed = place(graph, env, pose)
        geometry[pose] = (placed, geometry_of(placed.kernel(), settings))
    return EnvSetup(graph, env, study, configs, geometry)


def point_of(
    setup: EnvSetup,
    beta_deg: float,
    schedule: str | None,
    flux: str = HIGH,
    life: Life = Life.BOL,
) -> Point:
    """A bench point in XVV_POS, pose p; the duty is that of the schedule in the study."""
    duty = None if schedule is None else schedule_duty(setup.study, schedule)
    return Point(setup.env.name, "p", Attitude.XVV_POS, None, float(beta_deg), flux,
                 schedule, duty, life)  # fmt: skip


@pytest.fixture
def chain(tmp_path: Path) -> Bench:
    """Files of the chain bench."""
    return write_bench(tmp_path / "in", copy.deepcopy(CHAIN_GRAPH), copy.deepcopy(CHAIN_ENV),
                       study_dict())  # fmt: skip


@pytest.fixture
def plate(tmp_path: Path) -> Bench:
    """Files of the plate bench."""
    return write_bench(tmp_path / "in", copy.deepcopy(PLATE_GRAPH), copy.deepcopy(PLATE_ENV),
                       study_dict())  # fmt: skip


@pytest.fixture
def chain_setup(chain: Bench, configs: Configs) -> EnvSetup:
    """EnvSetup of the chain bench."""
    return setup_of(chain, configs)


@pytest.fixture
def plate_setup(plate: Bench, configs: Configs) -> EnvSetup:
    """EnvSetup of the plate bench."""
    return setup_of(plate, configs)


@pytest.fixture
def make_point() -> Callable[..., Point]:
    """The bench point builder ``point_of(setup, beta, schedule, flux, life)``."""
    return point_of


@pytest.fixture
def chain_points(chain_setup: EnvSetup) -> dict[str, Point]:
    """Points of the chain bench: schedule on at beta 0 and 45, win at beta 0 and 30."""
    s = chain_setup
    return {"st_0": point_of(s, 0.0, "on"), "st_45": point_of(s, 45.0, "on"),
            "orb_0": point_of(s, 0.0, "win"), "orb_30": point_of(s, 30.0, "win")}  # fmt: skip


@pytest.fixture
def plate_points(plate_setup: EnvSetup) -> dict[str, Point]:
    """Points of the plate bench: schedule off at beta 90."""
    return {"st_90": point_of(plate_setup, 90.0, "off")}


@pytest.fixture
def corner_points(corner_setup: EnvSetup) -> dict[str, Point]:
    """Points of the corner bench: schedule win at beta 60 and at beta 0."""
    s = corner_setup
    return {"st_60": point_of(s, 60.0, "win"), "orb_0": point_of(s, 0.0, "win")}


@pytest.fixture
def bench_writer() -> Writer:
    """The bench file writer (for mutated benches)."""
    return write_bench


@pytest.fixture
def chain_dicts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fresh copies of the chain graph, environment and study dictionaries."""
    return copy.deepcopy(CHAIN_GRAPH), copy.deepcopy(CHAIN_ENV), study_dict()


@pytest.fixture
def corner_setup(tmp_path: Path, configs: Configs) -> EnvSetup:
    """EnvSetup of the corner bench."""
    return setup_of(write_bench(tmp_path / "in", copy.deepcopy(CORNER_GRAPH),
                                copy.deepcopy(CORNER_ENV), study_dict()), configs)  # fmt: skip


def tray_env() -> dict[str, Any]:
    """The environment of the tray bench: the chain's with a diffusion node ``tray``."""
    env = copy.deepcopy(CHAIN_ENV)
    env["mount"]["to"] = "tray"
    env["nodes"].append(
        {
            "id": "tray",
            "kind": "diffusion",
            "heat_capacity_j_per_k": 3000.0,
            "tag": T,
            "surfaces": [],
        }
    )
    env["conductors"] = [
        {"id": "tray_sink", "a": "tray", "b": "sink", "parts": [{"g_w_per_k": 0.5, "tag": T}]}
    ]
    return env


@pytest.fixture
def tray_setup(tmp_path: Path, configs: Configs) -> EnvSetup:
    """EnvSetup of the chain with an environment diffusion node (the tray bench)."""
    return setup_of(write_bench(tmp_path / "in", copy.deepcopy(CHAIN_GRAPH), tray_env(),
                                study_dict()), configs)  # fmt: skip


REDUCED_GEOMETRY: dict[str, int] = {
    "rays_per_surface": 2000,
    "visibility_directions": 200,
    "visibility_points_per_surface": 36,
    "chunk_rays": 4096,
}


@dataclass(frozen=True, slots=True)
class RunBench:
    """A tool-like folder for whole runs: ``root/environments/<env>.json``, the graph and
    the study under ``root/in/``, a configs copy with reduced geometry at ``configs``."""

    root: Path
    graph: Path
    study: Path
    configs: Path


def write_configs(folder: Path, changes: dict[str, dict[str, Any]]) -> Path:
    """A copy of the installed configs/ with reduced geometry and the given changes
    (file name -> keys)."""
    shutil.copytree(ROOT / "configs", folder)
    edits: dict[str, dict[str, Any]] = {"geometry.json": dict(REDUCED_GEOMETRY)}
    for name, keys in changes.items():
        edits.setdefault(name, {}).update(keys)
    for name, keys in edits.items():
        path = folder / name
        raw = json.loads(path.read_text("utf-8"))
        raw.update(keys)
        path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return folder


def write_run_bench(
    folder: Path, graph: dict[str, Any], env: dict[str, Any], study: dict[str, Any]
) -> RunBench:
    """Write a run bench (see ``RunBench``) with the reduced configs copy."""
    g, e, s = write_bench(folder / "in", graph, env, study)
    (folder / "environments").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(e, folder / "environments" / e.name)
    return RunBench(folder, g, s, write_configs(folder / "configs", {}))


def write_case_file(folder: Path, name: str, cases: list[dict[str, Any]]) -> Path:
    """Write ``<folder>/<name>.json`` (schema tcs-cases/1); a case without a title gets
    its id as title."""
    entries = [{"title": c["id"], **c} for c in cases]
    path = folder / f"{name}.json"
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"schema": "tcs-cases/1", "name": name, "cases": entries}, indent=1)
    path.write_text(text, encoding="utf-8")
    return path


def write_tray_run_bench(folder: Path) -> RunBench:
    """Run bench of the tray bench (environment ``bench``, graph ``chain``) in a folder."""
    return write_run_bench(folder, copy.deepcopy(CHAIN_GRAPH), tray_env(), study_dict())


@pytest.fixture
def tray_run_bench(tmp_path: Path) -> RunBench:
    """Run bench of the tray bench in a temporary folder."""
    return write_tray_run_bench(tmp_path / "tool")


@pytest.fixture(scope="session")
def tray_run_bench_writer() -> Callable[[Path], RunBench]:
    """``write_tray_run_bench`` (for module-scoped fixtures)."""
    return write_tray_run_bench


@pytest.fixture(scope="session")
def case_file_writer() -> Callable[[Path, str, list[dict[str, Any]]], Path]:
    """``write_case_file(folder, name, cases)``."""
    return write_case_file


@pytest.fixture(scope="session")
def configs_writer() -> Callable[[Path, dict[str, dict[str, Any]]], Path]:
    """``write_configs(folder, changes)``: a reduced configs copy with changed keys."""
    return write_configs
