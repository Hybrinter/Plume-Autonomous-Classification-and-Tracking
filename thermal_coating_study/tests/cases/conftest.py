"""Shared fixtures of the case tests: small hand-written graphs, environments and studies
in a temporary folder, and their EnvSetup (traced with few rays, no cache).

Benches:
    - ``chain``: payload nodes a (1 kJ/K, 10 W in mode ``on``) and b (2 kJ/K, mount node),
      conductor a-b 0.5 W/K, mount b to boundary ``sink`` 0.25 W/K (20 C hot, 0 C cold).
      b has one surface with absorptance and emittance 0: conduction only.
    - ``plate``: one payload node with one 0.1 m x 0.1 m plate facing -y (the Sun at beta
      +90 in XVV_POS), the swept coating, no conductor; flux set ``hot`` with no albedo
      and 1e-9 W/m2 Earth infrared (rule S5 wants it above 0). Equilibrium
      ``(a S / (e sigma) + T_space^4)^(1/4)``.
    - ``corner``: two payload nodes, wall (plate facing -y, 2 W in mode ``on``) and floor
      (plate facing +z in front of the wall), both grey (absorptance 0.3, emittance 0.5),
      conductor 0.02 W/K; the plates see each other, so each absorbs reflections of the
      other's loads. A steady case at beta 60 and an orbit case at beta 0.
"""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tcs.cases.assemble import EnvSetup
from tcs.geometry.cache import GeometrySettings, compute_geometry
from tcs.geometry.place import place
from tcs.inputs.load import load_inputs
from tcs.resolve.build import poses_used

ROOT = Path(__file__).resolve().parents[2]
T = "ASSUMED"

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
               "temp_c": {"hot": 20.0, "cold": 0.0, "tag": T}, "surfaces": []}],
    "conductors": [], "sky": [],
    "cases": [
        {"id": "st", "kind": "steady_sweep", "pose": "p", "attitude": "XVV_POS", "flux": "hot",
         "schedule": "on", "beta_deg": [0, 45]},
        {"id": "orb", "kind": "cyclic_sweep", "pose": "p", "attitude": "XVV_POS",
         "flux": "hot", "schedule": "win", "beta_deg": [0, 30],
         "time_charts": [{"beta_deg": 0}, {"pick": "min_hot_margin"}]},
        {"id": "tr", "kind": "transient", "at": {"case": "st", "where": {"beta_deg": 0}},
         "start": {"uniform_c": 0.0}, "duration_h": 5.0},
    ],
    "bars": [{"id": "all", "hot_cases": ["st", "orb"], "cold_cases": ["orb"]}],
    "heatflow": [{"case": "orb", "pick": "min_hot_margin"}],
}  # fmt: skip

PLATE_GRAPH: dict[str, Any] = {
    "schema": "tcs-graph/1", "name": "plate", "description": "one plate", "frame": "body",
    "materials": {"m": {"cp_j_per_kg_k": 900.0, "tag": T}},
    "finishes": {}, "poses": {"p": {"note": "as written"}}, "power": [],
    "nodes": [{"id": "pl", "mass": [{"material": "m", "mass_kg": 0.05, "tag": T}],
               "surfaces": [{"id": "face", "normal": "-y", "x_m": [0.0, 0.1], "y_m": 0.0,
                             "z_m": [0.0, 0.1], "tag": T}]}],
    "conductors": [],
}  # fmt: skip

PLATE_ENV: dict[str, Any] = {
    "schema": "tcs-env/1", "name": "sun", "description": "d", "frame": "f",
    "attitude": {"kind": "station"}, "finishes": {}, "nodes": [], "conductors": [], "sky": [],
    "cases": [{"id": "st", "kind": "steady_sweep", "pose": "p", "attitude": "XVV_POS",
               "flux": "hot", "schedule": "off", "beta_deg": [90]}],
    "bars": [], "heatflow": [],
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
    "cases": [{"id": "st", "kind": "steady_sweep", "pose": "p", "attitude": "XVV_POS",
               "flux": "hot", "schedule": "win", "duty": [0.3], "beta_deg": [60]},
              {"id": "orb", "kind": "cyclic_sweep", "pose": "p", "attitude": "XVV_POS",
               "flux": "hot", "schedule": "win", "beta_deg": [0]}],
    "bars": [], "heatflow": [],
}  # fmt: skip


def study_dict() -> dict[str, Any]:
    """The installed study with the bench schedules, few rays and no albedo correction."""
    study: dict[str, Any] = json.loads((ROOT / "study.json").read_text("utf-8"))
    study["schedules"] = {
        "off": {"kind": "constant", "mode": "off"},
        "on": {"kind": "constant", "mode": "on"},
        "win": {"kind": "noon_window", "on_mode": "on", "off_mode": "off", "duty": 0.3},
    }
    study["numerics"]["rays_per_surface"] = 2000
    study["numerics"]["visibility_directions"] = 200
    study["orbit"]["albedo_sza_correction"] = False
    study["flux_sets"]["hot"]["albedo"] = 0.0
    study["flux_sets"]["hot"]["olr_w_per_m2"] = 1e-9
    return study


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


def setup_of(bench: Bench) -> EnvSetup:
    """Load a bench and trace its geometry (2000 rays, 200 directions, no cache)."""
    inputs = load_inputs(bench[0], [bench[1]], bench[2])
    graph, study = inputs.graph, inputs.study
    assert graph is not None and study is not None and inputs.environments
    env = inputs.environments[0]
    settings = GeometrySettings(2000, 7, 200)
    geometry = {}
    for pose in poses_used(graph, env):
        placed = place(graph, env, pose)
        geometry[pose] = (placed, compute_geometry(placed.kernel(), settings))
    return EnvSetup(graph, env, study, geometry)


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
def chain_setup(chain: Bench) -> EnvSetup:
    """EnvSetup of the chain bench."""
    return setup_of(chain)


@pytest.fixture
def plate_setup(plate: Bench) -> EnvSetup:
    """EnvSetup of the plate bench."""
    return setup_of(plate)


@pytest.fixture
def bench_writer() -> Writer:
    """The bench file writer (for mutated benches)."""
    return write_bench


@pytest.fixture
def chain_dicts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fresh copies of the chain graph, environment and study dictionaries."""
    return copy.deepcopy(CHAIN_GRAPH), copy.deepcopy(CHAIN_ENV), study_dict()


@pytest.fixture
def corner_setup(tmp_path: Path) -> EnvSetup:
    """EnvSetup of the corner bench."""
    return setup_of(write_bench(tmp_path / "in", copy.deepcopy(CORNER_GRAPH),
                                copy.deepcopy(CORNER_ENV), study_dict()))  # fmt: skip
