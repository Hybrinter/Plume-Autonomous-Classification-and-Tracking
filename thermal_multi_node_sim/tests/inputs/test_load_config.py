"""Configuration files: installed values, layout, and the S1, S2, S5, S8 rules."""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
from tcs.inputs.fmt import format_json, is_canonical
from tcs.inputs.load_config import CONFIG_FILES, DEFAULT_CONFIG_DIR, load_configs
from tcs.settings import (
    ChecksConfig,
    Configs,
    GeometryConfig,
    IntegratorConfig,
    LoadsConfig,
    OrbitConfig,
    SteadyConfig,
    TransientConfig,
)
from tcs.types import Severity

EXPECTED = Configs(
    geometry=GeometryConfig(
        rays_per_surface=800000,
        ray_seed=20261125,
        visibility_directions=8000,
        visibility_points_per_surface=576,
        chunk_rays=8192,
    ),
    loads=LoadsConfig(flux_steps_per_orbit=1440),
    steady=SteadyConfig(residual_tol_w=1e-6, max_step_k=30.0, max_iterations=400),
    integrator=IntegratorConfig(
        residual_tol_w=1e-6,
        step_tol_k=1e-10,
        max_step_k=30.0,
        max_iterations_per_step=40,
        max_split_depth=8,
        bdf2_max_step_ratio=2.0,
    ),
    orbit=OrbitConfig(dt_s=5.0, tol_k=0.001, max_orbits=2000),
    transient=TransientConfig(
        dt_s=15.0, settle_tol_k=0.1, settle_confirm_orbits=2, default_max_orbits=200
    ),
    checks=ChecksConfig(
        max_back_hit=0.001,
        geometry_check_tol=0.01,
        energy_imbalance_max=1e-3,
        mean_vs_steady_warn_k=3.0,
        bound_tol_k=0.01,
    ),
)

OUT_OF_RANGE: list[tuple[str, str, float | int]] = [
    ("geometry", "rays_per_surface", 0),
    ("geometry", "ray_seed", -1),
    ("geometry", "visibility_directions", 0),
    ("geometry", "visibility_points_per_surface", 0),
    ("geometry", "chunk_rays", 0),
    ("loads", "flux_steps_per_orbit", 0),
    ("steady", "residual_tol_w", 0.0),
    ("steady", "max_step_k", -1.0),
    ("steady", "max_iterations", 0),
    ("integrator", "residual_tol_w", -1e-6),
    ("integrator", "step_tol_k", 0.0),
    ("integrator", "max_step_k", 0.0),
    ("integrator", "max_iterations_per_step", 0),
    ("integrator", "max_split_depth", 0),
    ("integrator", "bdf2_max_step_ratio", 0.5),
    ("orbit", "dt_s", 0.0),
    ("orbit", "tol_k", -0.001),
    ("orbit", "max_orbits", 0),
    ("transient", "dt_s", -15.0),
    ("transient", "settle_tol_k", 0.0),
    ("transient", "settle_confirm_orbits", 0),
    ("transient", "default_max_orbits", 0),
    ("checks", "max_back_hit", 1.5),
    ("checks", "geometry_check_tol", 0.0),
    ("checks", "energy_imbalance_max", 2.0),
    ("checks", "mean_vs_steady_warn_k", 0.0),
    ("checks", "bound_tol_k", -0.01),
]


def _copy(tmp_path: Path) -> Path:
    """Copy the installed configs/ folder into a temporary folder."""
    target = tmp_path / "configs"
    shutil.copytree(DEFAULT_CONFIG_DIR, target)
    return target


def _edit(folder: Path, name: str, key: str, value: object) -> None:
    """Set (or with value None, remove) one key of a file, keeping canonical layout."""
    path = folder / f"{name}.json"
    data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    if value is None:
        del data[key]
    else:
        data[key] = value
    path.write_text(format_json(data), encoding="utf-8")


def _rules(folder: Path) -> list[tuple[str, str]]:
    """Rule and object of every finding of a folder."""
    return [(f.rule, f.obj) for f in load_configs(folder).findings]


def test_installed_files_load_with_spec_values() -> None:
    """The installed files load without findings and hold the values of spec 4.4."""
    loaded = load_configs(DEFAULT_CONFIG_DIR)
    assert loaded.findings == ()
    assert loaded.value == EXPECTED


@pytest.mark.parametrize("name", CONFIG_FILES)
def test_installed_files_are_canonical(name: str) -> None:
    """Every installed configuration file is in canonical layout."""
    assert is_canonical((DEFAULT_CONFIG_DIR / name).read_text(encoding="utf-8"))


def test_every_key_has_a_range_test() -> None:
    """The out-of-range table names every field of every record."""
    named = {(file, key) for file, key, _ in OUT_OF_RANGE}
    e = EXPECTED
    records = (e.geometry, e.loads, e.steady, e.integrator, e.orbit, e.transient, e.checks)
    for name, record in zip(CONFIG_FILES, records, strict=True):
        for field in dataclasses.fields(record):
            assert (name.removesuffix(".json"), field.name) in named


@pytest.mark.parametrize(("name", "key", "value"), OUT_OF_RANGE)
def test_out_of_range_is_s5(tmp_path: Path, name: str, key: str, value: float | int) -> None:
    """A value outside its range is one S5 ERROR and no value."""
    folder = _copy(tmp_path)
    _edit(folder, name, key, value)
    loaded = load_configs(folder)
    assert [(f.rule, f.obj) for f in loaded.findings] == [("S5", f"{name}.json:{key}")]
    assert loaded.findings[0].severity is Severity.ERROR
    assert loaded.value is None


@pytest.mark.parametrize(
    ("name", "key", "value"),
    [
        ("geometry", "visibility_points_per_surface", 500),
        ("integrator", "bdf2_max_step_ratio", 2.5),
        ("checks", "max_back_hit", 0.0),
    ],
)
def test_named_limits_are_s5(tmp_path: Path, name: str, key: str, value: float | int) -> None:
    """500 points, a BDF2 ratio of 2.5 and a zero back-hit fraction are S5."""
    folder = _copy(tmp_path)
    _edit(folder, name, key, value)
    assert _rules(folder) == [("S5", f"{name}.json:{key}")]


def test_edges_of_ranges_are_accepted(tmp_path: Path) -> None:
    """A ratio of 1, a fraction of 1, a seed of 0 and 36 points are allowed."""
    folder = _copy(tmp_path)
    _edit(folder, "integrator", "bdf2_max_step_ratio", 1.0)
    _edit(folder, "checks", "max_back_hit", 1.0)
    _edit(folder, "geometry", "ray_seed", 0)
    _edit(folder, "geometry", "visibility_points_per_surface", 36)
    assert load_configs(folder).findings == ()


def test_missing_key_is_s2(tmp_path: Path) -> None:
    """A missing key is an S2 ERROR and no value."""
    folder = _copy(tmp_path)
    _edit(folder, "orbit", "tol_k", None)
    loaded = load_configs(folder)
    assert [(f.rule, f.obj) for f in loaded.findings] == [("S2", "orbit.json:tol_k")]
    assert loaded.value is None


def test_unknown_key_is_s2(tmp_path: Path) -> None:
    """An unknown key is an S2 ERROR."""
    folder = _copy(tmp_path)
    _edit(folder, "steady", "max_iter", 10)
    assert _rules(folder) == [("S2", "steady.json:max_iter")]


def test_wrong_type_is_s2(tmp_path: Path) -> None:
    """A count written as a float and a number written as a string are S2."""
    folder = _copy(tmp_path)
    _edit(folder, "loads", "flux_steps_per_orbit", 1440.0)
    _edit(folder, "orbit", "dt_s", "5")
    assert _rules(folder) == [("S2", "loads.json:flux_steps_per_orbit"), ("S2", "orbit.json:dt_s")]


def test_wrong_schema_is_s2(tmp_path: Path) -> None:
    """A schema of another file is an S2 ERROR."""
    folder = _copy(tmp_path)
    _edit(folder, "orbit", "schema", "tcs-config-transient/1")
    assert _rules(folder) == [("S2", "orbit.json:schema")]


def test_missing_file_is_s1(tmp_path: Path) -> None:
    """A missing file is an S1 ERROR and no value."""
    folder = _copy(tmp_path)
    (folder / "checks.json").unlink()
    loaded = load_configs(folder)
    assert [(f.rule, f.obj) for f in loaded.findings] == [("S1", "checks.json:(file)")]
    assert loaded.value is None


def test_bad_json_is_s1(tmp_path: Path) -> None:
    """A file that is not JSON is an S1 ERROR."""
    folder = _copy(tmp_path)
    (folder / "loads.json").write_text("{", encoding="utf-8")
    assert _rules(folder) == [("S1", "loads.json:(file)")]


def test_layout_is_s8_warning(tmp_path: Path) -> None:
    """A non-canonical layout is an S8 WARN and the value still loads."""
    folder = _copy(tmp_path)
    path = folder / "steady.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8"))), encoding="utf-8")
    loaded = load_configs(folder)
    assert [(f.rule, f.severity) for f in loaded.findings] == [("S8", Severity.WARN)]
    assert loaded.value == EXPECTED
