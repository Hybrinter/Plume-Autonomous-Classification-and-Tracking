"""Load the seven configuration files of the ``configs/`` folder into ``Configs``.

Non-obvious behaviour:
    - Each file is ``{"schema": "tcs-config-<name>/1", "description": ..., <keys>}``.
      Every key is required; there are no defaults in the code.
    - A file that cannot be read or is not valid JSON is rule S1; a missing key, a wrong
      type or an unknown key is S2; a value outside its range is S5; a layout that
      differs from ``fmt`` is S8 (WARN). ``Loaded.value`` is None when any ERROR was
      found, in any of the seven files.
    - A count is a whole number (``1.0`` is a wrong type, S2). Counts are at least 1,
      ``ray_seed`` is at least 0, and tolerances, steps and times are above 0.
    - ``visibility_points_per_surface`` must be ``36 k^2`` for an integer ``k >= 1``;
      the message names the nearest allowed values.
    - ``bdf2_max_step_ratio`` must be in ``[1, 1 + sqrt(2))``, the zero-stability range
      of variable-step BDF2. ``max_back_hit``, ``geometry_check_tol`` and
      ``energy_imbalance_max`` are fractions in ``(0, 1]``.

Functions:
    load_configs: read and check the seven files of one folder.

Satisfies: spec 4.4, rules S1, S2, S5, S8 (thermal simulation redesign).
"""

import math
from pathlib import Path

from ..settings import (
    ChecksConfig,
    Configs,
    GeometryConfig,
    IntegratorConfig,
    LoadsConfig,
    OrbitConfig,
    SteadyConfig,
    TransientConfig,
)
from ..types import Finding, Severity
from .fmt import is_canonical
from .load import Loaded
from .load_graph import check_schema
from .load_json import parse_json
from .load_reader import Fields, Sink

DEFAULT_CONFIG_DIR: Path = Path(__file__).resolve().parents[2] / "configs"
CONFIG_FILES: tuple[str, ...] = (
    "geometry.json",
    "loads.json",
    "steady.json",
    "integrator.json",
    "orbit.json",
    "transient.json",
    "checks.json",
)
BDF2_STABLE_RATIO = 1.0 + math.sqrt(2.0)


def _range(sink: Sink, key: str, ok: bool, rule_text: str) -> None:
    """Report an S5 finding when a value is outside its range.

    Inputs: sink (Sink); key (str); ok (bool): the value is in range; rule_text (str):
    the allowed range in words. Outputs: None.
    """
    if not ok:
        sink.add("S5", Severity.ERROR, key, f"'{key}' must be {rule_text}.")


def _count(f: Fields, key: str, minimum: int = 1) -> int:
    """Required whole number of at least ``minimum`` (S2 for a wrong type, S5 below).

    Inputs: f (Fields); key (str); minimum (int). Outputs: int (0 on a type error).
    """
    value = f.opt_integer(key, True)
    if value is None:
        return 0
    _range(f.sink, f.at(key), value >= minimum, f"a whole number of at least {minimum}")
    return value


def _positive(f: Fields, key: str) -> float:
    """Required number above 0. Inputs: f (Fields); key (str). Outputs: float."""
    value = f.opt_number(key, True)
    if value is None:
        return 0.0
    _range(f.sink, f.at(key), value > 0.0, "above 0")
    return value


def _fraction(f: Fields, key: str) -> float:
    """Required number in (0, 1]. Inputs: f (Fields); key (str). Outputs: float."""
    value = f.opt_number(key, True)
    if value is None:
        return 0.0
    _range(f.sink, f.at(key), 0.0 < value <= 1.0, "above 0 and at most 1")
    return value


def _check_points(sink: Sink, points: int) -> None:
    """S5: the visibility point count is ``36 k^2``, ``k >= 1``.

    Inputs: sink (Sink); points (int). Outputs: None.
    Notes: the nearest allowed values are ``36 k^2`` and ``36 (k + 1)^2`` with
    ``k = isqrt(points / 36)``; below 36 only 36 is named.
    """
    k = math.isqrt(max(points, 0) // 36)
    if k >= 1 and 36 * k * k == points:
        return
    near = "36" if k < 1 else f"{36 * k * k} and {36 * (k + 1) ** 2}"
    sink.add(
        "S5",
        Severity.ERROR,
        "visibility_points_per_surface",
        "visibility_points_per_surface must be 36 k^2 for an integer k >= 1 "
        f"(36, 144, 324, 576, ...); the nearest allowed: {near}.",
    )


def _geometry(f: Fields) -> GeometryConfig:
    """Read ``geometry.json``. Inputs: f (Fields). Outputs: GeometryConfig."""
    rays = _count(f, "rays_per_surface")
    seed = _count(f, "ray_seed", 0)
    directions = _count(f, "visibility_directions")
    points = f.opt_integer("visibility_points_per_surface", True)
    if points is not None:
        _check_points(f.sink, points)
    chunk = _count(f, "chunk_rays")
    return GeometryConfig(rays, seed, directions, 0 if points is None else points, chunk)


def _loads(f: Fields) -> LoadsConfig:
    """Read ``loads.json``. Inputs: f (Fields). Outputs: LoadsConfig."""
    return LoadsConfig(_count(f, "flux_steps_per_orbit"))


def _steady(f: Fields) -> SteadyConfig:
    """Read ``steady.json``. Inputs: f (Fields). Outputs: SteadyConfig."""
    return SteadyConfig(
        residual_tol_w=_positive(f, "residual_tol_w"),
        max_step_k=_positive(f, "max_step_k"),
        max_iterations=_count(f, "max_iterations"),
    )


def _integrator(f: Fields) -> IntegratorConfig:
    """Read ``integrator.json``. Inputs: f (Fields). Outputs: IntegratorConfig.

    Notes: ``bdf2_max_step_ratio`` is checked against ``[1, 1 + sqrt(2))``.
    """
    residual = _positive(f, "residual_tol_w")
    step_tol = _positive(f, "step_tol_k")
    max_step = _positive(f, "max_step_k")
    iterations = _count(f, "max_iterations_per_step")
    depth = _count(f, "max_split_depth")
    ratio = f.opt_number("bdf2_max_step_ratio", True)
    if ratio is not None:
        _range(
            f.sink,
            f.at("bdf2_max_step_ratio"),
            1.0 <= ratio < BDF2_STABLE_RATIO,
            "at least 1 and below 1 + sqrt(2) (the stability limit of variable-step BDF2)",
        )
    return IntegratorConfig(
        residual, step_tol, max_step, iterations, depth, 0.0 if ratio is None else ratio
    )


def _orbit(f: Fields) -> OrbitConfig:
    """Read ``orbit.json``. Inputs: f (Fields). Outputs: OrbitConfig."""
    return OrbitConfig(
        dt_s=_positive(f, "dt_s"), tol_k=_positive(f, "tol_k"), max_orbits=_count(f, "max_orbits")
    )


def _transient(f: Fields) -> TransientConfig:
    """Read ``transient.json``. Inputs: f (Fields). Outputs: TransientConfig."""
    return TransientConfig(
        dt_s=_positive(f, "dt_s"),
        settle_tol_k=_positive(f, "settle_tol_k"),
        settle_confirm_orbits=_count(f, "settle_confirm_orbits"),
        default_max_orbits=_count(f, "default_max_orbits"),
    )


def _checks(f: Fields) -> ChecksConfig:
    """Read ``checks.json``. Inputs: f (Fields). Outputs: ChecksConfig."""
    return ChecksConfig(
        max_back_hit=_fraction(f, "max_back_hit"),
        geometry_check_tol=_fraction(f, "geometry_check_tol"),
        energy_imbalance_max=_fraction(f, "energy_imbalance_max"),
        mean_vs_steady_warn_k=_positive(f, "mean_vs_steady_warn_k"),
        bound_tol_k=_positive(f, "bound_tol_k"),
    )


def _open(sink: Sink, path: Path, schema: str) -> Fields | None:
    """Read one file, parse it, check its layout, its schema and its description.

    Inputs: sink (Sink): findings of this file; path (Path); schema (str): the expected
    ``schema`` value.
    Outputs: Fields | None: the top-level object with ``schema`` and ``description``
    read, or None after an S1 error.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        sink.add("S1", Severity.ERROR, "(file)", f"the file cannot be read ({exc.strerror}).")
        return None
    raw, error = parse_json(text)
    if error is not None:
        sink.add("S1", Severity.ERROR, "(file)", f"the file is not valid JSON ({error}); fix it.")
        return None
    if not is_canonical(text):
        sink.add(
            "S8", Severity.WARN, "(file)", "the file is not in canonical layout; run 'fmt' on it."
        )
    f = Fields(sink, raw, "")
    check_schema(f, schema)
    f.text("description")
    return f


def _done[T](f: Fields, value: T) -> T:
    """Report unknown keys of a file and pass its record through.

    Inputs: f (Fields); value (T). Outputs: T: ``value`` unchanged.
    """
    f.done()
    return value


def load_configs(config_dir: Path) -> Loaded[Configs]:
    """Read and check the seven configuration files of one folder.

    Inputs: config_dir (Path): the folder, normally ``DEFAULT_CONFIG_DIR``.
    Outputs: Loaded[Configs]: the settings, or None when any file has an ERROR; the
    findings of all files in the order of ``CONFIG_FILES``.
    """
    sinks = {name: Sink(name) for name in CONFIG_FILES}
    opened = {
        name: _open(sink, config_dir / name, f"tcs-config-{Path(name).stem}/1")
        for name, sink in sinks.items()
    }
    fg, fl, fs, fi = (
        opened["geometry.json"],
        opened["loads.json"],
        opened["steady.json"],
        opened["integrator.json"],
    )
    fo, ft, fc = opened["orbit.json"], opened["transient.json"], opened["checks.json"]
    geometry = None if fg is None else _done(fg, _geometry(fg))
    loads = None if fl is None else _done(fl, _loads(fl))
    steady = None if fs is None else _done(fs, _steady(fs))
    integrator = None if fi is None else _done(fi, _integrator(fi))
    orbit = None if fo is None else _done(fo, _orbit(fo))
    transient = None if ft is None else _done(ft, _transient(ft))
    checks = None if fc is None else _done(fc, _checks(fc))
    findings: list[Finding] = [x for sink in sinks.values() for x in sink.findings]
    if (
        any(x.severity is Severity.ERROR for x in findings)
        or geometry is None
        or loads is None
        or steady is None
        or integrator is None
        or orbit is None
        or transient is None
        or checks is None
    ):
        return Loaded(None, tuple(findings))
    configs = Configs(geometry, loads, steady, integrator, orbit, transient, checks)
    return Loaded(configs, tuple(findings))
