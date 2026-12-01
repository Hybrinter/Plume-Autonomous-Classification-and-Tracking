"""Tests of tcs.cases.points on the installed example."""

from pathlib import Path

import pytest
from tcs.cases.points import (
    at_points,
    dependency_levels,
    grid_points,
    matches,
    needed_cases,
    quick_env,
    reduce_values,
    static_points,
    transient_point,
)
from tcs.inputs.env_schema import Environment, PointWhere
from tcs.inputs.load import load_environment, load_study
from tcs.inputs.study_schema import Study

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def study() -> Study:
    """The installed study."""
    value = load_study(ROOT / "study.json").value
    assert value is not None
    return value


def _env(name: str) -> Environment:
    """An installed environment."""
    value = load_environment(ROOT / "environments" / f"{name}.json").value
    assert value is not None
    return value


def _case(env: Environment, case_id: str):  # type: ignore[no-untyped-def]
    """A case by id."""
    return next(c for c in env.cases if c.id == case_id)


def test_grid_names_and_order(study: Study) -> None:
    """Station grid: beta then duty; free grid: 24 orientations first."""
    env = _env("on_facility")
    pts = grid_points(env, study, _case(env, "steady_hot"))
    assert len(pts) == 65 and pts[0].name == "beta-75_duty000" and pts[1].name == "beta-75_duty025"
    assert pts[0].duty == 0.0 and pts[0].orientation is None
    hot = grid_points(env, study, _case(env, "hot"))
    assert hot[0].name == "beta-75" and hot[0].duty is None and hot[0].cond.duty == 0.5
    free = _env("transfer")
    pts = grid_points(free, study, _case(free, "steady_cold"))
    assert len(pts) == 120 and pts[0].name == "att00_beta-75" and pts[5].name == "att01_beta-75"


def test_startup_keeps_its_own_schedule(study: Study) -> None:
    """R4: startup names 'imaging', so it takes duty 0.5, not the duty 0 of its 'at'."""
    env = _env("on_facility")
    src = [p for p in grid_points(env, study, _case(env, "duty")) if p.name == "beta+75_duty000"]
    point = transient_point(env, _case(env, "startup"), study, src[0])
    assert point.name == "run" and point.cond.schedule == "imaging" and point.cond.duty == 0.5
    assert point.cond.beta_deg == 75 and point.cond.flux == "hot"
    power_loss = transient_point(env, _case(env, "power_loss"), study, src[0])
    assert power_loss.cond.schedule == "off" and power_loss.cond.duty is None


def test_at_points_of_a_free_environment(study: Study) -> None:
    """orbit_cold inherits orientation and beta; name att07_beta-45."""
    env = _env("transfer")
    src = [
        p for p in grid_points(env, study, _case(env, "steady_cold")) if p.name == "att07_beta-45"
    ]
    (point,) = at_points(_case(env, "orbit_cold"), study, src * 2)
    assert point.name == "att07_beta-45" and point.cond.pose == "stowed"
    assert point.cond.schedule == "off"


def test_matches_and_static_points(study: Study) -> None:
    """where matches stated fields; static points exist only without a pick."""
    env = _env("on_facility")
    pts = grid_points(env, study, _case(env, "duty"))
    found = [p for p in pts if matches(p, PointWhere(75.0, 0.0, None))]
    assert [p.name for p in found] == ["beta+75_duty000"]
    assert not [p for p in pts if matches(p, PointWhere(30.0, None, None))]
    startup = static_points(env, study, "startup")
    assert startup is not None and startup[0].cond.beta_deg == 75
    assert static_points(env, study, "power_loss") is None


def test_levels_and_only() -> None:
    """Transients depend on sweeps; --only adds the dependencies."""
    env = _env("on_facility")
    levels = dependency_levels(env, needed_cases(env, None))
    assert [c.id for c in levels[1]] == ["power_loss", "power_loss_hot", "power_on", "startup"]
    assert needed_cases(env, ["power_on"]) == ["off_operating", "power_on"]


def test_quick_reduction() -> None:
    """First, middle and last value, plus values a where names."""
    assert reduce_values((1.0, 2.0, 3.0, 4.0, 5.0), set()) == (1.0, 3.0, 5.0)
    assert reduce_values((1.0, 2.0, 3.0, 4.0, 5.0), {2.0}) == (1.0, 2.0, 3.0, 5.0)
    env = quick_env(_env("on_facility"))
    assert _case(env, "hot").beta_deg == (-75, 0, 75)
    assert _case(env, "duty").duty == (0.0, 0.5, 1.0)
