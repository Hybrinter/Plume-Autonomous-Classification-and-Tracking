"""Case records: orientation names, like, same point, references and state file paths."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from tcs.inputs.case_schema import (
    LVLH_VECTORS,
    CaseDef,
    CaseFile,
    CaseKind,
    LvlhDirection,
    Orientation,
    Start,
    StartKind,
    hot_betas,
    orientation_index,
    orientation_of,
    references,
    resolve_cases,
    same_point,
    state_file_path,
)
from tcs.inputs.load import load_cases
from tcs.orbit import axis_aligned_rotations
from tcs.types import Attitude, Life, c_to_k

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "cases" / "baseline.json"


def _installed() -> CaseFile:
    """The installed case file."""
    loaded = load_cases(BASELINE)
    assert loaded.value is not None
    return loaded.value


def _by_id(cases: tuple[CaseDef, ...], case_id: str) -> CaseDef:
    """The case with this id."""
    return next(c for c in cases if c.id == case_id)


@pytest.mark.parametrize("index", range(24))
def test_orientation_round_trip(index: int) -> None:
    """Every index gives an orientation that maps back to the same index."""
    assert orientation_index(orientation_of(index)) == index


@pytest.mark.parametrize("index", range(24))
def test_orientation_matrix_columns(index: int) -> None:
    """Columns 0 and 2 of the matrix are the LVLH vectors of the named directions."""
    matrix = axis_aligned_rotations()[index]
    orientation = orientation_of(index)
    assert np.array_equal(matrix[:, 0], np.array(LVLH_VECTORS[orientation.x]))
    assert np.array_equal(matrix[:, 2], np.array(LVLH_VECTORS[orientation.z]))
    y = np.cross(matrix[:, 2], matrix[:, 0])
    assert np.array_equal(matrix[:, 1], y)


def test_orientation_names() -> None:
    """Index 0 is the identity: site +x to ram and +z to nadir; ram is LVLH +x."""
    assert orientation_of(0) == Orientation(LvlhDirection.RAM, LvlhDirection.NADIR)
    assert LVLH_VECTORS[LvlhDirection.RAM] == (1.0, 0.0, 0.0)
    assert LVLH_VECTORS[LvlhDirection.STARBOARD] == (0.0, 1.0, 0.0)
    assert LVLH_VECTORS[LvlhDirection.NADIR] == (0.0, 0.0, 1.0)
    found = {orientation_of(k) for k in range(24)}
    assert len(found) == 24


def test_orientation_not_perpendicular() -> None:
    """Parallel or opposite directions have no index."""
    assert orientation_index(Orientation(LvlhDirection.RAM, LvlhDirection.WAKE)) is None
    assert orientation_index(Orientation(LvlhDirection.NADIR, LvlhDirection.NADIR)) is None


def test_orientation_of_out_of_range() -> None:
    """An index outside 0 to 23 raises."""
    with pytest.raises(ValueError):
        orientation_of(24)


def test_resolve_set_duration_transient() -> None:
    """A set-duration transient takes the fields it does not write from its like case."""
    resolved = resolve_cases(_installed())
    loss = _by_id(resolved, "of_power_loss")
    assert loss.environment == "on_facility" and loss.pose == "operating"
    assert loss.attitude is Attitude.XVV_POS and loss.orientation is None
    assert loss.beta_deg == 0.0 and loss.flux == "low_olr" and loss.life is Life.BOL
    assert loss.schedule == "off" and loss.duty is None
    assert [c.id for c in resolved] == [c.id for c in _installed().cases]


def test_resolve_until_settled_is_same_point() -> None:
    """An until_settled transient has the point of its reference."""
    resolved = resolve_cases(_installed())
    settle = _by_id(resolved, "of_imaging_settle")
    hot = _by_id(resolved, "of_imaging_hot")
    assert same_point(settle, hot)
    assert settle.duty == 0.5
    assert not same_point(settle, dataclasses.replace(hot, beta_deg=60.0))
    assert not same_point(settle, dataclasses.replace(hot, life=Life.BOL))


def test_resolve_drops_duty_with_new_schedule() -> None:
    """A transient that writes its own schedule does not take the duty of its like case."""
    case_file = _installed()
    loss = _by_id(case_file.cases, "of_power_loss")
    changed = dataclasses.replace(loss, like="of_imaging_hot")
    cases = tuple(changed if c.id == loss.id else c for c in case_file.cases)
    resolved = resolve_cases(dataclasses.replace(case_file, cases=cases))
    assert _by_id(resolved, "of_power_loss").duty is None
    assert _by_id(resolved, "of_power_loss").beta_deg == 75.0


def test_references() -> None:
    """end_of and until_settled are references; like is not."""
    cases = _installed().cases
    assert references(_by_id(cases, "of_power_loss")) == ("of_idle_cold",)
    assert references(_by_id(cases, "of_imaging_settle")) == ("of_imaging_hot",)
    assert references(_by_id(cases, "of_imaging_hot")) == ()


def test_hot_betas() -> None:
    """The search list of a hot bound, or its single beta."""
    hot = _by_id(_installed().cases, "of_hot_bound")
    assert hot_betas(hot) == tuple(float(b) for b in range(-75, 76, 15))
    single = dataclasses.replace(hot, beta_search_deg=None, beta_deg=30.0)
    assert hot_betas(single) == (30.0,)
    assert hot.kind is CaseKind.BOUND_HOT


def test_state_file_path() -> None:
    """A relative state file is relative to the case file folder; an absolute one is kept."""
    case_file = CaseFile(Path("/work/cases/run.json"), "run", "", ())
    relative = Start(StartKind.STATE_FILE, None, "states/end.json", c_to_k(0.0), None)
    absolute = Start(StartKind.STATE_FILE, None, "/data/end.json", c_to_k(0.0), None)
    assert state_file_path(case_file, relative) == Path("/work/cases/states/end.json")
    assert state_file_path(case_file, absolute) == Path("/data/end.json")
    with pytest.raises(ValueError):
        state_file_path(case_file, Start(StartKind.UNIFORM, 293.15, None, None, None))
