"""Data classes of a case file (``cases/<name>.json``, schema ``tcs-cases/1``).

A case file lists what is solved: bound cases, repeating orbits and transients. Each
case is one point. The environment files describe only the place.

Non-obvious behaviour:
    - Temperatures are kelvin (``uniform_c`` -> ``Start.uniform_k``); ``duration_h`` is
      kept in seconds (``CaseDef.duration_s``).
    - A field that a kind does not use is None. A transient with ``like`` leaves the point
      fields it does not write None; ``resolve_cases`` fills them from its ``like`` case.
      ``like`` is a load-time copy, not a run-time dependency (``references``).
    - When a transient writes its own ``schedule`` it does not take ``duty`` from its
      ``like`` case: a duty belongs to the schedule it was written for.
    - Orientation (free environments): the directions in the local orbital (LVLH) frame
      to which the +x and the +z axis of the site frame point. LVLH as in ``tcs.types``:
      +x ram, -x wake, +y starboard, -y port, +z nadir, -z zenith (right-handed,
      +y = z cross x). The rotation of an orientation sends site directions to LVLH,
      ``d_lvlh = R d_site``, so column 0 of ``R`` is the LVLH direction of site +x and
      column 2 that of site +z. ``orientation_index`` finds that ``R`` among the 24
      matrices of ``tcs.orbit.axis_aligned_rotations()``; ``orientation_of`` is the
      inverse.
    - A relative ``state_file`` is relative to the folder of the case file
      (``state_file_path``).

Classes: CaseKind, LvlhDirection, Orientation, StartKind, Start, Settle, CaseDef,
CaseFile. Functions: orientation_index, orientation_of, hot_betas, resolve_cases,
same_point, references, state_file_path.

Satisfies: spec 3.3, 4.1 (thermal tool redesign).
"""

import dataclasses
import enum
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..orbit import axis_aligned_rotations
from ..types import Attitude, Life
from .graph_schema import Provenance


class CaseKind(enum.Enum):
    """Kinds of a case: two bound cases, a repeating orbit and a transient."""

    BOUND_HOT = "BOUND_HOT"
    BOUND_COLD = "BOUND_COLD"
    ORBIT = "ORBIT"
    TRANSIENT = "TRANSIENT"


class LvlhDirection(enum.Enum):
    """The six axis directions of the LVLH frame (file words in lower case)."""

    RAM = "RAM"
    WAKE = "WAKE"
    STARBOARD = "STARBOARD"
    PORT = "PORT"
    NADIR = "NADIR"
    ZENITH = "ZENITH"


LVLH_VECTORS: dict[LvlhDirection, tuple[float, float, float]] = {
    LvlhDirection.RAM: (1.0, 0.0, 0.0),
    LvlhDirection.WAKE: (-1.0, 0.0, 0.0),
    LvlhDirection.STARBOARD: (0.0, 1.0, 0.0),
    LvlhDirection.PORT: (0.0, -1.0, 0.0),
    LvlhDirection.NADIR: (0.0, 0.0, 1.0),
    LvlhDirection.ZENITH: (0.0, 0.0, -1.0),
}
ORIENTATION_COUNT = 24


@dataclass(slots=True, frozen=True)
class Orientation:
    """Orientation of the site frame in a free environment.

    Inputs: x (LvlhDirection): where site +x points; z (LvlhDirection): where site +z
        points.
    Notes: the two must be perpendicular (rule S5); +y follows from the right-hand rule.
    """

    x: LvlhDirection
    z: LvlhDirection


def _direction_of(column: tuple[float, float, float]) -> LvlhDirection:
    """LVLH direction of a unit axis vector.

    Inputs: column (tuple[float, float, float]): a signed unit axis.
    Outputs: LvlhDirection. Notes: raises ValueError for a vector that is not an axis.
    """
    for direction, vector in LVLH_VECTORS.items():
        if vector == column:
            return direction
    raise ValueError(f"{column} is not an LVLH axis")


def orientation_index(orientation: Orientation) -> int | None:
    """Index of an orientation in ``axis_aligned_rotations()``.

    Inputs: orientation (Orientation).
    Outputs: int | None: 0 to 23, the matrix whose columns 0 and 2 are the LVLH vectors
        of ``x`` and ``z``; None when the two directions are not perpendicular.
    """
    x = np.array(LVLH_VECTORS[orientation.x])  # np.ndarray[float64, (3,)]
    z = np.array(LVLH_VECTORS[orientation.z])  # np.ndarray[float64, (3,)]
    if float(np.dot(x, z)) != 0.0:
        return None
    rotations = axis_aligned_rotations()  # np.ndarray[float64, (24, 3, 3)]
    for index in range(rotations.shape[0]):
        if np.array_equal(rotations[index][:, 0], x) and np.array_equal(rotations[index][:, 2], z):
            return index
    return None


def orientation_of(index: int) -> Orientation:
    """Orientation of an index of ``axis_aligned_rotations()`` (for reports).

    Inputs: index (int): 0 to 23.
    Outputs: Orientation. Notes: raises ValueError outside 0 to 23.
    """
    if not 0 <= index < ORIENTATION_COUNT:
        raise ValueError(f"orientation {index}: use 0 to 23")
    matrix = axis_aligned_rotations()[index]  # np.ndarray[float64, (3, 3)]
    x = (float(matrix[0, 0]), float(matrix[1, 0]), float(matrix[2, 0]))
    z = (float(matrix[0, 2]), float(matrix[1, 2]), float(matrix[2, 2]))
    return Orientation(_direction_of(x), _direction_of(z))


class StartKind(enum.Enum):
    """Start forms of a transient: uniform, a state file, or the end of another case."""

    UNIFORM = "UNIFORM"
    STATE_FILE = "STATE_FILE"
    END_OF = "END_OF"


@dataclass(slots=True, frozen=True)
class Start:
    """Start state of a transient.

    Inputs: kind (StartKind); uniform_k (float | None): UNIFORM, kelvin;
        state_file (str | None), default_k (float | None): STATE_FILE (path as written,
        temperature of a node the file does not hold, kelvin); end_of (str | None):
        END_OF, the id of an ``orbit`` or ``transient`` case of the same file.
    """

    kind: StartKind
    uniform_k: float | None
    state_file: str | None
    default_k: float | None
    end_of: str | None


@dataclass(slots=True, frozen=True)
class Settle:
    """The ``until_settled`` stop rule.

    Inputs: reference (str): id of an ``orbit`` case with the same point;
        max_orbits (int | None): None for ``transient.default_max_orbits`` of the configs.
    """

    reference: str
    max_orbits: int | None


@dataclass(slots=True, frozen=True)
class CaseDef:
    """One case of a case file.

    Inputs:
        id, title (str); kind (CaseKind);
        environment, pose (str | None): None only on a transient that takes them by ``like``;
        attitude (Attitude | None): station environments;
        orientation (Orientation | None): free environments;
        mode (str | None): bounds, a power mode of the graph or ``off``;
        beta_search_deg (tuple[float, ...] | None): ``bound_hot``;
        beta_deg (float | None): ``bound_hot`` (one value), ``orbit``, ``transient``;
        flux, schedule (str | None); duty (float | None): None for the schedule's duty;
        life (Life | None): ``orbit``, ``transient``;
        like (str | None): ``transient``, id of an ``orbit`` case;
        start (Start | None): ``transient``;
        duration_s (float | None), duration_orbits (int | None),
        until_settled (Settle | None): the stop form of a transient, exactly one set;
        history (bool): ``transient``, write the full history;
        heatflow (bool): bounds and ``orbit``, write a heat-flow page;
        prov (Provenance).
    """

    id: str
    title: str
    kind: CaseKind
    environment: str | None
    pose: str | None
    attitude: Attitude | None
    orientation: Orientation | None
    mode: str | None
    beta_search_deg: tuple[float, ...] | None
    beta_deg: float | None
    flux: str | None
    schedule: str | None
    duty: float | None
    life: Life | None
    like: str | None
    start: Start | None
    duration_s: float | None
    duration_orbits: int | None
    until_settled: Settle | None
    history: bool
    heatflow: bool
    prov: Provenance


@dataclass(slots=True, frozen=True)
class CaseFile:
    """A whole case file.

    Inputs: source (Path): the path it was read from (only the name when read from
        text); name (str): equal to the file stem (rule S9); description (str): "" when
        left out; cases (tuple[CaseDef, ...]) in file order.
    """

    source: Path
    name: str
    description: str
    cases: tuple[CaseDef, ...]


POINT_FIELDS: tuple[str, ...] = (
    "environment", "pose", "attitude", "orientation", "beta_deg", "flux", "schedule", "duty",
    "life",
)  # fmt: skip


def hot_betas(case: CaseDef) -> tuple[float, ...]:
    """Betas of a hot bound: the search list, or the single ``beta_deg``.

    Inputs: case (CaseDef). Outputs: tuple[float, ...]; empty for a case without beta.
    """
    if case.beta_search_deg is not None:
        return case.beta_search_deg
    return () if case.beta_deg is None else (case.beta_deg,)


def _resolved(case: CaseDef, base: CaseDef) -> CaseDef:
    """A transient with the point fields it does not write taken from ``base``.

    Inputs: case (CaseDef): the transient; base (CaseDef): its ``like`` case.
    Outputs: CaseDef. Notes: ``duty`` is taken only when the transient keeps the schedule.
    """
    duty = case.duty
    if duty is None and case.schedule is None:
        duty = base.duty
    return dataclasses.replace(
        case,
        environment=case.environment if case.environment is not None else base.environment,
        pose=case.pose if case.pose is not None else base.pose,
        attitude=case.attitude if case.attitude is not None else base.attitude,
        orientation=case.orientation if case.orientation is not None else base.orientation,
        beta_deg=case.beta_deg if case.beta_deg is not None else base.beta_deg,
        flux=case.flux if case.flux is not None else base.flux,
        schedule=case.schedule if case.schedule is not None else base.schedule,
        duty=duty,
        life=case.life if case.life is not None else base.life,
    )


def resolve_cases(case_file: CaseFile) -> tuple[CaseDef, ...]:
    """Cases with every ``like`` applied (spec 4.1).

    Inputs: case_file (CaseFile): a file that passed validation.
    Outputs: tuple[CaseDef, ...] in file order.
    Notes: a ``like`` that names no ``orbit`` case of the file leaves the case as written
    (validation reports it).
    """
    orbits = {c.id: c for c in case_file.cases if c.kind is CaseKind.ORBIT}
    result: list[CaseDef] = []
    for case in case_file.cases:
        base = orbits.get(case.like) if case.like is not None else None
        result.append(case if base is None else _resolved(case, base))
    return tuple(result)


type PointKey = tuple[
    str | None,
    str | None,
    Attitude | None,
    Orientation | None,
    float | None,
    str | None,
    str | None,
    float | None,
    Life | None,
]


def _point(case: CaseDef) -> PointKey:
    """The point fields of a case, in the order of ``POINT_FIELDS``.

    Inputs: case (CaseDef). Outputs: PointKey.
    """
    return (
        case.environment, case.pose, case.attitude, case.orientation, case.beta_deg,
        case.flux, case.schedule, case.duty, case.life,
    )  # fmt: skip


def same_point(a: CaseDef, b: CaseDef) -> bool:
    """True when two resolved cases solve the same point.

    Inputs: a, b (CaseDef): resolved cases.
    Outputs: bool: environment, pose, attitude, orientation, beta, flux set, schedule,
        duty and life are equal (duty compared as written; None is the schedule's duty).
    """
    return _point(a) == _point(b)


def references(case: CaseDef) -> tuple[str, ...]:
    """Ids of the cases that must be solved before this one.

    Inputs: case (CaseDef).
    Outputs: tuple[str, ...]: ``start.end_of`` and ``until_settled.reference``, in that
        order; ``like`` is not included (it is applied when the file is read).
    """
    found: list[str] = []
    if case.start is not None and case.start.end_of is not None:
        found.append(case.start.end_of)
    if case.until_settled is not None:
        found.append(case.until_settled.reference)
    return tuple(found)


def state_file_path(case_file: CaseFile, start: Start) -> Path:
    """Path of the state file of a ``state_file`` start.

    Inputs: case_file (CaseFile); start (Start): of kind STATE_FILE.
    Outputs: Path: an absolute path as written; a relative one joined to the folder of
        the case file. Notes: raises ValueError for a start without ``state_file``.
    """
    if start.state_file is None:
        raise ValueError("the start has no state_file")
    path = Path(start.state_file)
    return path if path.is_absolute() else case_file.source.parent / path
