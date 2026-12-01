"""Data classes of an environment file (``environments/<name>.json``, schema ``tcs-env/1``).

Non-obvious behaviour:
    - Temperatures are kelvin (``temp_c`` -> ``BoundaryTemp.temps_k``, ``uniform_c`` ->
      ``Start.uniform_k``); ``duration_h`` is stored in seconds.
    - ``BoundaryTemp.temps_k`` is keyed by flux-set id (``hot``, ``cold``); which keys
      must be present follows from ``study.json`` (rule S4 on the combination).
    - A case keeps grid values as tuples whether the file wrote a number or a list
      (``beta_deg``, ``duty``, ``orientations``) and ``at`` as a tuple whether the file
      wrote one object or a list. An empty tuple means "not stated" (inherit through
      ``at``). A transient has at most one of each (loader rule S2).
    - ``PointSel`` is the point selector of ``at`` (``where`` / ``pick``), of
      ``time_charts`` entries and of ``heatflow`` entries; ``PointRef`` adds the case.
    - A sky region is a tagged union: ``SkyCap`` or ``SkyPatch``, each with a ``kind``
      property (``SkyKind``).
    - ``Start`` with kind ``STEADY`` is what an omitted ``start`` means.

Satisfies: spec 5.4, 5.7 (thermal tool redesign).
"""

import enum
from dataclasses import dataclass

from ..types import Attitude
from .graph_schema import ConductorDef, FixedFinish, Provenance, Rotation, Surface
from .shape_schema import Direction, Vec3


class AttitudeKind(enum.Enum):
    """``station``: site fixed to the station; ``free``: 24 orientations are swept."""

    STATION = "STATION"
    FREE = "FREE"


@dataclass(slots=True, frozen=True)
class AttitudeSpec:
    """The ``attitude`` block.

    Inputs: kind (AttitudeKind); set (str | None): ``axis_aligned_24`` for free;
        prov (Provenance).
    """

    kind: AttitudeKind
    set: str | None
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Placement:
    """How the payload body frame sits in the site frame.

    Inputs: origin_m (Vec3); rotate (tuple[Rotation, ...]) applied in order;
        prov (Provenance).
    """

    origin_m: Vec3
    rotate: tuple[Rotation, ...]
    prov: Provenance


@dataclass(slots=True, frozen=True)
class EnvMount:
    """Conductance from the payload's mount node to an environment node.

    Inputs: to (str); g_w_per_k (float); prov (Provenance).
    """

    to: str
    g_w_per_k: float
    prov: Provenance


class EnvNodeKind(enum.Enum):
    """``boundary``: fixed temperature per flux set; ``diffusion``: floats."""

    BOUNDARY = "BOUNDARY"
    DIFFUSION = "DIFFUSION"


@dataclass(slots=True, frozen=True)
class BoundaryTemp:
    """Temperatures of a boundary node.

    Inputs: temps_k (dict[str, float]): kelvin per flux-set id; prov (Provenance).
    """

    temps_k: dict[str, float]
    prov: Provenance


@dataclass(slots=True, frozen=True)
class EnvNode:
    """An environment node.

    Inputs:
        id (str); label (str | None); kind (EnvNodeKind);
        view_xy (tuple[int, int] | None);
        temp (BoundaryTemp | None): set for a boundary node only;
        heat_capacity_j_per_k (float | None): set for a diffusion node only;
        surfaces (tuple[Surface, ...]): near surfaces in the site frame;
        prov (Provenance): node-level tag/src/note.
    """

    id: str
    label: str | None
    kind: EnvNodeKind
    view_xy: tuple[int, int] | None
    temp: BoundaryTemp | None
    heat_capacity_j_per_k: float | None
    surfaces: tuple[Surface, ...]
    prov: Provenance


class SkyKind(enum.Enum):
    """Sky region shapes: ``cap`` and ``patch``."""

    CAP = "CAP"
    PATCH = "PATCH"


@dataclass(slots=True, frozen=True)
class SkyCap:
    """All directions within ``half_angle_deg`` of ``toward`` (station axes).

    Inputs: toward (Direction); half_angle_deg (float).
    """

    toward: Direction
    half_angle_deg: float

    @property
    def kind(self) -> SkyKind:
        """Region kind. Outputs: SkyKind.CAP."""
        return SkyKind.CAP


@dataclass(slots=True, frozen=True)
class SkyPatch:
    """Azimuth and elevation ranges (azimuth from +x toward +y; elevation toward -z).

    Inputs: az_deg, el_deg (tuple[float, float]): ``(lo, hi)`` ranges.
    """

    az_deg: tuple[float, float]
    el_deg: tuple[float, float]

    @property
    def kind(self) -> SkyKind:
        """Region kind. Outputs: SkyKind.PATCH."""
        return SkyKind.PATCH


SkyShape = SkyCap | SkyPatch


@dataclass(slots=True, frozen=True)
class SkyRegion:
    """A blocked region of the sky, tied to a boundary node.

    Inputs: id (str); node (str); region (SkyShape); prov (Provenance).
    """

    id: str
    node: str
    region: SkyShape
    prov: Provenance


@dataclass(slots=True, frozen=True)
class ReferenceLoads:
    """Points at which the resolved graph lists reference loads.

    Inputs:
        flux (str): flux-set id.
        attitude (Attitude | None): station attitude, when written as a name.
        orientation (int | None): orientation index, when written as a number.
        beta_deg (tuple[float, ...]); prov (Provenance).
    """

    flux: str
    attitude: Attitude | None
    orientation: int | None
    beta_deg: tuple[float, ...]
    prov: Provenance


class CaseKind(enum.Enum):
    """The three case kinds."""

    STEADY_SWEEP = "STEADY_SWEEP"
    CYCLIC_SWEEP = "CYCLIC_SWEEP"
    TRANSIENT = "TRANSIENT"


class Pick(enum.Enum):
    """Point picked by margin (file: ``min_hot_margin`` / ``min_cold_margin``)."""

    MIN_HOT_MARGIN = "MIN_HOT_MARGIN"
    MIN_COLD_MARGIN = "MIN_COLD_MARGIN"


@dataclass(slots=True, frozen=True)
class PointWhere:
    """A point named by value; a field not written is None.

    Inputs: beta_deg (float | None); duty (float | None); orientation (int | None).
    """

    beta_deg: float | None
    duty: float | None
    orientation: int | None


@dataclass(slots=True, frozen=True)
class PointSel:
    """A point selector: by value or by pick; exactly one is set.

    Inputs: pick (Pick | None); where (PointWhere | None).
    """

    pick: Pick | None
    where: PointWhere | None


@dataclass(slots=True, frozen=True)
class PointRef:
    """A point of a named case (``at`` entries and ``heatflow`` entries).

    Inputs: case (str); sel (PointSel); prov (Provenance): optional note.
    """

    case: str
    sel: PointSel
    prov: Provenance


class StartKind(enum.Enum):
    """Initial condition of a transient; STEADY is an omitted ``start``."""

    STEADY = "STEADY"
    END_OF_AT = "END_OF_AT"
    UNIFORM = "UNIFORM"
    STATE_FILE = "STATE_FILE"


@dataclass(slots=True, frozen=True)
class Start:
    """Initial condition.

    Inputs: kind (StartKind); uniform_k (float | None); state_file (str | None);
        default_k (float | None): for nodes missing from a state file.
    """

    kind: StartKind
    uniform_k: float | None
    state_file: str | None
    default_k: float | None


STEADY_START = Start(StartKind.STEADY, None, None, None)


@dataclass(slots=True, frozen=True)
class Case:
    """A case to solve.

    Inputs:
        id (str); title (str | None); kind (CaseKind);
        pose, flux, schedule (str | None): None inherits through ``at``;
        attitude (Attitude | None);
        beta_deg, duty (tuple[float, ...]); orientations (tuple[int, ...]);
        at (tuple[PointRef, ...]);
        time_charts (tuple[PointSel, ...]): cyclic sweeps only;
        start (Start): transients; STEADY when omitted;
        duration_s (float | None), duration_orbits (int | None): transients, one set;
        prov (Provenance): optional note/src/tag.
    """

    id: str
    title: str | None
    kind: CaseKind
    pose: str | None
    attitude: Attitude | None
    flux: str | None
    schedule: str | None
    beta_deg: tuple[float, ...]
    duty: tuple[float, ...]
    orientations: tuple[int, ...]
    at: tuple[PointRef, ...]
    time_charts: tuple[PointSel, ...]
    start: Start
    duration_s: float | None
    duration_orbits: int | None
    prov: Provenance


@dataclass(slots=True, frozen=True)
class BarSpec:
    """A coating-comparison bar chart.

    Inputs: id (str); title (str | None); hot_cases, cold_cases (tuple[str, ...]);
        prov (Provenance).
    """

    id: str
    title: str | None
    hot_cases: tuple[str, ...]
    cold_cases: tuple[str, ...]
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Environment:
    """A whole environment file.

    Inputs:
        source (str): file name it was read from; name, description, frame (str);
        attitude (AttitudeSpec); placement (Placement); mount (EnvMount | None);
        finishes (dict[str, FixedFinish]); nodes (tuple[EnvNode, ...]);
        conductors (tuple[ConductorDef, ...]); sky (tuple[SkyRegion, ...]);
        reference_loads (ReferenceLoads | None); cases (tuple[Case, ...]);
        bars (tuple[BarSpec, ...]); heatflow (tuple[PointRef, ...]).
    Notes: an omitted ``placement`` is the identity at the origin.
    """

    source: str
    name: str
    description: str
    frame: str
    attitude: AttitudeSpec
    placement: Placement
    mount: EnvMount | None
    finishes: dict[str, FixedFinish]
    nodes: tuple[EnvNode, ...]
    conductors: tuple[ConductorDef, ...]
    sky: tuple[SkyRegion, ...]
    reference_loads: ReferenceLoads | None
    cases: tuple[Case, ...]
    bars: tuple[BarSpec, ...]
    heatflow: tuple[PointRef, ...]
