"""Data classes of an environment file (``environments/<name>.json``, schema ``tcs-env/1``).

An environment file describes a place only: near surfaces, boundary and diffusion nodes,
sky regions, the mount and the poses that can occur there. What is solved is in the
case files.

Non-obvious behaviour:
    - Temperatures are kelvin (``temp_c`` -> ``BoundaryTemp.temps_k``).
    - ``BoundaryTemp.temps_k`` is keyed by ``Side`` (file keys ``high`` and ``low``).
      Other keys written under ``temp_c`` are kept by name in ``other_keys`` so that
      rule S4 can report them; they are not a load failure.
    - ``poses`` is None when the file leaves it out (every pose of the graph can occur).
    - A sky region is a tagged union: ``SkyCap`` or ``SkyPatch``, each with a ``kind``
      property (``SkyKind``).

Classes: AttitudeKind, AttitudeSpec, Placement, EnvMount, EnvNodeKind, BoundaryTemp,
EnvNode, SkyKind, SkyCap, SkyPatch, SkyRegion, ReferenceLoads, Environment.

Satisfies: spec 5.1, 5.4 (thermal tool redesign).
"""

import enum
from dataclasses import dataclass

from ..types import Attitude, Side
from .graph_schema import ConductorDef, Finish, Provenance, Rotation, Surface
from .shape_schema import Direction, Vec3


class AttitudeKind(enum.Enum):
    """``station``: site fixed to the station; ``free``: each case names one orientation."""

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
    """``boundary``: fixed temperature per side; ``diffusion``: floats."""

    BOUNDARY = "BOUNDARY"
    DIFFUSION = "DIFFUSION"


@dataclass(slots=True, frozen=True)
class BoundaryTemp:
    """Temperatures of a boundary node.

    Inputs: temps_k (dict[Side, float]): kelvin per side; other_keys (tuple[str, ...]):
        keys of ``temp_c`` that are not a side (rule S4); prov (Provenance).
    """

    temps_k: dict[Side, float]
    other_keys: tuple[str, ...]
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
        flux (str): flux-set id of the study.
        attitude (Attitude | None): station attitude, when written as a name.
        orientation (int | None): orientation index, when written as a number.
        beta_deg (tuple[float, ...]); prov (Provenance).
    """

    flux: str
    attitude: Attitude | None
    orientation: int | None
    beta_deg: tuple[float, ...]
    prov: Provenance


@dataclass(slots=True, frozen=True)
class Environment:
    """A whole environment file.

    Inputs:
        source (str): file name it was read from; name, description, frame (str);
        attitude (AttitudeSpec); poses (tuple[str, ...] | None): graph poses that can
        occur here, None for every pose; placement (Placement); mount (EnvMount | None);
        finishes (dict[str, Finish]); nodes (tuple[EnvNode, ...]);
        conductors (tuple[ConductorDef, ...]); sky (tuple[SkyRegion, ...]);
        reference_loads (ReferenceLoads | None).
    Notes: an omitted ``placement`` is the identity at the origin.
    """

    source: str
    name: str
    description: str
    frame: str
    attitude: AttitudeSpec
    poses: tuple[str, ...] | None
    placement: Placement
    mount: EnvMount | None
    finishes: dict[str, Finish]
    nodes: tuple[EnvNode, ...]
    conductors: tuple[ConductorDef, ...]
    sky: tuple[SkyRegion, ...]
    reference_loads: ReferenceLoads | None
