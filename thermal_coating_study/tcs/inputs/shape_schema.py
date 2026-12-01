"""Data classes of the four written surface shapes and of directions (spec 5.5).

Non-obvious behaviour:
    - Surfaces keep the shape exactly as written. ``Shape`` is a tagged union of
      ``AlignedRect``, ``TiltedRect``, ``Disc`` and ``Cylinder``; each has a ``kind``
      property (``ShapeKind``) so a consumer can branch with ``if / elif`` on the enum.
    - A ``Direction`` keeps the axis name as written (``"+y"``, or ``"y"`` for a pose
      axis) and the vector it stands for. A written vector is kept as written, not
      normalised; rule G1 checks it later.
    - ``Coord`` is the value of ``x_m`` / ``y_m`` / ``z_m`` of an aligned rectangle: a
      number (the plane) or a ``(lo, hi)`` span.

Satisfies: spec 5.5 (thermal tool redesign).
"""

import enum
from dataclasses import dataclass

Vec3 = tuple[float, float, float]
Coord = float | tuple[float, float]


@dataclass(slots=True, frozen=True)
class Direction:
    """A direction written as an axis name or as a vector.

    Inputs:
        axis (str | None): the axis name as written (``"+x"``, ``"-z"``, ``"y"``), or
            None when a vector was written.
        vector (Vec3): the vector; for an axis name the unit vector of that axis.
    Notes: an unsigned axis name (``"y"``) means the positive axis.
    """

    axis: str | None
    vector: Vec3


class ShapeKind(enum.Enum):
    """The four written forms of a surface (spec 5.5)."""

    ALIGNED_RECT = "ALIGNED_RECT"
    TILTED_RECT = "TILTED_RECT"
    DISC = "DISC"
    CYLINDER = "CYLINDER"


class CylinderSide(enum.Enum):
    """Which side of a cylinder emits: ``out`` (a barrel) or ``in`` (a bore)."""

    OUT = "OUT"
    IN = "IN"


@dataclass(slots=True, frozen=True)
class AlignedRect:
    """Rectangle in a plane normal to a body axis.

    Inputs:
        normal (Direction): signed axis name of the emitting side.
        x_m, y_m, z_m (Coord): one is a number (the plane), two are spans.
    """

    normal: Direction
    x_m: Coord
    y_m: Coord
    z_m: Coord

    @property
    def kind(self) -> ShapeKind:
        """Shape kind. Outputs: ShapeKind.ALIGNED_RECT."""
        return ShapeKind.ALIGNED_RECT


@dataclass(slots=True, frozen=True)
class TiltedRect:
    """Rectangle at any orientation.

    Inputs:
        corner_m (Vec3): one corner.
        edge_u_m, edge_v_m (Vec3): the two edges from that corner; normal = u x v.
    """

    corner_m: Vec3
    edge_u_m: Vec3
    edge_v_m: Vec3

    @property
    def kind(self) -> ShapeKind:
        """Shape kind. Outputs: ShapeKind.TILTED_RECT."""
        return ShapeKind.TILTED_RECT


@dataclass(slots=True, frozen=True)
class Disc:
    """Flat disc.

    Inputs: center_m (Vec3); normal (Direction); radius_m (float).
    """

    center_m: Vec3
    normal: Direction
    radius_m: float

    @property
    def kind(self) -> ShapeKind:
        """Shape kind. Outputs: ShapeKind.DISC."""
        return ShapeKind.DISC


@dataclass(slots=True, frozen=True)
class Cylinder:
    """Curved surface of a cylinder (no end caps).

    Inputs:
        center_m (Vec3): centre of the axis segment.
        axis (Direction): axis direction; the length runs half each way from the centre.
        radius_m, length_m (float): radius and length.
        side (CylinderSide): emitting side.
    """

    center_m: Vec3
    axis: Direction
    radius_m: float
    length_m: float
    side: CylinderSide

    @property
    def kind(self) -> ShapeKind:
        """Shape kind. Outputs: ShapeKind.CYLINDER."""
        return ShapeKind.CYLINDER


Shape = AlignedRect | TiltedRect | Disc | Cylinder
