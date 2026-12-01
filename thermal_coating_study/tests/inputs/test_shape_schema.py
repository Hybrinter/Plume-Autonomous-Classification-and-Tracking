"""Shape schema: every shape class reports its kind."""

from tcs.inputs.shape_schema import (
    AlignedRect,
    Cylinder,
    CylinderSide,
    Direction,
    Disc,
    ShapeKind,
    TiltedRect,
)

PLUS_Z = Direction("+z", (0.0, 0.0, 1.0))


def test_shape_kinds() -> None:
    """Each shape class reports its own kind."""
    origin = (0.0, 0.0, 0.0)
    assert AlignedRect(PLUS_Z, (0.0, 1.0), (0.0, 1.0), 0.0).kind is ShapeKind.ALIGNED_RECT
    assert TiltedRect(origin, origin, origin).kind is ShapeKind.TILTED_RECT
    assert Disc(origin, PLUS_Z, 1.0).kind is ShapeKind.DISC
    assert Cylinder(origin, PLUS_Z, 1.0, 1.0, CylinderSide.OUT).kind is ShapeKind.CYLINDER
