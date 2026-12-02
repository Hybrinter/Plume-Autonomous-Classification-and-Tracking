"""Environment schema: region kinds."""

from tcs.inputs.env_schema import SkyCap, SkyKind, SkyPatch
from tcs.inputs.shape_schema import Direction


def test_region_kinds() -> None:
    """Cap and patch report their kinds."""
    cap = SkyCap(Direction("+y", (0.0, 1.0, 0.0)), 60.0)
    patch = SkyPatch((10.0, 170.0), (0.0, 90.0))
    assert cap.kind is SkyKind.CAP and patch.kind is SkyKind.PATCH
