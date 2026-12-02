"""Tests of tcs.geometry.place: poses, placement, near surfaces, holes, sky regions."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from tcs.geometry.place import (
    FOOTPRINT_ID,
    SurfaceKind,
    kernel_regions,
    kernel_shape,
    place,
    placed_shapes,
)
from tcs.geometry.shapes import CylinderSide, ShapeKind, shape_center, shape_normal, surface_area
from tcs.geometry.sky import RegionShape
from tcs.inputs.env_schema import Environment
from tcs.inputs.graph_schema import Graph, Pose, Rotation
from tcs.inputs.load import load_environment, load_graph
from tcs.inputs.shape_schema import Cylinder, Direction
from tcs.inputs.shape_schema import CylinderSide as WrittenSide

ROOT = Path(__file__).resolve().parents[2]


def _graph() -> Graph:
    """The installed example graph."""
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    assert graph is not None
    return graph


def _env(name: str) -> Environment:
    """An installed example environment."""
    env = load_environment(ROOT / "environments" / f"{name}.json").value
    assert env is not None
    return env


def _flat_normal(geom_shape: object) -> np.ndarray:
    """Normal of a placed flat shape."""
    return shape_normal(geom_shape)  # type: ignore[arg-type]


def test_operating_pose_is_as_written() -> None:
    """In the operating pose on-facility the site frame equals the body frame."""
    placed = place(_graph(), _env("on_facility"), "operating")
    port = placed.surfaces[placed.index("port_outer")]
    assert port.kind is SurfaceKind.PAYLOAD and port.node == "kick_port_rest"
    assert np.allclose(_flat_normal(port.surface.shape), [0.0, -1.0, 0.0])
    assert np.allclose(shape_center(port.surface.shape), [0.0, -0.075, 0.075])
    assert len(port.surface.holes) == 1
    assert surface_area(port.surface) == pytest.approx(0.2 * 0.15 - 0.1 * 0.09)


def test_near_surfaces_are_receive_only_with_finish() -> None:
    """Near surfaces come last, receive only, with their finish; payload surfaces keep theirs."""
    placed = place(_graph(), _env("on_facility"), "operating")
    kinds = [p.kind for p in placed.surfaces]
    assert kinds[-2:] == [SurfaceKind.NEAR, SurfaceKind.NEAR]
    plate = placed.surfaces[placed.index("pc_plate")]
    assert plate.surface.receive_only and plate.finish == "pc_plate" and plate.node == "facility"
    assert placed.surfaces[placed.index("port_outer")].finish == "silver_teflon_10mil"
    assert placed.surfaces[placed.index("jetson_outer")].finish == "pcb_conformal"
    assert not any(p.surface.receive_only for p in placed.surfaces if p.kind is SurfaceKind.PAYLOAD)


def test_stowed_pose_turns_the_group_about_its_pivot() -> None:
    """Stowed turns the imaging group 90 deg about y through the motor axis."""
    placed = place(_graph(), _env("on_facility"), "stowed")
    front = placed.surfaces[placed.index("vis_front")].surface.shape
    assert np.allclose(_flat_normal(front), [1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(shape_center(front), [0.06625, -0.025, 0.075], atol=1e-12)
    port = placed.surfaces[placed.index("port_outer")].surface.shape
    assert np.allclose(shape_center(port), [0.0, -0.075, 0.075])


def test_holes_move_with_their_own_node() -> None:
    """The lens-front holes of asm_front follow the stowed turn."""
    placed = place(_graph(), _env("on_facility"), "stowed")
    asm = placed.surfaces[placed.index("asm_front")].surface
    vis = placed.surfaces[placed.index("vis_front")].surface.shape
    assert np.allclose(shape_center(asm.holes[0]), shape_center(vis))


def test_moves_apply_in_order() -> None:
    """Two moves of one group: about y then about z is not about z then about y."""
    graph = _graph()
    y = Rotation("imaging", Direction("y", (0.0, 1.0, 0.0)), (0.0, 0.0, 0.0), 90.0)
    z = Rotation("imaging", Direction("z", (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0), 90.0)
    poses = dict(graph.poses)
    poses["yz"] = Pose("yz", (y, z), graph.poses["operating"].prov)
    poses["zy"] = Pose("zy", (z, y), graph.poses["operating"].prov)
    g2 = dataclasses.replace(graph, poses=poses)
    env = _env("on_facility")
    n_yz = _flat_normal(place(g2, env, "yz").surfaces[0].surface.shape)
    n_zy = _flat_normal(place(g2, env, "zy").surfaces[0].surface.shape)
    assert np.allclose(n_yz, [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(n_zy, [1.0, 0.0, 0.0], atol=1e-12)


def test_placement_rotates_then_shifts_the_payload_only() -> None:
    """A half turn about z and a shift move payload surfaces and the footprint, not near ones."""
    env = _env("on_facility")
    rot = Rotation(None, Direction("z", (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0), 180.0)
    moved = dataclasses.replace(
        env, placement=dataclasses.replace(env.placement, origin_m=(0.01, 0.0, 0.0), rotate=(rot,))
    )
    shapes = placed_shapes(_graph(), moved, "operating")
    assert np.allclose(_flat_normal(shapes["port_outer"]), [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(shape_center(shapes["port_outer"]), [0.01, 0.075, 0.075], atol=1e-12)
    assert np.allclose(shape_center(shapes[FOOTPRINT_ID]), [0.01, 0.0, 0.0], atol=1e-12)
    assert np.allclose(shape_center(shapes["pc_plate"]), [0.0, 0.0, 0.0])


def test_footprint_becomes_the_hole_of_the_carrier_plate() -> None:
    """pc_plate is masked by the mount footprint: area minus 0.2 x 0.15 m."""
    placed = place(_graph(), _env("on_facility"), "operating")
    plate = placed.surfaces[placed.index("pc_plate")].surface
    assert surface_area(plate) == pytest.approx(0.241 * 0.445 - 0.2 * 0.15)


def test_cylinder_shape() -> None:
    """A written cylinder becomes a kernel cylinder with a unit axis."""
    written = Cylinder((0.0, 0.0, 0.1), Direction("+x", (1.0, 0.0, 0.0)), 0.02, 0.1, WrittenSide.IN)
    shape = kernel_shape(written)
    assert shape.kind is ShapeKind.CYLINDER
    assert shape.side is CylinderSide.IN
    assert np.allclose(shape.axis, [1.0, 0.0, 0.0])


def test_unknown_pose_raises() -> None:
    """An unknown pose is a ValueError that names it."""
    with pytest.raises(ValueError, match="nope"):
        place(_graph(), _env("on_facility"), "nope")


def test_kernel_regions() -> None:
    """Caps and patches convert with radians and unit toward vectors."""
    regions = kernel_regions(_env("on_facility"))
    assert regions[0].shape is RegionShape.PATCH
    assert regions[0].az_rad == pytest.approx((math.radians(190.0), math.radians(350.0)))
    assert regions[1].shape is RegionShape.CAP
    assert np.allclose(regions[1].toward, [0.0, -1.0, 0.0])
    assert regions[1].half_angle_rad == pytest.approx(math.radians(60.0))
    assert regions[2].shape is RegionShape.PATCH
    assert regions[2].el_rad == pytest.approx((math.radians(-45.0), math.radians(-16.0)))
    assert kernel_regions(_env("transfer")) == ()
