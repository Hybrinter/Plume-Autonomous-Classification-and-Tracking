"""Derived numbers of the example graph."""

import math
from pathlib import Path

import pytest
from tcs.inputs.derive import (
    conductor_g_w_per_k,
    graph_totals,
    node_heat_capacity_j_per_k,
    node_mass_kg,
    parts_g_w_per_k,
    shape_area_m2,
)
from tcs.inputs.graph_schema import Graph
from tcs.inputs.load import load_graph
from tcs.inputs.shape_schema import Cylinder, CylinderSide, Direction, TiltedRect

ROOT = Path(__file__).resolve().parents[2]


def _graph() -> Graph:
    """The installed example graph."""
    graph = load_graph(ROOT / "graphs" / "baseline.json").value
    assert graph is not None
    return graph


def test_totals() -> None:
    """Total mass, heat capacity and power per mode."""
    totals = graph_totals(_graph())
    assert totals.mass_kg == pytest.approx(6.1, abs=1e-9)
    assert totals.c_j_per_k == pytest.approx(4856.34, abs=0.005)
    assert totals.power_w["imaging"] == pytest.approx(50.0)
    assert totals.power_w["idle"] == pytest.approx(11.1111111)
    assert totals.power_w["heater"] == pytest.approx(27.7777778)


def test_node_from_size() -> None:
    """A size_m plate weighs density x volume."""
    graph = _graph()
    kick = [n for n in graph.nodes if n.id == "kick_stbd"][0]
    assert node_mass_kg(kick, graph.materials) == pytest.approx(0.2 * 0.15 * 0.0125 * 2700 + 0.1475)
    expected_c = 1.0125 * 896.0 + 0.0725 * 385.0 + 0.075 * 600.0
    assert node_heat_capacity_j_per_k(kick, graph.materials) == pytest.approx(expected_c)


def test_conductances() -> None:
    """Series parts with count in parallel and bars of k A / L."""
    graph = _graph()
    conds = {c.id: c for c in graph.conductors}
    assert conductor_g_w_per_k(conds["backstop_port"], graph.materials) == pytest.approx(
        0.739483, abs=5e-7
    )
    assert conductor_g_w_per_k(conds["port_plate"], graph.materials) == pytest.approx(
        0.987192, abs=5e-7
    )
    assert parts_g_w_per_k(conds["backstop_port"], graph.materials) == pytest.approx(
        (1.2, 5.01, 3.13125)
    )


def test_areas() -> None:
    """Areas of a tilted rectangle and a cylinder."""
    tilted = TiltedRect((0.0, 0.0, 0.0), (0.3, 0.0, 0.4), (0.0, 2.0, 0.0))
    assert shape_area_m2(tilted) == pytest.approx(1.0)
    cyl = Cylinder((0.0, 0.0, 0.0), Direction("+x", (1.0, 0.0, 0.0)), 0.1, 0.5, CylinderSide.OUT)
    assert shape_area_m2(cyl) == pytest.approx(2.0 * math.pi * 0.1 * 0.5)
