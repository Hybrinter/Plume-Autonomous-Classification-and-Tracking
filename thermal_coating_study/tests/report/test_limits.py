"""Tests of the applicable-limit rule (spec 5.7) on the example graph's nodes."""

from pathlib import Path

import pytest
from tcs.inputs.graph_schema import Graph, Limits
from tcs.inputs.load import load_graph
from tcs.report.limits import (
    ApplicableLimits,
    LimitKind,
    all_limits,
    applicable_limits,
    has_limit,
    is_off_schedule,
    margins,
)
from tcs.types import c_to_k

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def limits() -> dict[str, Limits | None]:
    """Limits of the example graph's nodes by id."""
    graph: Graph | None = load_graph(ROOT / "graphs" / "baseline.json").value
    assert graph is not None
    return {node.id: node.limits for node in graph.nodes}


def test_unpowered_case(limits: dict[str, Limits | None]) -> None:
    """In an off case only survival limits apply."""
    camera = applicable_limits(limits["vis_camera"], schedule_off=True)
    assert camera == ApplicableLimits(c_to_k(-25.0), c_to_k(60.0))
    assert applicable_limits(limits["jetson"], True) == ApplicableLimits(None, None)
    assert applicable_limits(limits["motor_stator"], True) == ApplicableLimits(c_to_k(-30.0), None)


def test_powered_case(limits: dict[str, Limits | None]) -> None:
    """In a powered case operating limits apply."""
    camera = applicable_limits(limits["vis_camera"], schedule_off=False)
    assert camera == ApplicableLimits(c_to_k(-5.0), c_to_k(45.0))
    assert applicable_limits(limits["jetson"], False) == ApplicableLimits(
        c_to_k(-20.0), c_to_k(90.0)
    )


def test_survival_only_node(limits: dict[str, Limits | None]) -> None:
    """The lenses fall back to survival limits in a powered case."""
    for powered in (False, True):
        lens = applicable_limits(limits["swir_lens"], schedule_off=not powered)
        assert lens == ApplicableLimits(c_to_k(-20.0), c_to_k(60.0))


def test_node_without_limits(limits: dict[str, Limits | None]) -> None:
    """A node without limits has none in any case and draws none."""
    assert limits["plate"] is None
    assert applicable_limits(None, True) == ApplicableLimits(None, None)
    assert applicable_limits(None, False) == ApplicableLimits(None, None)
    assert all_limits(None) == ()
    assert not has_limit(None)


def test_all_limits_and_has_limit(limits: dict[str, Limits | None]) -> None:
    """Every limit a node has, in fixed order."""
    kinds = [v.kind for v in all_limits(limits["vis_camera"])]
    assert kinds == list(LimitKind)
    assert [v.kind for v in all_limits(limits["kick_port_jetson"])] == [LimitKind.HOT_OPERATING]
    assert has_limit(limits["kick_port_jetson"])


def test_off_schedule_and_margins() -> None:
    """Only the schedule 'off' is unpowered; margins are differences."""
    assert is_off_schedule("off")
    assert not is_off_schedule("idle")
    assert not is_off_schedule(None)
    assert margins(-10.0, 50.0, ApplicableLimits(-20.0, 45.0)) == (10.0, -5.0)
    assert margins(-10.0, 50.0, ApplicableLimits(None, None)) == (None, None)
