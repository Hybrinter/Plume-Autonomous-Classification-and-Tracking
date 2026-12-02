"""Tests of the regime and applicable-limit rule (spec 3.4, 5.9) on the example graph's nodes."""

from pathlib import Path

import pytest
from tcs.inputs.graph_schema import NO_PROVENANCE, Graph, Limits
from tcs.inputs.load import load_graph
from tcs.report.limits import (
    ApplicableLimits,
    LimitKind,
    Regime,
    all_limits,
    applicable_limits,
    has_limit,
    margins,
    parse_regime,
    regime_of,
    regime_word,
)
from tcs.types import c_to_k

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def limits() -> dict[str, Limits | None]:
    """Limits of the example graph's nodes by id."""
    graph: Graph | None = load_graph(ROOT / "graphs" / "baseline.json").value
    assert graph is not None
    return {node.id: node.limits for node in graph.nodes}


SURVIVAL = Regime.SURVIVAL
OPERATING = Regime.OPERATING


def test_survival_regime(limits: dict[str, Limits | None]) -> None:
    """In the survival regime only survival limits apply."""
    camera = applicable_limits(limits["vis_camera"], SURVIVAL)
    assert camera == ApplicableLimits(c_to_k(-25.0), c_to_k(60.0))
    assert applicable_limits(limits["jetson"], SURVIVAL) == ApplicableLimits(None, None)
    stator = applicable_limits(limits["motor_stator"], SURVIVAL)
    assert stator == ApplicableLimits(c_to_k(-30.0), None)


def test_operating_regime(limits: dict[str, Limits | None]) -> None:
    """In the operating regime operating limits apply."""
    camera = applicable_limits(limits["vis_camera"], OPERATING)
    assert camera == ApplicableLimits(c_to_k(-5.0), c_to_k(45.0))
    assert applicable_limits(limits["jetson"], OPERATING) == ApplicableLimits(
        c_to_k(-20.0), c_to_k(90.0)
    )


def test_survival_only_node(limits: dict[str, Limits | None]) -> None:
    """The lenses fall back to survival limits in the operating regime."""
    for regime in Regime:
        lens = applicable_limits(limits["swir_lens"], regime)
        assert lens == ApplicableLimits(c_to_k(-20.0), c_to_k(60.0))


def test_mixed_sides() -> None:
    """Operating regime: survival limit only on a side without an operating limit."""
    lim = Limits(250.0, None, 320.0, 340.0, None, NO_PROVENANCE)
    assert applicable_limits(lim, OPERATING) == ApplicableLimits(250.0, 320.0)
    assert applicable_limits(lim, SURVIVAL) == ApplicableLimits(250.0, 340.0)
    hot_only = Limits(None, None, 320.0, None, None, NO_PROVENANCE)
    assert applicable_limits(hot_only, OPERATING) == ApplicableLimits(None, 320.0)
    assert applicable_limits(hot_only, SURVIVAL) == ApplicableLimits(None, None)


def test_node_without_limits(limits: dict[str, Limits | None]) -> None:
    """A node without limits has none in any regime and draws none."""
    assert limits["plate"] is None
    for regime in Regime:
        assert applicable_limits(None, regime) == ApplicableLimits(None, None)
    assert all_limits(None) == ()
    assert not has_limit(None)


def test_all_limits_and_has_limit(limits: dict[str, Limits | None]) -> None:
    """Every limit a node has, in fixed order."""
    kinds = [v.kind for v in all_limits(limits["vis_camera"])]
    assert kinds == list(LimitKind)
    assert [v.kind for v in all_limits(limits["kick_port_jetson"])] == [LimitKind.HOT_OPERATING]
    assert has_limit(limits["kick_port_jetson"])


def test_regime_of() -> None:
    """Schedule or mode 'off' is survival; anything else is operating."""
    assert regime_of("off") is SURVIVAL
    assert regime_of("idle") is OPERATING
    assert regime_of("imaging") is OPERATING
    assert regime_of(None) is OPERATING


def test_regime_words() -> None:
    """Regime file words round trip; an unknown word is refused."""
    assert [regime_word(r) for r in Regime] == ["operating", "survival"]
    for regime in Regime:
        assert parse_regime(regime_word(regime)) is regime
    with pytest.raises(ValueError):
        parse_regime("OPERATING")


def test_margins() -> None:
    """Margins are differences."""
    assert margins(-10.0, 50.0, ApplicableLimits(-20.0, 45.0)) == (10.0, -5.0)
    assert margins(-10.0, 50.0, ApplicableLimits(None, None)) == (None, None)
