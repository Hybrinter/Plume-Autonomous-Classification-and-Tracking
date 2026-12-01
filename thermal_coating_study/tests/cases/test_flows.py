"""Tests of tcs.cases.flows: flow rows of the chain and of the sunlit plate."""

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.flows import node_temps_c, point_flows
from tcs.cases.points import grid_points
from tcs.cases.results import PointSolution
from tcs.cases.steady import steady_branches
from tcs.report.tables import FlowKind
from tcs.resolve.exchange import Life


def _sol(setup: EnvSetup, case: int) -> tuple[Assembler, PointSolution]:
    """Steady solution of the first point of a case, first coating."""
    asm = Assembler(setup)
    point = grid_points(setup.env, setup.study, setup.env.cases[case])[0]
    coating = setup.study.coatings[0]
    prob = asm.problem(point.cond, coating, Life.BOL, False)
    sol = PointSolution(point, coating.id, steady_branches(prob), None, None, prob.plan,
                        0.0, 410000.0)  # fmt: skip
    return asm, sol


def test_chain_flows(chain_setup: EnvSetup) -> None:
    """10 W through both conductors and the mount; one power row."""
    asm, sol = _sol(chain_setup, 0)
    rows = point_flows(asm, sol, chain_setup.study.coatings[0], Life.BOL)
    by = {(r.kind, r.id): r for r in rows}
    for key in ((FlowKind.CONDUCTOR, "ab"), (FlowKind.CONDUCTOR, "mount")):
        assert abs(by[key].mean_w - 10.0) < 1e-6 and by[key].min_w == by[key].max_w
    power = by[(FlowKind.POWER, "a")]
    assert power.a == "a" and power.b is None and abs(power.mean_w - 10.0) < 1e-9
    temps = node_temps_c(asm, sol)
    assert abs(temps["a"][0] - 80.0) < 1e-6 and temps["a"][0] == temps["a"][2]


def test_plate_flows_balance(plate_setup: EnvSetup) -> None:
    """Per-surface absorbed solar equals the net flow of the surface to space."""
    asm, sol = _sol(plate_setup, 0)
    rows = point_flows(asm, sol, plate_setup.study.coatings[0], Life.BOL)
    solar = [r for r in rows if r.kind is FlowKind.ENV_SOLAR]
    space = [r for r in rows if r.kind is FlowKind.SURFACE_NET_TO_SPACE]
    assert [(r.id, r.a, r.b) for r in solar] == [("face", "pl", None)]
    assert [(r.id, r.a, r.b) for r in space] == [("face", "pl", "space")]
    assert abs(solar[0].mean_w - space[0].mean_w) < 1e-6 * solar[0].mean_w
