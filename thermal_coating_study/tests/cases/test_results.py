"""Tests of tcs.cases.results: rows, picks and histories."""

import numpy as np
from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.points import grid_points
from tcs.cases.results import (
    PointSolution,
    RowContext,
    case_rows,
    final_temps,
    history_of,
    pick_point,
)
from tcs.cases.steady import steady_branches
from tcs.inputs.env_schema import Pick
from tcs.resolve.exchange import Life


def _solutions(setup: EnvSetup) -> tuple[list, dict]:  # type: ignore[type-arg]
    """Steady solutions of the chain case 'st' (betas 0 and 45, every coating)."""
    asm = Assembler(setup)
    case = setup.env.cases[0]
    points = grid_points(setup.env, setup.study, case)
    sols = {}
    for point in points:
        for coating in setup.study.coatings:
            prob = asm.problem(point.cond, coating, Life.BOL, False)
            sols[(point.name, coating.id)] = PointSolution(
                point, coating.id, steady_branches(prob), None, None, prob.plan, 0.0, 410000.0
            )
    return points, sols


def test_rows_order_and_values(chain_setup: EnvSetup) -> None:
    """Coating, point, node order; limits and margins; steady rows have no rate."""
    setup = chain_setup
    points, sols = _solutions(setup)
    asm = Assembler(setup)
    limits = {n.id: n.limits for n in setup.graph.nodes}
    ctx = RowContext("bench", "bol", setup.env.cases[0], asm.names, asm.outputs, limits, False)
    coatings = [c.id for c in setup.study.coatings]
    rows = case_rows(ctx, coatings, points, sols)
    assert len(rows) == len(coatings) * 2 * 2
    assert [(r.coating, r.point, r.node) for r in rows[:4]] == [
        (coatings[0], "beta+0", "a"), (coatings[0], "beta+0", "b"),
        (coatings[0], "beta+45", "a"), (coatings[0], "beta+45", "b"),
    ]  # fmt: skip
    a = rows[0]
    assert abs(a.t_steady_c - 80.0) < 1e-6 and a.max_rate_c_per_min is None  # type: ignore[operator]
    assert a.limit_hot_c == 70.0 and abs(a.margin_hot_k + 10.0) < 1e-6  # type: ignore[operator]
    assert rows[1].limit_hot_c is None and a.q_mount_mean_w is not None
    point, fallback = pick_point(points, rows, Pick.MIN_HOT_MARGIN)
    assert point is not None and point.name == "beta+0" and not fallback
    assert np.allclose(final_temps(sols[("beta+0", coatings[0])])[:2], [353.15, 333.15])
    assert history_of(asm.names, asm.outputs, list(sols.values())) is None


def test_pick_fallback_without_limits(chain_setup: EnvSetup) -> None:
    """Without a cold limit the cold pick takes the lowest minimum and says so."""
    setup = chain_setup
    points, sols = _solutions(setup)
    asm = Assembler(setup)
    ctx = RowContext("bench", "bol", setup.env.cases[0], asm.names, asm.outputs, {}, False)
    rows = case_rows(ctx, ["az93"], points, sols)
    point, fallback = pick_point(points, rows, Pick.MIN_COLD_MARGIN)
    assert fallback and point is not None and point.name == "beta+0"
