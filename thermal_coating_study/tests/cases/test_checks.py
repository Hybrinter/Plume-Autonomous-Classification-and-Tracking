"""Tests of tcs.cases.checks: point references (S4) and the E rules."""

from dataclasses import replace

import numpy as np
from tcs.cases.assemble import EnvSetup
from tcs.cases.checks import e_findings, point_reference_findings, where_finding
from tcs.cases.points import grid_points
from tcs.cases.results import PointSolution
from tcs.cases.schedule import ModePlan
from tcs.cases.series import Series
from tcs.cases.steady import SteadyBranch
from tcs.inputs.env_schema import PointRef, PointSel, PointWhere
from tcs.inputs.graph_schema import NO_PROVENANCE
from tcs.types import Severity


def test_where_without_a_point_is_an_error(chain_setup: EnvSetup) -> None:
    """A where naming beta 10 of a 0/45 grid is S4 ERROR; the example is clean."""
    env, study = chain_setup.env, chain_setup.study
    assert point_reference_findings(env, study) == []
    bad = PointRef("st", PointSel(None, PointWhere(10.0, None, None)), NO_PROVENANCE)
    case = replace(env.cases[2], at=(bad,))
    env2 = replace(env, cases=(*env.cases[:2], case))
    found = point_reference_findings(env2, study)
    assert [(f.rule, f.severity) for f in found] == [("S4", Severity.ERROR)]
    points = grid_points(env, study, env.cases[0])
    finding, point = where_finding("x", "st", PointWhere(None, None, None), points)
    assert finding is not None and finding.severity is Severity.WARN
    assert point is not None and point.name == "beta+0"


def test_e_rules(chain_setup: EnvSetup) -> None:
    """E1, E2, E4 and E6 from a doctored solution; a clean one gives nothing."""
    setup = chain_setup
    point = grid_points(setup.env, setup.study, setup.env.cases[1])[0]
    plan = ModePlan("on", "off", 100.0, 5000.0, 0.04)
    temps = np.array([[300.0, 290.0, 293.15, 3.0], [400.0, 295.0, 293.15, 3.0]])
    branch = SteadyBranch(np.array([300.0, 292.0, 293.15, 3.0]), True, (), 0.0, None)
    good = Series(
        np.array([0.0, 5000.0]),
        temps,
        np.zeros((2, 0), bool),
        True,
        3,
        0.001,
        1e-6,
        np.array([301.0, 292.5, 0.0, 0.0]),
        np.array([0.1, 0.1, 0.0, 0.0]),
        None,
    )
    sol = PointSolution(point, "az93", (branch,), good, None, plan, 0.0, 410000.0)
    names, outputs = ("a", "b", "sink", "space"), (0, 1)
    assert e_findings(setup.env, "bol", setup.env.cases[1], [sol], names, outputs,
                      setup.graph, setup.study) == []  # fmt: skip
    bad = replace(good, converged=False, imbalance=0.01, t_mean_k=np.array([310.0, 292.0, 0, 0]))
    hot = replace(bad, temps_k=np.array([[300.0, 290.0, 0, 3.0], [1200.0, 295.0, 0, 3.0]]))
    sol = replace(sol, series=hot)
    rules = [f.rule for f in e_findings(setup.env, "bol", setup.env.cases[1], [sol], names,
                                        outputs, setup.graph, setup.study)]  # fmt: skip
    assert rules == ["E1", "E2", "E4", "E6"]
    failed = replace(sol, error="step failed", branches=())
    rules = [f.rule for f in e_findings(setup.env, "bol", setup.env.cases[1], [failed], names,
                                        outputs, setup.graph, setup.study)]  # fmt: skip
    assert rules == ["E2"]
