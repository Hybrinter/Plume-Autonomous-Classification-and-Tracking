"""Tests of tcs.cases.steady: analytic steady states."""

import math

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.points import grid_points
from tcs.cases.steady import steady_branches
from tcs.resolve.exchange import Life
from tcs.types import SIGMA_W_PER_M2_K4


def test_chain_steady_is_exact(chain_setup: EnvSetup) -> None:
    """Two conductances in series to a 20 C boundary: 80 C and 60 C, 10 W to the mount."""
    setup = chain_setup
    point = grid_points(setup.env, setup.study, setup.env.cases[0])[0]
    prob = Assembler(setup).problem(point.cond, setup.study.coatings[0], Life.BOL, False)
    (br,) = steady_branches(prob)
    assert br.converged
    assert abs(br.temps_k[0] - (293.15 + 60.0)) < 1e-6
    assert abs(br.temps_k[1] - (293.15 + 40.0)) < 1e-6
    assert br.q_mount_w is not None and abs(br.q_mount_w - 10.0) < 1e-6
    assert br.imbalance < 1e-9


def test_plate_facing_the_sun_at_beta_90(plate_setup: EnvSetup) -> None:
    """A one-sided plate facing the Sun: (a S / (e sigma) + T_space^4)^(1/4)."""
    setup = plate_setup
    point = grid_points(setup.env, setup.study, setup.env.cases[0])[0]
    for coating in setup.study.coatings:
        prob = Assembler(setup).problem(point.cond, coating, Life.BOL, False)
        (br,) = steady_branches(prob)
        a, e = coating.absorptance_bol, coating.emittance
        assert a is not None
        expected = (a * 1414.0 / (e * SIGMA_W_PER_M2_K4) + 3.0**4) ** 0.25
        assert math.isclose(float(br.temps_k[0]), expected, rel_tol=1e-6)
