"""Tests of tcs.cases.steady: analytic steady states."""

import dataclasses
import math

from tcs.cases.assemble import Assembler, EnvSetup
from tcs.cases.envload import ViewStore
from tcs.cases.point import Point
from tcs.cases.steady import steady_branches
from tcs.settings import Configs
from tcs.types import SIGMA_W_PER_M2_K4, Life


def test_chain_steady_is_exact(
    chain_setup: EnvSetup, chain_points: dict[str, Point], configs: Configs
) -> None:
    """Two conductances in series to a 20 C boundary: 80 C and 60 C, 10 W to the mount."""
    prob = Assembler(chain_setup, ViewStore()).problem(chain_points["st_0"], False)
    (br,) = steady_branches(prob, configs.steady)
    assert br.converged
    assert abs(br.temps_k[0] - (293.15 + 60.0)) < 1e-6
    assert abs(br.temps_k[1] - (293.15 + 40.0)) < 1e-6
    assert br.q_mount_w is not None and abs(br.q_mount_w - 10.0) < 1e-6
    assert br.imbalance < 1e-9


def test_plate_facing_the_sun_at_beta_90(
    plate_setup: EnvSetup, plate_points: dict[str, Point], configs: Configs
) -> None:
    """A one-sided plate facing the Sun: (a S / (e sigma) + T_space^4)^(1/4), both lives."""
    asm = Assembler(plate_setup, ViewStore())
    for life, a in ((Life.BOL, 0.15), (Life.EOL, 0.16)):
        point = dataclasses.replace(plate_points["st_90"], life=life)
        (br,) = steady_branches(asm.problem(point, False), configs.steady)
        expected = (a * 1414.0 / (0.87 * SIGMA_W_PER_M2_K4) + 3.0**4) ** 0.25
        assert math.isclose(float(br.temps_k[0]), expected, rel_tol=1e-6)
