"""Graph schema: the switch mapping and the absorptance of a finish per life."""

import math

from tcs.inputs.graph_schema import NO_PROVENANCE, Finish, SwitchDef
from tcs.types import Life, SwitchSense


def test_switch_mapping() -> None:
    """A switch maps onto the solver's ThermalSwitch."""
    switch = SwitchDef(0.37, 0.016, 275.15, 271.15, SwitchSense.COLDER_END, 10.0, True,
                       NO_PROVENANCE)  # fmt: skip
    thermal = switch.to_thermal_switch()
    assert thermal.t_on_k == 275.15 and thermal.t_off_k == 271.15
    assert thermal.q_max_w == 10.0 and thermal.initial_on
    unlimited = SwitchDef(1.0, 0.0, 275.15, 271.15, SwitchSense.NODE_B, None, False,
                          NO_PROVENANCE)  # fmt: skip
    assert math.isinf(unlimited.to_thermal_switch().q_max_w)


def test_finish_absorptance_per_life() -> None:
    """A finish gives its bol or eol absorptance."""
    finish = Finish("tape", 0.08, 0.1, 0.81, 233.15, NO_PROVENANCE)
    assert finish.absorptance(Life.BOL) == 0.08 and finish.absorptance(Life.EOL) == 0.1
