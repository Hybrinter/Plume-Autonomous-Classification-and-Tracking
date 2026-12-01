"""Study schema: the modes a schedule uses."""

from tcs.inputs.graph_schema import NO_PROVENANCE
from tcs.inputs.study_schema import Schedule, ScheduleKind


def test_schedule_modes() -> None:
    """Constant and noon-window schedules list their modes."""
    constant = Schedule("idle", ScheduleKind.CONSTANT, "idle", None, None, None, NO_PROVENANCE)
    window = Schedule("img", ScheduleKind.NOON_WINDOW, None, "imaging", "off", 0.5, NO_PROVENANCE)
    assert constant.modes() == ("idle",)
    assert window.modes() == ("imaging", "off")
