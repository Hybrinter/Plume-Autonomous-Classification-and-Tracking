"""One point of a case: the conditions a single solve runs under (spec 3.2, 4.1).

A point is one environment, pose, attitude (station environment) or orientation (free
environment), beta, flux set, power schedule with its duty, and life. There are no grids:
one case is one point.

Non-obvious behaviour:
    - ``schedule`` is None for a problem with constant power and no schedule (a bound
      case); such a point has no mode plan, so ``Assembler.problem`` refuses it and
      ``Assembler.steady_problem`` takes the mode instead.
    - ``orientation`` is an index from 0 to 23 into ``axis_aligned_rotations()``; it is
      None in a station environment, where ``attitude`` is set instead.
    - ``schedule_duty`` gives the duty of a ``noon_window`` schedule in ``study.json``
      (0 when the schedule states none) and None for a ``constant`` or unknown schedule.

Classes: Point. Functions: is_free, schedule_duty.

Satisfies: spec 3.2 (one case is one point), 4.1.
"""

from dataclasses import dataclass

from ..inputs.env_schema import AttitudeKind, Environment
from ..inputs.study_schema import ScheduleKind, Study
from ..types import Attitude, Life

ORIENTATIONS: int = 24


@dataclass(slots=True, frozen=True)
class Point:
    """The conditions of one solve.

    Inputs: environment (str): environment name; pose (str); attitude (Attitude | None):
        station environments; orientation (int | None): index 0 to 23, free
        environments; beta_deg (float); flux (str): flux set id; schedule (str | None):
        schedule id, None for constant power without a schedule (a bound case);
        duty (float | None): effective duty of a ``noon_window`` schedule, None for a
        ``constant`` schedule or no schedule; life (Life).
    """

    environment: str
    pose: str
    attitude: Attitude | None
    orientation: int | None
    beta_deg: float
    flux: str
    schedule: str | None
    duty: float | None
    life: Life


def is_free(env: Environment) -> bool:
    """True for a ``free`` environment.

    Inputs: env (Environment). Outputs: bool.
    """
    return env.attitude.kind is AttitudeKind.FREE


def schedule_duty(study: Study, schedule: str) -> float | None:
    """Duty of a schedule in ``study.json``: its ``duty`` for a noon window, else None.

    Inputs: study (Study); schedule (str): schedule id.
    Outputs: float | None: 0 for a noon window without a duty; None for a constant or
        unknown schedule.
    """
    sched = study.schedules.get(schedule)
    if sched is None or sched.kind is not ScheduleKind.NOON_WINDOW:
        return None
    return sched.duty if sched.duty is not None else 0.0
