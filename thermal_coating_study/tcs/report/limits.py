"""Which temperature limit applies to a node in a case (spec 4.4, 5.7; notes R15).

``applicable_limits`` is the single rule used by the picks, the margins in the tables,
the bar charts and rule E7. Time and sweep charts draw every limit a node has
(``all_limits``), not only the one that applies.

Non-obvious behaviour:
    - The rule depends only on whether the case's schedule (after inheritance, notes R4)
      is the schedule ``off``: in an ``off`` case the survival limits apply and nothing
      else, so a node with operating limits only (the Jetson) has no limit there. In any
      other case the operating limit applies, and the survival limit on a side where the
      node has no operating limit (the lenses).
    - Works in any one temperature unit: the margins are differences.
    - ``has_limit`` counts the four temperature limits and the maximum rate.

Satisfies: spec 4.4 "How the limits are used", 5.7 "Which limit applies", notes R15.
"""

import enum
from dataclasses import dataclass

from ..inputs.graph_schema import Limits

OFF_SCHEDULE = "off"


class LimitKind(enum.Enum):
    """The four temperature limits of a node."""

    COLD_SURVIVAL = "COLD_SURVIVAL"
    COLD_OPERATING = "COLD_OPERATING"
    HOT_OPERATING = "HOT_OPERATING"
    HOT_SURVIVAL = "HOT_SURVIVAL"


@dataclass(slots=True, frozen=True)
class ApplicableLimits:
    """The cold and hot limit that apply; None where the node has none.

    Inputs: cold (float | None); hot (float | None): same unit as the input limits.
    """

    cold: float | None
    hot: float | None


@dataclass(slots=True, frozen=True)
class LimitValue:
    """One limit a node has. Inputs: kind (LimitKind); value_k (float): kelvin."""

    kind: LimitKind
    value_k: float


def is_off_schedule(schedule_id: str | None) -> bool:
    """True for the schedule ``off``. Inputs: schedule_id (str | None). Outputs: bool."""
    return schedule_id == OFF_SCHEDULE


def applicable_limits(limits: Limits | None, schedule_off: bool) -> ApplicableLimits:
    """The limits that apply to a node in a case.

    Inputs: limits (Limits | None): the node's limits, kelvin; schedule_off (bool): the
        case's schedule is ``off`` (``is_off_schedule``).
    Outputs: ApplicableLimits in kelvin; both None for a node without limits.
    """
    if limits is None:
        return ApplicableLimits(None, None)
    if schedule_off:
        return ApplicableLimits(limits.cold_survival_k, limits.hot_survival_k)
    cold = limits.cold_operating_k
    hot = limits.hot_operating_k
    return ApplicableLimits(
        limits.cold_survival_k if cold is None else cold,
        limits.hot_survival_k if hot is None else hot,
    )


def margins(
    t_min: float, t_max: float, applied: ApplicableLimits
) -> tuple[float | None, float | None]:
    """Cold and hot margin of a temperature range.

    Inputs: t_min, t_max (float): lowest and highest temperature; applied
        (ApplicableLimits): same unit.
    Outputs: tuple (cold, hot): ``t_min - cold`` and ``hot - t_max`` (kelvin
        differences); None where no limit applies. Negative means beyond the limit.
    """
    cold = None if applied.cold is None else t_min - applied.cold
    hot = None if applied.hot is None else applied.hot - t_max
    return cold, hot


def all_limits(limits: Limits | None) -> tuple[LimitValue, ...]:
    """Every temperature limit a node has, for drawing.

    Inputs: limits (Limits | None). Outputs: tuple[LimitValue, ...] in the order cold
        survival, cold operating, hot operating, hot survival; absent limits left out.
    """
    if limits is None:
        return ()
    pairs = (
        (LimitKind.COLD_SURVIVAL, limits.cold_survival_k),
        (LimitKind.COLD_OPERATING, limits.cold_operating_k),
        (LimitKind.HOT_OPERATING, limits.hot_operating_k),
        (LimitKind.HOT_SURVIVAL, limits.hot_survival_k),
    )
    return tuple(LimitValue(kind, value) for kind, value in pairs if value is not None)


def has_limit(limits: Limits | None) -> bool:
    """True when a node has a temperature limit or a maximum rate.

    Inputs: limits (Limits | None). Outputs: bool.
    """
    if limits is None:
        return False
    return bool(all_limits(limits)) or limits.max_rate_k_per_s is not None
