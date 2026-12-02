"""Regime of a case and the temperature limits that apply to a node in it.

``applicable_limits`` is the single rule used by the margins in the tables, the charts
and rule E7. Time charts draw every limit a node has (``all_limits``), not only the
ones that apply.

Non-obvious behaviour:
    - A case is in the ``survival`` regime when its schedule (orbit, transient) or its
      power mode (bound) is ``off``, else in the ``operating`` regime (``regime_of``).
    - Survival regime: the survival limits apply and nothing else, so a node with
      operating limits only (the Jetson) has no limit there. Operating regime: the
      operating limit applies, and the survival limit on a side where the node has no
      operating limit (the lenses).
    - Works in any one temperature unit: the margins are differences.
    - ``has_limit`` counts the four temperature limits and the maximum rate.

Classes: Regime, LimitKind, ApplicableLimits, LimitValue. Functions: regime_of,
regime_word, parse_regime, applicable_limits, margins, all_limits, has_limit.

Satisfies: spec 2 "Regime", 3.4, 5.9 (thermal tool redesign).
"""

import enum
from dataclasses import dataclass

from ..inputs.graph_schema import Limits

OFF_WORD = "off"


class Regime(enum.Enum):
    """Regime of a case: with power (operating) or without (survival)."""

    OPERATING = "OPERATING"
    SURVIVAL = "SURVIVAL"


def regime_of(word: str | None) -> Regime:
    """Regime of a case from its schedule (orbit, transient) or its mode (bound).

    Inputs: word (str | None): the schedule id or the power mode in force.
    Outputs: Regime: ``SURVIVAL`` for ``off``, else ``OPERATING`` (None included).
    """
    return Regime.SURVIVAL if word == OFF_WORD else Regime.OPERATING


def regime_word(regime: Regime) -> str:
    """File word of a regime: ``operating`` or ``survival``.

    Inputs: regime (Regime). Outputs: str.
    """
    return regime.value.lower()


def parse_regime(word: str) -> Regime:
    """Regime from its file word.

    Inputs: word (str). Outputs: Regime. Notes: raises ValueError for an unknown word.
    """
    for regime in Regime:
        if regime_word(regime) == word:
            return regime
    raise ValueError(f"regime '{word}' is not 'operating' or 'survival'.")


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


def applicable_limits(limits: Limits | None, regime: Regime) -> ApplicableLimits:
    """The limits that apply to a node in a regime.

    Inputs: limits (Limits | None): the node's limits, kelvin; regime (Regime): of the
        case (``regime_of``).
    Outputs: ApplicableLimits in kelvin; both None for a node without limits.
    """
    if limits is None:
        return ApplicableLimits(None, None)
    if regime is Regime.SURVIVAL:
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
