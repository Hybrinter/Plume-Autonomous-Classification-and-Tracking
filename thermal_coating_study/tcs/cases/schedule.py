"""Power schedules over one orbit: which mode is in force when, the power of every node
against time, the sunlit flag and the sample times of a load schedule (spec 5.7, 5.8;
notes R13).

Time is seconds from orbit noon (t = 0 of ``FluxHistory``), wrapped into one period.

Non-obvious behaviour:
    - ``noon_window`` (R13): the window has length ``duty x period``, is centred on orbit
      noon and is clipped to the sunlit arc, whose half length is
      ``(1 - eclipse_fraction) period / 2`` (the arc is symmetric about noon). The half
      window is ``h = min(duty period / 2, sunlit half)``; ``duty_actual = 2 h / period``.
    - Steps are 1 s ramps written as two samples (R13): the power is the on value up to
      ``h``, the off value from ``h + 1``, the off value up to ``period - h`` and the on
      value from ``period - h + 1``. ``mode_at`` follows the samples: on for
      ``t <= h`` or ``t >= period - h + 1``. A half window of 1 s or less is "off all
      orbit"; one within 1 s of half the period is "on all orbit".
    - A ``constant`` schedule has the same mode on and off and no ``duty_actual``.
    - ``sunlit_at`` repeats the umbra test of ``env.sun_directions`` at any time.

Classes: ModePlan. Functions: mode_plan, mode_at, power_at, sunlit_at, sample_times,
node_power.

Satisfies: spec 5.7 schedules, 5.8, notes R13.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..env import R_EARTH_M, eclipse_fraction
from ..inputs.graph_schema import Graph
from ..inputs.study_schema import ScheduleKind, Study
from ..types import BoolArray, FloatArray

STEP_S: float = 1.0
MERGE_S: float = 1e-6


@dataclass(slots=True, frozen=True)
class ModePlan:
    """Modes of one schedule at one point.

    Inputs: on_mode (str): mode inside the window (the mode of a constant schedule);
        off_mode (str); half_window_s (float): 0 for off all orbit, ``period_s / 2`` for
        on all orbit; period_s (float); duty_actual (float | None): None for a constant
        schedule.
    """

    on_mode: str
    off_mode: str
    half_window_s: float
    period_s: float
    duty_actual: float | None

    def always_on(self) -> bool:
        """True when the on mode holds all orbit. Outputs: bool."""
        return self.half_window_s >= 0.5 * self.period_s

    def always_off(self) -> bool:
        """True when the off mode holds all orbit. Outputs: bool."""
        return self.half_window_s <= 0.0


def mode_plan(
    study: Study, schedule_id: str, duty: float | None, beta_deg: float, period_s: float
) -> ModePlan:
    """Mode plan of a schedule at a point.

    Inputs: study; schedule_id (str); duty (float | None): effective duty (noon window);
        beta_deg (float); period_s (float).
    Outputs: ModePlan. Raises ValueError for an unknown schedule.
    """
    sched = study.schedules.get(schedule_id)
    if sched is None:
        raise ValueError(f"schedule '{schedule_id}' is not in study.json; add it.")
    if sched.kind is ScheduleKind.CONSTANT:
        mode = sched.mode if sched.mode is not None else "off"
        return ModePlan(mode, mode, 0.5 * period_s, period_s, None)
    on_mode = sched.on_mode if sched.on_mode is not None else "off"
    off_mode = sched.off_mode if sched.off_mode is not None else "off"
    d = duty if duty is not None else (sched.duty if sched.duty is not None else 0.0)
    sunlit_half = 0.5 * (1.0 - eclipse_fraction(beta_deg, study.orbit.altitude_m)) * period_s
    half = min(0.5 * d * period_s, sunlit_half)
    if half <= STEP_S:
        half = 0.0
    elif half >= 0.5 * period_s - STEP_S:
        half = 0.5 * period_s
    return ModePlan(on_mode, off_mode, half, period_s, 2.0 * half / period_s)


def _wrap(plan: ModePlan, t_s: FloatArray) -> FloatArray:
    """Times wrapped into one period. Inputs: plan; t_s (FloatArray, (T,)). Outputs: (T,)."""
    out: FloatArray = np.mod(np.asarray(t_s, dtype=np.float64), plan.period_s)
    return out


def mode_at(plan: ModePlan, t_s: FloatArray) -> tuple[str, ...]:
    """Mode in force at each time (see module notes).

    Inputs: plan; t_s (FloatArray, (T,)), s from orbit noon (any value, wrapped).
    Outputs: tuple[str, ...] of length T.
    """
    tm = _wrap(plan, t_s)  # np.ndarray[float64, (T,)]
    if plan.always_on():
        return tuple(plan.on_mode for _ in tm)
    if plan.always_off():
        return tuple(plan.off_mode for _ in tm)
    h, p = plan.half_window_s, plan.period_s
    on = (tm <= h) | (tm >= p - h + STEP_S)  # np.ndarray[bool, (T,)]
    return tuple(plan.on_mode if flag else plan.off_mode for flag in on)


def on_fraction(plan: ModePlan, t_s: FloatArray) -> FloatArray:
    """Share of the on mode in the power at each time (1 on, 0 off, linear on a ramp).

    Inputs: plan; t_s (FloatArray, (T,)). Outputs: FloatArray, (T,).
    """
    tm = _wrap(plan, t_s)
    if plan.always_on():
        return np.ones_like(tm)
    if plan.always_off():
        return np.zeros_like(tm)
    h, p = plan.half_window_s, plan.period_s
    knots_t = np.array([0.0, h, h + STEP_S, p - h, p - h + STEP_S, p])
    knots_v = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    out: FloatArray = np.interp(tm, knots_t, knots_v)
    return out


def node_power(graph: Graph, mode: str, names: tuple[str, ...]) -> FloatArray:
    """Power of every network node in one mode.

    Inputs: graph; mode (str); names (tuple[str, ...]): network node order.
    Outputs: FloatArray, (N,), W; 0 for a node or mode the graph does not list.
    """
    out = np.zeros(len(names), dtype=np.float64)  # np.ndarray[float64, (N,)]
    index = {name: i for i, name in enumerate(names)}
    for row in graph.power:
        if row.node in index:
            out[index[row.node]] += row.w.get(mode, 0.0)
    return out


def power_at(
    plan: ModePlan, graph: Graph, names: tuple[str, ...], t_s: FloatArray
) -> FloatArray:
    """Power of every node at each time.

    Inputs: plan; graph; names (network node order); t_s (FloatArray, (T,)).
    Outputs: FloatArray, (T, N), W.
    """
    share = on_fraction(plan, t_s)  # np.ndarray[float64, (T,)]
    p_on = node_power(graph, plan.on_mode, names)  # np.ndarray[float64, (N,)]
    p_off = node_power(graph, plan.off_mode, names)  # np.ndarray[float64, (N,)]
    out: FloatArray = share[:, None] * p_on[None, :] + (1.0 - share)[:, None] * p_off[None, :]
    return out


def sunlit_at(beta_deg: float, altitude_m: float, period_s: float, t_s: FloatArray) -> BoolArray:
    """Outside the cylindrical umbra at each time (the test of ``env.sun_directions``).

    Inputs: beta_deg; altitude_m; period_s; t_s (FloatArray, (T,)) from orbit noon.
    Outputs: BoolArray, (T,).
    """
    u = 2.0 * math.pi * np.asarray(t_s, dtype=np.float64) / period_s  # (T,)
    cos_sub = math.cos(math.radians(beta_deg)) * np.cos(u)  # np.ndarray[float64, (T,)]
    perp = (R_EARTH_M + altitude_m) * np.sqrt(np.clip(1.0 - cos_sub**2, 0.0, None))
    out: BoolArray = ~((cos_sub < 0.0) & (perp < R_EARTH_M))
    return out


def sample_times(flux_t: FloatArray, plan: ModePlan) -> FloatArray:
    """Sample times of a periodic load schedule: the flux grid plus the step samples.

    Inputs: flux_t (FloatArray, (T,)): flux grid from 0, before the period; plan.
    Outputs: FloatArray, (M,), strictly increasing, from 0, below the period.
    """
    extra: list[float] = []
    if not plan.always_on() and not plan.always_off():
        h, p = plan.half_window_s, plan.period_s
        extra = [h, h + STEP_S, p - h, p - h + STEP_S]
    times = np.sort(np.concatenate([np.asarray(flux_t, dtype=np.float64), np.array(extra)]))
    keep = np.append(True, np.diff(times) > MERGE_S)  # np.ndarray[bool, (M,)]
    out: FloatArray = times[keep]
    return out
