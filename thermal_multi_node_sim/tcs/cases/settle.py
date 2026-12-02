"""Solve 3: a transient run orbit by orbit, with a set duration or the settle rule (spec
3.3).

The run starts at orbit noon from a given state and integrates whole orbits with
``OrbitStepper``. Only the current orbit of temperatures is held, unless the caller asks
for the full history. Each orbit gives its peaks and feeds ``Accumulator``.

Non-obvious behaviour:
    - ``Duration``: time step limit ``transient.dt_s``. Whole orbits, then ``step_to`` for
      a remaining part orbit; a duration within 1e-9 s of a whole number of periods has
      no part orbit. The part orbit is a row of the peak arrays and is flagged by
      ``last_is_partial``.
    - ``UntilSettled``: time step limit ``orbit.dt_s``, the grid of the repeating orbit, so
      the run tends to the same discrete repeating orbit (and from the same start gives
      bit-identical orbits). Tested nodes: every diffusion node of the network, the
      environment diffusion nodes included; boundary nodes are prescribed and count as
      within. After each orbit a tested node is within when both
      ``|max - ref_max| <= settle_tol_k`` and ``|min - ref_min| <= settle_tol_k``. The run
      stops when every node was within in each of the last ``settle_confirm_orbits``
      orbits, or after ``max_orbits`` orbits.
    - Settling orbit of a node (1-based): the first orbit from which the node stays
      within to the end of the run (a node that leaves and comes back takes the last
      entry); 0 when it is outside in the last orbit. The settling orbit of the run is the
      largest over the nodes, 0 when any node is not settled; the settling time is the
      end time of that orbit.
    - A solver failure (RuntimeError) propagates.

Classes: Duration, UntilSettled, Stopped, RunHistory, TransientRun.
Functions: settle_orbits, confirmed, run_transient.

Satisfies: spec 3.3, 9 (Settling, Per-orbit values).
"""

import enum
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..settings import Configs
from ..solve import OrbitSegment, OrbitStepper
from ..types import BoolArray, FloatArray
from .accumulate import Accumulator, RunTotals
from .assemble import Problem

IntArray = npt.NDArray[np.int64]
WHOLE_TOL_S: float = 1.0e-9


@dataclass(frozen=True, slots=True)
class Duration:
    """Stop after a set time.

    Inputs (fields): seconds (float): duration of the run, s, above 0.
    """

    seconds: float


@dataclass(frozen=True, slots=True, eq=False)
class UntilSettled:
    """Stop when the peaks of every node have settled on the reference peaks.

    Inputs (fields):
        ref_max_k, ref_min_k (FloatArray (N,)): peaks of the reference repeating orbit, K.
        max_orbits (int): largest number of orbits, at least 1.
    """

    ref_max_k: FloatArray  # np.ndarray[float64, (N,)]
    ref_min_k: FloatArray  # np.ndarray[float64, (N,)]
    max_orbits: int


Stop = Duration | UntilSettled


class Stopped(enum.Enum):
    """Why a run ended."""

    DURATION = "DURATION"
    SETTLED = "SETTLED"
    MAX_ORBITS = "MAX_ORBITS"


@dataclass(frozen=True, slots=True, eq=False)
class RunHistory:
    """The full history of a run.

    Inputs (fields): t_s (FloatArray (T,)): s from the start of the run; temps_k
        (FloatArray (T, N)), K; switch_on (BoolArray (T, K)). The rows shared by two
        orbits appear once.
    """

    t_s: FloatArray  # np.ndarray[float64, (T,)]
    temps_k: FloatArray  # np.ndarray[float64, (T, N)]
    switch_on: BoolArray  # np.ndarray[bool, (T, K)]


@dataclass(frozen=True, slots=True, eq=False)
class TransientRun:
    """Result of one transient run.

    Inputs (fields):
        node_names (tuple[str, ...]): node order.
        orbit_max_k, orbit_min_k (FloatArray (O, N)): peaks of each orbit, K; a last part
            orbit is a row too.
        last_is_partial (bool): the last row is a part orbit.
        d_max_k, d_min_k (FloatArray (O, N) | None): orbit peak minus reference peak, K;
            None for a ``Duration`` run.
        within (BoolArray (O, N) | None): both distances within the tolerance; True for
            boundary nodes; None for a ``Duration`` run.
        settle_orbit (IntArray (N,) | None): settling orbit of each node, 1-based, 0 when
            not settled, 1 for boundary nodes; None for a ``Duration`` run.
        settle_orbit_all (int | None): the largest over the nodes, 0 when any is not
            settled; None for a ``Duration`` run.
        settle_time_s (float | None): end time of orbit ``settle_orbit_all``, s; None when
            not settled or for a ``Duration`` run.
        stopped (Stopped): why the run ended.
        orbits_run (int): whole orbits integrated.
        duration_s (float): time span of the run, s.
        totals (RunTotals): accumulated statistics of the whole run.
        final_k (FloatArray (N,)): end state, K.
        last_orbit (OrbitSegment): the last whole orbit, or the part orbit when there is
            no whole one.
        history (RunHistory | None): the full history when asked for.
    """

    node_names: tuple[str, ...]
    orbit_max_k: FloatArray  # np.ndarray[float64, (O, N)]
    orbit_min_k: FloatArray  # np.ndarray[float64, (O, N)]
    last_is_partial: bool
    d_max_k: FloatArray | None  # np.ndarray[float64, (O, N)]
    d_min_k: FloatArray | None  # np.ndarray[float64, (O, N)]
    within: BoolArray | None  # np.ndarray[bool, (O, N)]
    settle_orbit: IntArray | None  # np.ndarray[int64, (N,)]
    settle_orbit_all: int | None
    settle_time_s: float | None
    stopped: Stopped
    orbits_run: int
    duration_s: float
    totals: RunTotals
    final_k: FloatArray  # np.ndarray[float64, (N,)]
    last_orbit: OrbitSegment
    history: RunHistory | None


def settle_orbits(within: BoolArray) -> IntArray:
    """Settling orbit of every node from its within flags per orbit.

    Inputs: within (BoolArray (O, N)): True where the node is within the tolerance after
        that orbit.
    Outputs: IntArray (N,): 1-based first orbit from which the node stays within to the
        last orbit; 0 when it is outside in the last orbit (or there is no orbit).
    """
    n_orb, n_nodes = within.shape
    out = np.zeros(n_nodes, dtype=np.int64)  # np.ndarray[int64, (N,)]
    if n_orb == 0:
        return out
    for j in range(n_nodes):
        col = within[:, j]
        if not bool(col[-1]):
            continue
        outside = np.flatnonzero(~col)
        out[j] = 1 if outside.size == 0 else int(outside[-1]) + 2
    return out


def confirmed(within: BoolArray, confirm_orbits: int) -> bool:
    """Stop test of the settle rule.

    Inputs: within (BoolArray (O, N)); confirm_orbits (int), at least 1.
    Outputs: bool: every node was within in each of the last ``confirm_orbits`` orbits.
    """
    if within.shape[0] < confirm_orbits:
        return False
    return bool(np.all(within[-confirm_orbits:]))


def _whole_and_part(seconds: float, period: float) -> tuple[int, float]:
    """Whole orbits and the remaining part of a duration.

    Inputs: seconds (float), s; period (float), s.
    Outputs: (whole orbits (int), part (float), s; 0 when within 1e-9 s of a whole number).
    """
    near = round(seconds / period)
    if abs(seconds - near * period) <= WHOLE_TOL_S:
        return int(near), 0.0
    whole = math.floor(seconds / period)
    return whole, seconds - whole * period


class _Run:
    """Mutable bookkeeping of one run: peaks, accumulation, last orbit and history.

    Inputs (constructor): problem (Problem); keep_history (bool).
    """

    __slots__ = ("acc", "maxes", "mins", "last", "keep", "t_parts", "temp_parts", "sw_parts")

    def __init__(self, problem: Problem, keep_history: bool) -> None:
        """Empty bookkeeping. Inputs: see the class docstring. Outputs: None."""
        self.acc = Accumulator(problem)
        self.maxes: list[FloatArray] = []
        self.mins: list[FloatArray] = []
        self.last: OrbitSegment | None = None
        self.keep = keep_history
        self.t_parts: list[FloatArray] = []
        self.temp_parts: list[FloatArray] = []
        self.sw_parts: list[BoolArray] = []

    def add(self, segment: OrbitSegment, offset_s: float, whole: bool) -> None:
        """Take one segment.

        Inputs: segment (OrbitSegment); offset_s (float): start time of the segment in
            the run, s; whole (bool): a whole orbit (kept as ``last``).
        Outputs: None.
        """
        self.acc.add(segment)
        self.maxes.append(np.max(segment.temps_k, axis=0))
        self.mins.append(np.min(segment.temps_k, axis=0))
        if whole or self.last is None:
            self.last = segment
        if self.keep:
            first = 0 if not self.t_parts else 1
            self.t_parts.append(offset_s + segment.t_s[first:])
            self.temp_parts.append(segment.temps_k[first:])
            self.sw_parts.append(segment.switch_on[first:])

    def history(self) -> RunHistory | None:
        """The concatenated history, or None. Outputs: RunHistory | None."""
        if not self.keep:
            return None
        return RunHistory(
            np.concatenate(self.t_parts),
            np.concatenate(self.temp_parts, axis=0),
            np.concatenate(self.sw_parts, axis=0),
        )


def _tested(problem: Problem) -> BoolArray:
    """True for the diffusion nodes of the network. Outputs: BoolArray (N,)."""
    return np.array([not n.boundary for n in problem.network.nodes], dtype=np.bool_)


def run_transient(
    problem: Problem,
    start_k: FloatArray,
    stop: Stop,
    configs: Configs,
    keep_history: bool = False,
) -> TransientRun:
    """Integrate a transient from orbit noon, orbit by orbit (see module notes).

    Inputs:
        problem (Problem): with its periodic schedule.
        start_k (FloatArray (N,)): start state, K; boundary entries are replaced.
        stop (Duration | UntilSettled): the stop rule.
        configs (Configs): ``integrator``, ``transient`` and, for ``UntilSettled``,
            ``orbit.dt_s``.
        keep_history (bool): keep the full history.
    Outputs: TransientRun.
    Notes: raises ValueError for a problem without a schedule, a duration that is not
        positive, ``max_orbits`` below 1 or reference peaks of the wrong shape.
    """
    if problem.schedule is None:
        raise ValueError("internal: a transient needs the load schedule")
    run = _Run(problem, keep_history)
    if isinstance(stop, Duration):
        return _run_duration(problem, start_k, stop, configs, run)
    return _run_settle(problem, start_k, stop, configs, run)


def _run_duration(
    problem: Problem, start_k: FloatArray, stop: Duration, configs: Configs, run: _Run
) -> TransientRun:
    """A run of a set duration. Inputs: see ``run_transient``. Outputs: TransientRun."""
    if not stop.seconds > 0.0:
        raise ValueError("the duration must be above 0")
    assert problem.schedule is not None
    stepper = OrbitStepper(
        problem.network, problem.schedule, start_k, configs.transient.dt_s, configs.integrator
    )
    period = stepper.period_s
    whole, part = _whole_and_part(stop.seconds, period)
    for k in range(whole):
        run.add(stepper.step(), k * period, True)
    if part > 0.0:
        run.add(stepper.step_to(part), whole * period, False)
    return _result(problem, stepper, run, Stopped.DURATION, part > 0.0, None, None)


def _run_settle(
    problem: Problem, start_k: FloatArray, stop: UntilSettled, configs: Configs, run: _Run
) -> TransientRun:
    """A run with the settle rule. Inputs: see ``run_transient``. Outputs: TransientRun."""
    n = len(problem.network.nodes)
    ref_max = np.asarray(stop.ref_max_k, dtype=np.float64)  # np.ndarray[float64, (N,)]
    ref_min = np.asarray(stop.ref_min_k, dtype=np.float64)  # np.ndarray[float64, (N,)]
    if ref_max.shape != (n,) or ref_min.shape != (n,):
        raise ValueError(f"reference peaks must have shape ({n},)")
    if stop.max_orbits < 1:
        raise ValueError("max_orbits must be at least 1")
    assert problem.schedule is not None
    stepper = OrbitStepper(
        problem.network, problem.schedule, start_k, configs.orbit.dt_s, configs.integrator
    )
    tol = configs.transient.settle_tol_k
    confirm = configs.transient.settle_confirm_orbits
    untested = ~_tested(problem)  # np.ndarray[bool, (N,)]
    flags: list[BoolArray] = []
    stopped = Stopped.MAX_ORBITS
    while stepper.orbits_done < stop.max_orbits:
        offset = stepper.orbits_done * stepper.period_s
        run.add(stepper.step(), offset, True)
        ok = (np.abs(run.maxes[-1] - ref_max) <= tol) & (np.abs(run.mins[-1] - ref_min) <= tol)
        flags.append(ok | untested)
        if confirmed(np.array(flags), confirm):
            stopped = Stopped.SETTLED
            break
    within = np.array(flags, dtype=np.bool_)  # np.ndarray[bool, (O, N)]
    return _result(problem, stepper, run, stopped, False, (ref_max, ref_min), within)


def _result(
    problem: Problem,
    stepper: OrbitStepper,
    run: _Run,
    stopped: Stopped,
    partial: bool,
    refs: tuple[FloatArray, FloatArray] | None,
    within: BoolArray | None,
) -> TransientRun:
    """Assemble the result record.

    Inputs: problem; stepper (after the run); run (_Run); stopped (Stopped); partial
        (bool): the last segment is a part orbit; refs ((ref_max, ref_min) | None);
        within (BoolArray (O, N) | None).
    Outputs: TransientRun.
    """
    assert run.last is not None
    maxes = np.array(run.maxes)  # np.ndarray[float64, (O, N)]
    mins = np.array(run.mins)  # np.ndarray[float64, (O, N)]
    d_max = d_min = None
    orbit: IntArray | None = None
    orbit_all: int | None = None
    time_s: float | None = None
    if refs is not None and within is not None:
        d_max = maxes - refs[0][None, :]
        d_min = mins - refs[1][None, :]
        orbit = settle_orbits(within)
        tested = _tested(problem)
        values = orbit[tested]
        if values.size == 0:
            orbit_all = 1
        else:
            orbit_all = 0 if bool(np.any(values == 0)) else int(np.max(values))
        time_s = orbit_all * stepper.period_s if orbit_all > 0 else None
    totals = run.acc.totals()
    return TransientRun(
        node_names=stepper.node_names,
        orbit_max_k=maxes,
        orbit_min_k=mins,
        last_is_partial=partial,
        d_max_k=d_max,
        d_min_k=d_min,
        within=within,
        settle_orbit=orbit,
        settle_orbit_all=orbit_all,
        settle_time_s=time_s,
        stopped=stopped,
        orbits_run=stepper.orbits_done,
        duration_s=totals.duration_s,
        totals=totals,
        final_k=stepper.temps_k,
        last_orbit=run.last,
        history=run.history(),
    )
