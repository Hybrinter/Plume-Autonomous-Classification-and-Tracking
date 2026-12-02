"""Per-orbit accumulation of the statistics of a run (spec 3.3, "Output without the full
history").

``Accumulator`` takes the ``OrbitSegment`` objects of a run one at a time, in order, and
keeps only running sums. ``totals()`` gives the same values that
``tcs.cases.series.make_series`` gives for the full history of the run, to rounding.

Non-obvious behaviour:
    - Row 0 of every segment is the end state of the segment before (``OrbitStepper``).
      Every quantity that uses a step (trapezoid integrals, rates) is taken over the
      steps of each segment, so the step that crosses an orbit boundary is the first step
      of the next segment: it is counted once and only once. The full history is the
      concatenation of the segments without the repeated rows.
    - The loads of a segment are the schedule at ``segment.t_s`` (time from orbit noon;
      the schedule is periodic). Every segment starts at orbit noon, so this is the load
      the integrator used.
    - The stored energy is taken from row 0 of the first segment to the last row of the
      last segment; the intermediate states cancel.

Classes: RunTotals, Accumulator.

Satisfies: spec 3.3, 9 (Per-orbit values).
"""

from dataclasses import dataclass

import numpy as np

from ..network import loads_at_times
from ..solve import OrbitSegment
from ..types import FloatArray
from .assemble import Problem
from .energy import SECONDS_PER_MINUTE, boundary_inflow, link_flows


@dataclass(frozen=True, slots=True, eq=False)
class RunTotals:
    """Statistics of a whole run.

    Inputs (fields):
        imbalance (float): relative E1 imbalance of the run.
        t_mean_k (FloatArray (N,)): trapezoid time mean of each node, K.
        rate_k_per_min (FloatArray (N,)): largest ``|dT| / dt`` of each node, K per minute.
        q_mount_w (tuple[float, float] | None): time mean and largest value of the mount
            flow (positive payload to environment), W; None without a mount.
        t_max_k, t_min_k (FloatArray (N,)): largest and smallest value of each node, K.
        duration_s (float): time span of the run, s.
    """

    imbalance: float
    t_mean_k: FloatArray  # np.ndarray[float64, (N,)]
    rate_k_per_min: FloatArray  # np.ndarray[float64, (N,)]
    q_mount_w: tuple[float, float] | None
    t_max_k: FloatArray  # np.ndarray[float64, (N,)]
    t_min_k: FloatArray  # np.ndarray[float64, (N,)]
    duration_s: float


def _trapz(values: FloatArray, t_s: FloatArray) -> FloatArray:
    """Trapezoid integral of every column.

    Inputs: values (FloatArray (T, M)); t_s (FloatArray (T,)). Outputs: FloatArray (M,).
    """
    dt = np.diff(t_s)[:, None]  # np.ndarray[float64, (T - 1, 1)]
    out: FloatArray = np.sum(0.5 * (values[1:] + values[:-1]) * dt, axis=0)
    return out


class Accumulator:
    """Running sums of the statistics of a run, fed one segment at a time.

    Inputs (constructor): problem (Problem): network, periodic schedule and mount index.
    Notes (formulas, with sums over the segments s and the steps j of each segment):
        - E1: ``E_in = sum_s trapz(sum_diffusion q(t), t)``,
          ``E_boundary = sum_s trapz(P_boundary(t), t)`` with ``P_boundary`` the net flow
          into the boundary nodes (``energy.boundary_inflow``),
          ``E_stored = sum_diffusion C (T_end - T_start)`` from the first start state to the
          last end state; the imbalance is
          ``|E_in - E_boundary - E_stored| / max(|E_in|, |E_boundary|, |E_stored|, 1e-12)``,
          the formula of ``energy.series_imbalance``.
        - Time mean: ``sum_s trapz(T, t) / sum_s (t_end_s - t_start_s)``; the start
          state when the span is zero.
        - Largest rate: ``60 max_s max_j |T_(j+1) - T_j| / (t_(j+1) - t_j)``.
        - Mount flow: mean ``sum_s trapz(q_mount, t) / span``, largest ``max_s max_j
          q_mount``.
        - Run maximum and minimum over every row of every segment.
    """

    __slots__ = (
        "_problem",
        "_mask",
        "_cap",
        "_start",
        "_end",
        "_e_in",
        "_e_boundary",
        "_int_t",
        "_rate",
        "_t_max",
        "_t_min",
        "_mount_int",
        "_mount_max",
        "_span",
    )

    def __init__(self, problem: Problem) -> None:
        """Empty sums for one problem.

        Inputs: problem (Problem): needs its schedule (ValueError otherwise).
        Outputs: None.
        """
        if problem.schedule is None:
            raise ValueError("internal: a run needs the load schedule")
        self._problem = problem
        nodes = problem.network.nodes
        self._mask = np.array(
            [0.0 if n.boundary else 1.0 for n in nodes], dtype=np.float64
        )  # np.ndarray[float64, (N,)]
        self._cap = (
            np.array([n.capacitance_j_per_k for n in nodes], dtype=np.float64) * self._mask
        )  # np.ndarray[float64, (N,)]
        self._start: FloatArray | None = None  # np.ndarray[float64, (N,)]
        self._end: FloatArray | None = None  # np.ndarray[float64, (N,)]
        self._e_in = 0.0
        self._e_boundary = 0.0
        self._int_t = np.zeros(len(nodes), dtype=np.float64)  # np.ndarray[float64, (N,)]
        self._rate = np.zeros(len(nodes), dtype=np.float64)  # np.ndarray[float64, (N,)]
        self._t_max = np.full(len(nodes), -np.inf)  # np.ndarray[float64, (N,)]
        self._t_min = np.full(len(nodes), np.inf)  # np.ndarray[float64, (N,)]
        self._mount_int = 0.0
        self._mount_max = -np.inf
        self._span = 0.0

    def add(self, segment: OrbitSegment) -> None:
        """Add one segment of the run (the next in time).

        Inputs: segment (OrbitSegment): ``t_s`` from orbit noon; row 0 is the end state
            of the segment before.
        Outputs: None.
        """
        schedule = self._problem.schedule
        assert schedule is not None
        t, temps = segment.t_s, segment.temps_k
        if self._start is None:
            self._start = temps[0].copy()
        self._end = temps[-1].copy()
        self._t_max = np.maximum(self._t_max, np.max(temps, axis=0))
        self._t_min = np.minimum(self._t_min, np.min(temps, axis=0))
        if t.size < 2:
            return
        net = self._problem.network
        q_c, q_r = link_flows(net, temps, segment.switch_on)
        loads = loads_at_times(schedule, t)  # np.ndarray[float64, (T, N)]
        self._e_in += float(_trapz((loads @ self._mask)[:, None], t)[0])
        self._e_boundary += float(_trapz(boundary_inflow(net, q_c, q_r)[:, None], t)[0])
        self._int_t += _trapz(temps, t)
        rate = np.abs(np.diff(temps, axis=0)) / np.diff(t)[:, None]  # (T - 1, N)
        self._rate = np.maximum(self._rate, np.max(rate, axis=0) * SECONDS_PER_MINUTE)
        self._span += float(t[-1] - t[0])
        index = self._problem.mount_index
        if index is not None:
            q = q_c[:, index : index + 1]  # np.ndarray[float64, (T, 1)]
            self._mount_int += float(_trapz(q, t)[0])
            self._mount_max = max(self._mount_max, float(np.max(q)))

    def totals(self) -> RunTotals:
        """Statistics of the segments added so far.

        Outputs: RunTotals. Notes: raises ValueError before the first segment.
        """
        if self._start is None or self._end is None:
            raise ValueError("internal: no segment was added")
        stored = float(self._cap @ (self._end - self._start))
        scale = max(abs(self._e_in), abs(self._e_boundary), abs(stored), 1e-12)
        imbalance = abs(self._e_in - self._e_boundary - stored) / scale
        span = self._span
        t_mean = self._int_t / span if span > 0.0 else self._start.copy()
        q_mount: tuple[float, float] | None = None
        if self._problem.mount_index is not None:
            mean = self._mount_int / span if span > 0.0 else self._mount_max
            q_mount = (mean, self._mount_max)
        return RunTotals(
            imbalance=imbalance,
            t_mean_k=t_mean,
            rate_k_per_min=self._rate.copy(),
            q_mount_w=q_mount,
            t_max_k=self._t_max.copy(),
            t_min_k=self._t_min.copy(),
            duration_s=span,
        )
