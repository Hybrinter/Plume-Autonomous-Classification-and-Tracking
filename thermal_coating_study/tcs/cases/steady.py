"""Steady state of a point: every self-consistent branch of the orbit-mean loads (spec
5.7 "What a steady state is here"; notes R12).

Non-obvious behaviour:
    - ``solve_steady_branches`` gives every converged, self-consistent combination of
      switch states (one result without switches). When it gives none (a switch that
      would chatter, or no convergence), the steady state for the initial switch states
      is returned as the only branch, flagged ``converged=False``.
    - Each branch carries its E1 imbalance and the mount flow.

Classes: SteadyBranch. Functions: steady_branches.

Satisfies: spec 5.7, notes R12, R24.
"""

from dataclasses import dataclass

import numpy as np

from ..solve import solve_steady, solve_steady_branches
from ..types import FloatArray, SteadyResult
from .assemble import Problem
from .energy import link_flows, steady_imbalance


@dataclass(frozen=True, slots=True, eq=False)
class SteadyBranch:
    """One steady solution.

    Inputs: temps_k (FloatArray, (N,)); converged (bool): converged and self-consistent;
        switch_on (tuple[bool, ...]); imbalance (float): E1; q_mount_w (float | None).
    """

    temps_k: FloatArray  # np.ndarray[float64, (N,)]
    converged: bool
    switch_on: tuple[bool, ...]
    imbalance: float
    q_mount_w: float | None


def _branch(problem: Problem, res: SteadyResult) -> SteadyBranch:
    """Branch record of one solver result. Inputs: problem; res. Outputs: SteadyBranch."""
    net = problem.network
    q_mount: float | None = None
    if problem.mount_index is not None:
        states = np.array([res.switch_on], dtype=np.bool_).reshape(1, len(res.switch_on))
        q_c, _ = link_flows(net, res.temps_k[None, :], states)
        q_mount = float(q_c[0, problem.mount_index])
    return SteadyBranch(
        temps_k=res.temps_k,
        converged=res.converged and res.self_consistent,
        switch_on=res.switch_on,
        imbalance=steady_imbalance(net, res.temps_k, problem.mean_loads_w, res.switch_on),
        q_mount_w=q_mount,
    )


def steady_branches(problem: Problem) -> tuple[SteadyBranch, ...]:
    """Every steady branch of a point (see module notes).

    Inputs: problem (Problem). Outputs: tuple[SteadyBranch, ...], at least one.
    """
    found = solve_steady_branches(problem.network, problem.mean_loads_w)
    if not found:
        found = (solve_steady(problem.network, problem.mean_loads_w),)
    return tuple(_branch(problem, res) for res in found)
