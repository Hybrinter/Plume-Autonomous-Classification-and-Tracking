"""Solve 2: the repeating orbit of one problem and its orbit-mean state (spec 3.2).

Non-obvious behaviour:
    - The steady branches of the orbit-mean loads are solved first. Branch 0 is the
      orbit-mean state. The repeating orbit starts from it when it converged, else from
      the default start of ``solve_cyclic`` (the steady state of the mean loads, or the
      node defaults), so the mean state is not solved twice.
    - The orbits use ``configs.orbit`` (``dt_s``, ``tol_k``, ``max_orbits``) and the steady
      and integrator settings. An ``until_settled`` transient uses the same ``dt_s`` and
      the same period grid, so its orbits are bit-identical to these from the same start.
    - The peaks are the largest and the smallest value of each node over every output
      row of the last orbit, row 0 (the start of that orbit) included.

Classes: RepeatingOrbit. Functions: repeating_orbit.

Satisfies: spec 3.2.
"""

from dataclasses import dataclass

import numpy as np

from ..settings import Configs
from ..solve import solve_cyclic
from ..types import FloatArray
from .assemble import Problem
from .series import Series, make_series
from .steady import SteadyBranch, steady_branches


@dataclass(frozen=True, slots=True, eq=False)
class RepeatingOrbit:
    """The repeating orbit of one problem.

    Inputs (fields):
        branches (tuple[SteadyBranch, ...]): steady branches of the orbit-mean loads;
            branch 0 is the orbit-mean state.
        series (Series): the last orbit, ``t_s`` from orbit noon (0 to the period).
        t_max_k, t_min_k (FloatArray (N,)): peaks of each node over the last orbit, K.
        orbits (int): orbits integrated.
        converged (bool): the repeat estimate is below ``orbit.tol_k``.
    """

    branches: tuple[SteadyBranch, ...]
    series: Series
    t_max_k: FloatArray  # np.ndarray[float64, (N,)]
    t_min_k: FloatArray  # np.ndarray[float64, (N,)]
    orbits: int
    converged: bool


def repeating_orbit(problem: Problem, configs: Configs) -> RepeatingOrbit:
    """Repeating orbit and orbit-mean state of one problem.

    Inputs: problem (Problem): with its periodic schedule; configs (Configs): ``orbit``,
        ``steady`` and ``integrator`` are used.
    Outputs: RepeatingOrbit.
    Notes: raises ValueError without a schedule; a solver failure (RuntimeError)
        propagates.
    """
    if problem.schedule is None:
        raise ValueError("internal: a repeating orbit needs the load schedule")
    branches = steady_branches(problem, configs.steady)
    start = branches[0].temps_k if branches[0].converged else None
    orbit = configs.orbit
    res = solve_cyclic(
        problem.network,
        problem.schedule,
        orbit.dt_s,
        orbit.tol_k,
        orbit.max_orbits,
        configs.steady,
        configs.integrator,
        start,
    )
    series = make_series(problem, res, True)
    return RepeatingOrbit(
        branches=branches,
        series=series,
        t_max_k=np.max(res.temps_k, axis=0),
        t_min_k=np.min(res.temps_k, axis=0),
        orbits=res.orbits_run,
        converged=res.converged,
    )
