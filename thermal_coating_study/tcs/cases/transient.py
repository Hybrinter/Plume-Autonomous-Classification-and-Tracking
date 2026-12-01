"""Kind ``transient``: a time march from a start state for a stated duration (spec 5.7;
notes R14, R24).

Non-obvious behaviour:
    - The run starts at orbit noon (``t_s = 0``); the loads repeat with the orbit period.
    - The steady branches of the point's orbit-mean loads are solved too: they are the
      start when the case gives none (``start`` omitted) and the ``t_steady_c`` column
      (where the run is heading under its own conditions).

Functions: transient_point.

Satisfies: spec 5.7 kind transient, start.
"""

from ..solve import solve_transient
from ..types import FloatArray
from .assemble import Problem
from .series import Series, make_series
from .steady import SteadyBranch, steady_branches


def transient_point(
    problem: Problem, start_k: FloatArray | None, t_end_s: float, dt_s: float
) -> tuple[tuple[SteadyBranch, ...], Series]:
    """Transient of one point.

    Inputs: problem (with its schedule); start_k (FloatArray, (N,) | None): None starts
        from steady branch 0; t_end_s (float), s; dt_s (float): largest step, s.
    Outputs: (steady branches, Series from the start).
    Notes: the kept solver raises RuntimeError when a step does not converge.
    """
    if problem.schedule is None:
        raise ValueError("internal: a transient needs the load schedule")
    branches = steady_branches(problem)
    start = branches[0].temps_k if start_k is None else start_k
    res = solve_transient(problem.network, problem.schedule, start, t_end_s, dt_s)
    return branches, make_series(problem, res, False)
