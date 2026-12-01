"""Kind ``cyclic_sweep``: the repeating orbit of one point, and its steady state (spec
5.7; notes R12, R14, R24).

Non-obvious behaviour:
    - The steady branches of the point's orbit-mean loads are solved first; the repeating
      orbit starts from branch 0 when it converged (else from the kept solver's default),
      which is the same start ``solve_cyclic`` would take, without solving it twice.
    - The returned history is the last orbit, ``t_s`` from orbit noon (0 to the period).

Functions: cyclic_point.

Satisfies: spec 5.7 kind cyclic_sweep, notes R12.
"""

from ..inputs.study_schema import Numerics
from ..solve import solve_cyclic
from .assemble import Problem
from .series import Series, make_series
from .steady import SteadyBranch, steady_branches


def cyclic_point(problem: Problem, numerics: Numerics) -> tuple[tuple[SteadyBranch, ...], Series]:
    """Repeating orbit and steady branches of one point.

    Inputs: problem (with its schedule); numerics (Numerics): ``cyclic_dt_s``,
        ``cyclic_tol_k``, ``cyclic_max_orbits``.
    Outputs: (steady branches, Series of the last orbit).
    """
    if problem.schedule is None:
        raise ValueError("internal: a repeating orbit needs the load schedule")
    branches = steady_branches(problem)
    start = branches[0].temps_k if branches[0].converged else None
    res = solve_cyclic(
        problem.network,
        problem.schedule,
        numerics.cyclic_dt_s,
        numerics.cyclic_tol_k,
        numerics.cyclic_max_orbits,
        start,
    )
    return branches, make_series(problem, res, True)
