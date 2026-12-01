"""Steady-state, multi-branch steady, transient and cyclic solvers for a lumped network.

All solvers are pure functions of their inputs: no I/O and no global state. They share
one residual and Jacobian routine (``tcs.network.residual_jacobian``) and one damped
Newton loop (``_newton``).

Non-obvious behavior:
    - Newton steps are scaled so that no node moves more than 30 K per iteration, and
      each node is kept above half of its previous value so temperatures stay positive.
    - The steady starting point is a linearized solve about the mean boundary temperature
      (radiation replaced by its tangent there). It is clipped to
      [0.5 * coldest boundary, max(2 * hottest boundary, 1000 K)] before Newton starts,
      because for a node that only radiates to a 3 K sink the linearized value is far
      too hot and the 30 K step limit would make the descent slow.
    - Switch states are fixed inside every nonlinear solve. The transient solver updates
      them only after each accepted step, so a switch changes state at most once per
      threshold crossing.
    - Time integration is variable-step BDF2. A step uses backward Euler instead when
      there is no history (the first step), right after a switch changed state, or when
      the step ratio ``h_n / h_(n-1)`` exceeds 2 (variable-step BDF2 loses zero-stability
      above 1 + sqrt(2)). BDF2 was chosen because it is second order at the 15 s orbit
      step, it is L-stable for the stiff small nodes, and unlike Crank-Nicolson it does
      not ring after a load step.
    - The time grid lands on every schedule sample where the load has a kink or a step.
      Each interval between such points is split into equal steps no longer than
      ``dt_s``. A step that fails to converge is retried as two backward-Euler half steps,
      up to 8 levels deep; a step that still fails raises RuntimeError.
    - Newton convergence is a residual below 1e-6 W plus a round-off allowance that scales
      with the size of the balanced terms, so implicit steps with a very large
      ``C / h`` (short load steps on heavy nodes, pseudo-boundary nodes) still converge;
      an implicit step also converges when the Newton update is below 1e-10 K.
    - ``solve_cyclic`` carries the BDF2 history and the switch states across orbit
      boundaries, so the returned orbit is a periodic solution of the discrete scheme.
      It stops on an estimate of the distance to the periodic solution (drift times
      ``rho / (1 - rho)`` with rho the observed per-orbit contraction), not on the drift.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .network import (
    CompiledNetwork,
    breakpoints,
    compile_network,
    link_conductances,
    loads_at_times,
    residual_jacobian,
    steady_loads,
    update_switches_c,
    validate,
)
from .types import BoolArray, FloatArray, LoadSchedule, Network, SteadyResult, TransientResult

_TOL_W = 1.0e-6
_ROUNDOFF_FACTOR = 8.0 * float(np.finfo(np.float64).eps)
_TOL_STEP_K = 1.0e-10
_CYCLE_FLOOR_K = 1.0e-12
_MAX_STEP_K = 30.0
_MAX_ITER_STEADY = 400
_MAX_ITER_STEP = 40
_MAX_SPLIT_DEPTH = 8
_MAX_BRANCH_SWITCHES = 4
_GUESS_CEILING_K = 1000.0
_BDF2_MAX_RATIO = 2.0


@dataclass(slots=True)
class _History:
    """Integrator state carried between steps and between orbits.

    Inputs (fields):
        temps_prev (FloatArray | None): temperatures one step back (N,), or None when the
            next step must be backward Euler.
        h_prev (float): length of the last accepted step, s.
        states (tuple[bool, ...]): current switch states.
    """

    temps_prev: FloatArray | None  # np.ndarray[float64, (N,)]
    h_prev: float
    states: tuple[bool, ...]


def _newton(
    cn: CompiledNetwork,
    temps0: FloatArray,
    loads_w: FloatArray,
    states: Sequence[bool],
    cap_over_h: FloatArray | None,
    target_k: FloatArray | None,
    max_iter: int,
) -> tuple[FloatArray, float, bool]:
    """Damped Newton solve of the steady or implicit-step equations on diffusion nodes.

    Inputs:
        cn (CompiledNetwork).
        temps0 (FloatArray (N,)): start point; boundary entries must already be set.
        loads_w (FloatArray (N,)): heat loads.
        states (Sequence[bool]): switch states, fixed during the solve.
        cap_over_h (FloatArray (F,) | None): ``C_i / (beta h)`` per diffusion node for an
            implicit step, or None for a steady solve.
        target_k (FloatArray (F,) | None): the history combination ``a1 T_n + a2 T_(n-1)``
            on diffusion nodes; used only with ``cap_over_h``.
        max_iter (int): iteration limit.
    Outputs: tuple (temps (FloatArray (N,)), largest absolute equation residual in W,
    converged (bool)).
    Notes: the equations are ``R_f(T) = 0`` (steady) or
    ``R_f(T) - cap_over_h * (T_f - target) = 0`` (step). A node has converged when its
    residual is below ``1e-6 W + 8 eps * scale_i``, with ``scale_i = |J_ii| |T_i| +
    |load_i|`` the size of the terms being balanced (``J_ii`` includes ``cap_over_h``,
    eps the float64 machine epsilon). For ordinary networks the second term is below
    1e-9 W, so the steady balance is still 1e-6 W; it matters only when ``C / h`` is so
    large (above about 1e7 W/K) that round-off in ``cap_over_h * T`` alone exceeds 1e-6 W.
    In step mode a regular Newton step whose largest entry is below 1e-10 K also ends
    the solve as converged (the step is applied first); this is the fallback when even
    the scaled residual cannot resolve. The step criterion is not used for steady solves,
    whose Jacobian can be singular. A singular Jacobian falls back to least squares.
    """
    g, q_max = link_conductances(cn, states)
    free = cn.free_idx
    temps = temps0.copy()  # np.ndarray[float64, (N,)]
    load_abs = np.abs(loads_w[free])  # np.ndarray[float64, (F,)]
    stepping = cap_over_h is not None and target_k is not None
    worst = math.inf
    for _ in range(max_iter + 1):
        res, jac = residual_jacobian(cn, temps, loads_w, g, q_max, with_jacobian=True)
        assert jac is not None
        f = res[free]  # (F,)
        jff = jac[np.ix_(free, free)]  # (F, F)
        if cap_over_h is not None and target_k is not None:
            f = f - cap_over_h * (temps[free] - target_k)
            jff = jff - np.diag(cap_over_h)
        worst = float(np.max(np.abs(f))) if f.size else 0.0
        scale = np.abs(np.diag(jff)) * np.abs(temps[free]) + load_abs  # (F,)
        if bool(np.all(np.abs(f) < _TOL_W + _ROUNDOFF_FACTOR * scale)):
            return temps, worst, True
        regular = True
        try:
            step = np.linalg.solve(jff, -f)  # (F,)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(jff, -f, rcond=None)[0]
            regular = False
        big = float(np.max(np.abs(step)))
        if not math.isfinite(big):
            return temps, worst, False
        if stepping and regular and big < _TOL_STEP_K:
            temps[free] = temps[free] + step
            return temps, worst, True
        if big > _MAX_STEP_K:
            step = step * (_MAX_STEP_K / big)
        old = temps[free]
        temps[free] = np.maximum(old + step, 0.5 * old)
    return temps, worst, False


def _linear_guess(cn: CompiledNetwork, loads_w: FloatArray, states: Sequence[bool]) -> FloatArray:
    """Linearized steady solve about the mean boundary temperature, clipped to a safe range.

    Inputs: cn (CompiledNetwork); loads_w (FloatArray (N,)); states (Sequence[bool]).
    Outputs: FloatArray (N,), K, boundary entries at their prescribed values.
    Notes: one Newton step from a uniform field at the mean boundary temperature, with the
    soft limit inactive (zero flow there). See the module notes for the clip range.
    """
    t_bnd = cn.node_temp_k[cn.boundary]  # (B,)
    t_mean = float(np.mean(t_bnd))
    uniform = np.full(cn.n, t_mean)  # (N,)
    g, q_max = link_conductances(cn, states)
    res, jac = residual_jacobian(cn, uniform, loads_w, g, q_max, with_jacobian=True)
    assert jac is not None
    free = cn.free_idx
    bnd = np.flatnonzero(cn.boundary)
    rhs = -(res[free] + jac[np.ix_(free, bnd)] @ (t_bnd - t_mean))  # (F,)
    jff = jac[np.ix_(free, free)]  # (F, F)
    try:
        d_free = np.linalg.solve(jff, rhs)
    except np.linalg.LinAlgError:
        d_free = np.linalg.lstsq(jff, rhs, rcond=None)[0]
    guess = cn.node_temp_k.copy()  # np.ndarray[float64, (N,)]
    lo = 0.5 * float(np.min(t_bnd))
    hi = max(2.0 * float(np.max(t_bnd)), _GUESS_CEILING_K)
    guess[free] = np.clip(np.nan_to_num(t_mean + d_free, nan=t_mean), lo, hi)
    return guess


def _check_loads(cn: CompiledNetwork, loads_w: FloatArray) -> FloatArray:
    """Return loads as a float array of shape (N,), raising ValueError otherwise.

    Inputs: cn (CompiledNetwork); loads_w (FloatArray).
    Outputs: FloatArray (N,).
    """
    loads = np.asarray(loads_w, dtype=np.float64)  # (N,)
    if loads.shape != (cn.n,):
        raise ValueError(f"loads must have shape ({cn.n},)")
    return loads


def _steady_compiled(
    cn: CompiledNetwork,
    loads: FloatArray,
    states: tuple[bool, ...],
    guess_k: FloatArray | None,
) -> SteadyResult:
    """Steady solve on a compiled network for fixed switch states.

    Inputs: cn (CompiledNetwork); loads (FloatArray (N,)); states (tuple[bool, ...]);
    guess_k (FloatArray (N,) | None).
    Outputs: SteadyResult.
    """
    if guess_k is None:
        start = _linear_guess(cn, loads, states)
    else:
        start = np.asarray(guess_k, dtype=np.float64).copy()
        if start.shape != (cn.n,):
            raise ValueError(f"guess_k must have shape ({cn.n},)")
        start[cn.boundary] = cn.node_temp_k[cn.boundary]
        start = np.maximum(start, 1.0e-3)
    temps, worst, ok = _newton(cn, start, loads, states, None, None, _MAX_ITER_STEADY)
    consistent = update_switches_c(cn, temps, states) == states
    return SteadyResult(
        node_names=cn.names,
        temps_k=temps,
        residual_w=worst,
        converged=ok,
        switch_on=states,
        self_consistent=consistent,
    )


def solve_steady(
    net: Network,
    loads_w: FloatArray,
    switch_on: Sequence[bool] | None = None,
    guess_k: FloatArray | None = None,
) -> SteadyResult:
    """Solve for the steady temperatures of a network for fixed switch states.

    Inputs:
        net (Network): validated on entry (ValueError if bad).
        loads_w (FloatArray (N,)): heat loads, W; boundary entries ignored.
        switch_on (Sequence[bool] | None): switch states; None means
            ``initial_switch_states``.
        guess_k (FloatArray (N,) | None): start temperatures, K; None means a linearized
            solve about the mean boundary temperature.
    Outputs: SteadyResult. ``converged`` is True when every diffusion-node residual is
    below 1e-6 W plus a round-off allowance of ``8 eps`` times the size of the balanced
    terms (below 1e-9 W for ordinary networks; see ``_newton``). ``self_consistent`` is
    True when ``update_switches`` at the solution returns the assumed states.
    Notes: damped Newton with an analytic Jacobian; see the module notes.
    """
    validate(net)
    cn = compile_network(net)
    loads = _check_loads(cn, loads_w)
    states = cn.sw_initial if switch_on is None else tuple(bool(s) for s in switch_on)
    if len(states) != cn.sw_cond.size:
        raise ValueError(f"expected {cn.sw_cond.size} switch states")
    return _steady_compiled(cn, loads, states, guess_k)


def solve_steady_branches(net: Network, loads_w: FloatArray) -> tuple[SteadyResult, ...]:
    """Solve the steady state for every combination of switch states.

    Inputs: net (Network); loads_w (FloatArray (N,)), W.
    Outputs: tuple[SteadyResult, ...], the converged and self-consistent solutions, in
    the order of ``itertools.product((False, True), repeat=K)``. More than one result
    means the network is multistable; zero results means no consistent steady state
    exists (for example a switch that would chatter).
    Notes: raises ValueError for more than 4 switches.
    """
    validate(net)
    cn = compile_network(net)
    k = int(cn.sw_cond.size)
    if k > _MAX_BRANCH_SWITCHES:
        raise ValueError(f"too many switches for branch enumeration: {k}")
    loads = _check_loads(cn, loads_w)
    found: list[SteadyResult] = []
    for combo in itertools.product((False, True), repeat=k):
        res = _steady_compiled(cn, loads, tuple(combo), None)
        if res.converged and res.self_consistent:
            found.append(res)
    return tuple(found)


def _time_grid(schedule: LoadSchedule, t_end_s: float, dt_s: float) -> FloatArray:
    """Build the output time grid from 0 to t_end_s.

    Inputs: schedule (LoadSchedule); t_end_s (float), s; dt_s (float), s, largest step.
    Outputs: FloatArray (S + 1,), s, starting at 0 and ending at t_end_s.
    Notes: lands on every kink or step of the load; points closer than 1e-9 s merge.
    """
    if not (t_end_s > 0.0 and dt_s > 0.0):
        raise ValueError("t_end_s and dt_s must be positive")
    knots = np.concatenate([[0.0], breakpoints(schedule, t_end_s), [t_end_s]])  # (B + 2,)
    knots = np.unique(knots)
    keep = np.append(np.diff(knots) > 1.0e-9, True)
    keep[0] = True
    knots = knots[keep]
    knots[-1] = t_end_s
    pieces: list[FloatArray] = [np.array([0.0])]
    for t0, t1 in itertools.pairwise(knots):
        n_sub = max(1, math.ceil((t1 - t0) / dt_s * (1.0 - 1.0e-12)))
        pieces.append(np.linspace(t0, t1, n_sub + 1)[1:])
    return np.concatenate(pieces)


def _try_step(
    cn: CompiledNetwork,
    temps_n: FloatArray,
    hist: _History,
    h: float,
    loads_new: FloatArray,
    allow_bdf2: bool,
) -> FloatArray | None:
    """Attempt one implicit step of length h.

    Inputs: cn (CompiledNetwork); temps_n (FloatArray (N,)), current temperatures;
    hist (_History); h (float), s; loads_new (FloatArray (N,)), loads at the new time;
    allow_bdf2 (bool), False forces backward Euler.
    Outputs: FloatArray (N,) of new temperatures, or None if Newton did not converge.
    Notes: variable-step BDF2 with ``w = h / h_prev``:
    ``T - (1+w)^2/(1+2w) T_n + w^2/(1+2w) T_(n-1) = h (1+w)/(1+2w) f(T)``.
    """
    free = cn.free_idx
    cap = cn.cap_j_per_k[free]  # (F,)
    prev = hist.temps_prev
    use_bdf2 = allow_bdf2 and prev is not None and h / hist.h_prev <= _BDF2_MAX_RATIO
    if use_bdf2 and prev is not None:
        w = h / hist.h_prev
        a1 = (1.0 + w) ** 2 / (1.0 + 2.0 * w)
        a2 = -(w**2) / (1.0 + 2.0 * w)
        beta = (1.0 + w) / (1.0 + 2.0 * w)
        target = a1 * temps_n[free] + a2 * prev[free]  # (F,)
        guess = temps_n.copy()
        guess[free] = np.maximum(
            temps_n[free] + w * (temps_n[free] - prev[free]), 0.5 * temps_n[free]
        )
    else:
        beta = 1.0
        target = temps_n[free].copy()
        guess = temps_n.copy()
    temps, _, ok = _newton(
        cn, guess, loads_new, hist.states, cap / (beta * h), target, _MAX_ITER_STEP
    )
    return temps if ok else None


def _advance(
    cn: CompiledNetwork,
    schedule: LoadSchedule,
    temps_n: FloatArray,
    hist: _History,
    t0: float,
    t1: float,
    loads_new: FloatArray,
    depth: int,
) -> FloatArray:
    """Advance from t0 to t1, splitting the step in half on Newton failure.

    Inputs: cn (CompiledNetwork); schedule (LoadSchedule); temps_n (FloatArray (N,));
    hist (_History), updated in place; t0, t1 (float), s; loads_new (FloatArray (N,)),
    loads at t1; depth (int), current split depth.
    Outputs: FloatArray (N,), temperatures at t1.
    Notes: split sub-steps are backward Euler. Switch states are not updated inside a
    split; the caller updates them after the whole step. Raises RuntimeError after 8
    levels of splitting.
    """
    h = t1 - t0
    new = _try_step(cn, temps_n, hist, h, loads_new, depth == 0)
    if new is not None:
        hist.temps_prev = temps_n
        hist.h_prev = h
        return new
    if depth >= _MAX_SPLIT_DEPTH:
        raise RuntimeError(f"implicit step did not converge at t = {t1:.6g} s")
    t_mid = 0.5 * (t0 + t1)
    loads_mid = loads_at_times(schedule, np.array([t_mid]))[0]
    hist.temps_prev = None
    mid = _advance(cn, schedule, temps_n, hist, t0, t_mid, loads_mid, depth + 1)
    hist.temps_prev = None
    end = _advance(cn, schedule, mid, hist, t_mid, t1, loads_new, depth + 1)
    hist.temps_prev = None
    return end


def _integrate(
    cn: CompiledNetwork,
    schedule: LoadSchedule,
    grid: FloatArray,
    loads: FloatArray,
    start_k: FloatArray,
    hist: _History,
) -> tuple[FloatArray, BoolArray]:
    """Integrate over a precomputed grid.

    Inputs: cn (CompiledNetwork); schedule (LoadSchedule); grid (FloatArray (S + 1,)), s;
    loads (FloatArray (S + 1, N)), loads on the grid; start_k (FloatArray (N,)); hist
    (_History), updated in place.
    Outputs: tuple (temps (FloatArray (S + 1, N)), states (BoolArray (S + 1, K))).
    Notes: switch states are updated after every accepted step; a change forces the next
    step to be backward Euler.
    """
    n_out = grid.size
    k = int(cn.sw_cond.size)
    temps_out = np.empty((n_out, cn.n))  # np.ndarray[float64, (S + 1, N)]
    states_out = np.empty((n_out, k), dtype=np.bool_)  # np.ndarray[bool, (S + 1, K)]
    temps = start_k.copy()  # np.ndarray[float64, (N,)]
    temps_out[0] = temps
    states_out[0] = hist.states
    for i in range(1, n_out):
        temps = _advance(cn, schedule, temps, hist, float(grid[i - 1]), float(grid[i]), loads[i], 0)
        new_states = update_switches_c(cn, temps, hist.states)
        if new_states != hist.states:
            hist.states = new_states
            hist.temps_prev = None
        temps_out[i] = temps
        states_out[i] = hist.states
    return temps_out, states_out


def _prepare(
    net: Network, schedule: LoadSchedule, start_k: FloatArray
) -> tuple[CompiledNetwork, FloatArray]:
    """Validate inputs and return the compiled network and a checked start vector.

    Inputs: net (Network); schedule (LoadSchedule); start_k (FloatArray (N,)).
    Outputs: tuple (CompiledNetwork, FloatArray (N,)) with boundary entries reset to their
    prescribed temperatures. Raises ValueError on bad shapes or non-positive starts.
    """
    validate(net)
    cn = compile_network(net)
    q = np.asarray(schedule.q_w)
    if q.ndim != 2 or q.shape[1] != cn.n:
        raise ValueError(f"schedule q_w must have {cn.n} columns")
    start = np.asarray(start_k, dtype=np.float64).copy()  # (N,)
    if start.shape != (cn.n,):
        raise ValueError(f"start_k must have shape ({cn.n},)")
    start[cn.boundary] = cn.node_temp_k[cn.boundary]
    if np.any(~(start > 0.0)):
        raise ValueError("start temperatures must be positive")
    return cn, start


def solve_transient(
    net: Network, schedule: LoadSchedule, start_k: FloatArray, t_end_s: float, dt_s: float
) -> TransientResult:
    """Integrate the network in time from t = 0 to t_end_s.

    Inputs:
        net (Network); schedule (LoadSchedule) with N columns.
        start_k (FloatArray (N,)): initial temperatures, K; boundary entries are replaced
            by the prescribed values.
        t_end_s (float): end time, s. dt_s (float): largest step, s.
    Outputs: TransientResult with output at every step (t = 0 included),
    ``converged=True``, ``orbits_run=0``, ``cycle_error_k=0.0``.
    Notes: variable-step BDF2 with backward-Euler restarts (see the module notes).
    Switches start at ``initial_on`` and are updated after each accepted step.
    """
    cn, start = _prepare(net, schedule, start_k)
    grid = _time_grid(schedule, t_end_s, dt_s)
    loads = loads_at_times(schedule, grid)
    hist = _History(temps_prev=None, h_prev=dt_s, states=cn.sw_initial)
    temps, states = _integrate(cn, schedule, grid, loads, start, hist)
    return TransientResult(
        node_names=cn.names,
        t_s=grid,
        temps_k=temps,
        switch_on=states,
        converged=True,
        orbits_run=0,
        cycle_error_k=0.0,
    )


def solve_cyclic(
    net: Network,
    schedule: LoadSchedule,
    dt_s: float,
    tol_k: float,
    max_orbits: int,
    start_k: FloatArray | None = None,
) -> TransientResult:
    """Integrate whole periods until the temperatures repeat.

    Inputs:
        net (Network); schedule (LoadSchedule) with ``period_s`` set.
        dt_s (float): largest step, s. tol_k (float): repeat tolerance, K.
        max_orbits (int): largest number of periods to integrate, >= 1.
        start_k (FloatArray (N,) | None): start temperatures; None means the steady
            solution for ``steady_loads(schedule)`` with the initial switch states.
    Outputs: TransientResult for the last period only, ``t_s`` from 0 to ``period_s``.
    ``converged`` is True when the estimated distance of the last period from the true
    periodic solution is below ``tol_k`` (see Notes). ``cycle_error_k`` is the raw drift
    ``d_n``, the largest absolute start-to-end difference over the last period.
    Notes:
        - The drift alone understates the error: with a slowest time constant tau the
          drift contracts by ``rho = exp(-P / tau)`` per period, and the remaining
          distance to the periodic state at the end of the period is the geometric tail
          ``d_n rho / (1 - rho)``, about ``d_n tau / P`` for slow nodes; at the start of
          the period it is ``d_n / (1 - rho)``. The solver estimates rho from the drifts
          of successive periods, as the larger of the last two ratios ``d_n / d_(n-1)``
          and ``d_(n-1) / d_(n-2)`` (only the last one after two periods), and stops when
          ``d_n / (1 - rho) < tol_k``. That start-of-period value bounds the whole
          returned period and implies ``d_n < tol_k``. At least two periods are
          therefore run, unless the drift is below 1e-12 K (already periodic to
          round-off). A ratio of 1 or more (no contraction seen yet) never converges.
        - The start state is not extrapolated with rho: with several time constants
          and switch states the extrapolated state can overshoot, and the BDF2 history
          carried across periods would no longer match it.
        - Switch states and the BDF2 history carry over between periods. The repeat
          test uses temperatures only, not switch states.
        - The default start is the steady solution of the mean loads; if that solve
          does not converge the node default temperatures are used instead.
    """
    if schedule.period_s is None:
        raise ValueError("solve_cyclic needs a periodic schedule")
    if max_orbits < 1:
        raise ValueError("max_orbits must be at least 1")
    if start_k is None:
        validate(net)
        cn0 = compile_network(net)
        first = _steady_compiled(cn0, steady_loads(schedule), cn0.sw_initial, None)
        start_k = first.temps_k if first.converged else cn0.node_temp_k
    cn, start = _prepare(net, schedule, start_k)
    period = schedule.period_s
    grid = _time_grid(schedule, period, dt_s)
    loads = loads_at_times(schedule, grid)
    hist = _History(temps_prev=None, h_prev=dt_s, states=cn.sw_initial)
    temps = start
    drifts: list[float] = []
    converged = False
    orbits = 0
    out_t = np.empty((0, cn.n))
    out_s = np.empty((0, int(cn.sw_cond.size)), dtype=np.bool_)
    while orbits < max_orbits:
        out_t, out_s = _integrate(cn, schedule, grid, loads, temps, hist)
        orbits += 1
        drifts.append(float(np.max(np.abs(out_t[-1] - out_t[0]))))
        temps = out_t[-1]
        if _cycle_error_estimate(drifts) < tol_k:
            converged = True
            break
    return TransientResult(
        node_names=cn.names,
        t_s=grid,
        temps_k=out_t,
        switch_on=out_s,
        converged=converged,
        orbits_run=orbits,
        cycle_error_k=drifts[-1] if drifts else math.inf,
    )


def _cycle_error_estimate(drifts: Sequence[float]) -> float:
    """Estimate the distance of the latest period from the periodic solution.

    Inputs: drifts (Sequence[float]), K, the largest start-to-end change of each period
    run so far, oldest first.
    Outputs: float, K, the estimated error at the start of the latest period,
    ``d_n / (1 - rho)``; 0.0 when the last drift is below 1e-12 K, and ``math.inf`` when
    it cannot be estimated yet (one period only) or no contraction is seen (``rho >= 1``).
    Notes: with geometric contraction the error at the end of the period is the tail
    ``d_n rho / (1 - rho)`` and the error at its start is that plus ``d_n``. The start
    value is returned because the error decays through the period, so it bounds every
    point of the returned period, and because it is never below the drift itself. rho is
    the larger of the last two drift ratios, which guards against a single lucky ratio
    when the drift is not yet geometric (for example in the first periods after a steady
    start, or while a switch settles).
    """
    if not drifts:
        return math.inf
    last = drifts[-1]
    if last < _CYCLE_FLOOR_K:
        return 0.0
    if len(drifts) < 2:
        return math.inf
    ratios = [
        drifts[i] / drifts[i - 1] if drifts[i - 1] > 0.0 else math.inf
        for i in range(max(1, len(drifts) - 2), len(drifts))
    ]
    rho = max(ratios)
    if not rho < 1.0:
        return math.inf
    return last / (1.0 - rho)
