"""Steady-state, multi-branch steady, transient and cyclic solvers for a lumped network.

All solvers are pure functions of their inputs: no I/O and no global state. They share
one residual and Jacobian routine (``tcs.network.residual_jacobian``) and one damped
Newton loop (``_newton``). ``OrbitStepper`` integrates a periodic schedule one orbit at
a time; ``solve_cyclic`` is built on it.

Non-obvious behavior:
    - Every tolerance and limit of the solvers comes from the configuration:
      ``SteadyConfig`` (``steady.json``) for a steady solve and ``IntegratorConfig``
      (``integrator.json``) for a time step. Only the round-off allowance, the cycle
      floor, the switch limit of the branch search and the guess ceiling are constants.
    - Newton steps are scaled so that no node moves more than ``max_step_k`` (30 K in the
      installed files) per iteration, and each node is kept above half of its previous
      value so temperatures stay positive.
    - The steady starting point is a linearized solve about the mean boundary temperature
      (radiation replaced by its tangent there). It is clipped to
      [0.5 * coldest boundary, max(2 * hottest boundary, 1000 K)] before Newton starts,
      because for a node that only radiates to a 3 K sink the linearized value is far
      too hot and the step limit would make the descent slow.
    - Switch states are fixed inside every nonlinear solve. The transient solver updates
      them only after each accepted step, so a switch changes state at most once per
      threshold crossing.
    - Time integration is variable-step BDF2. A step uses backward Euler instead when
      there is no history (the first step), right after a switch changed state, or when
      the step ratio ``h_n / h_(n-1)`` exceeds ``bdf2_max_step_ratio`` (2 in the installed
      files; variable-step BDF2 loses zero-stability above 1 + sqrt(2)). BDF2 was chosen
      because it is second order at the orbit steps (about 3.9 s apart at 1440 flux
      samples per orbit), it is L-stable for the stiff small nodes, and unlike
      Crank-Nicolson it does not ring after a load step.
    - The time grid lands on every schedule sample where the load has a kink or a step.
      Each interval between such points is split into equal steps no longer than
      ``dt_s``. A step that fails to converge is retried as two backward-Euler half steps,
      up to ``max_split_depth`` levels deep (8 in the installed files); a step that still
      fails raises RuntimeError.
    - Newton convergence is a residual below ``residual_tol_w`` (1e-6 W in the installed
      files) plus a round-off allowance that scales with the size of the balanced terms,
      so implicit steps with a very large ``C / h`` (short load steps on heavy nodes,
      pseudo-boundary nodes) still converge; an implicit step also converges when the
      Newton update is below ``step_tol_k`` (1e-10 K in the installed files).
    - ``OrbitStepper`` and ``solve_cyclic`` carry the BDF2 history and the switch states
      across orbit boundaries, so the returned orbit is a periodic solution of the
      discrete scheme. ``solve_cyclic`` stops on an estimate of the distance to the
      periodic solution (drift times ``rho / (1 - rho)`` with rho the observed per-orbit
      contraction), not on the drift.
    - Compiled time steps. A network without switches is integrated by the compiled
      kernel ``tcs.solve_kernel.integrate_steps`` when ``accel.kernel_name()`` is
      ``"compiled"`` (chosen at call time; the kernel module is imported lazily, so
      importing this module never imports Numba). The kernel makes the same decisions as
      ``_try_step`` and ``_newton``; only its LU solve rounds differently from
      ``numpy.linalg.solve``. A step that the kernel cannot finish (no convergence within
      the iteration limit, a singular matrix, a non-finite update) is made by ``_advance``
      in Python and the kernel continues after it, with the same BDF2 history as if
      Python had made every step. A network with a switch, or a run without Numba, uses
      the Python steps for the whole grid.
    - ``warm_up`` integrates a tiny switch-free network through the compiled kernel, so the
      kernel is compiled (or loaded from the Numba cache) once in the calling process.
      The solve pool calls it before its workers start, so that they load the cached
      kernel and do not all compile it at the same time.

Classes:
    OrbitSegment: one orbit (or a last part orbit) of temperatures and switch states.
    OrbitStepper: integrates a periodic schedule one orbit at a time.

Functions:
    solve_steady, solve_steady_branches, solve_transient, solve_cyclic, warm_up.

Satisfies: spec 4.4 and 8 (thermal simulation redesign); speed-up spec 8.1 items 1 to 5.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import accel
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
from .settings import IntegratorConfig, SteadyConfig
from .types import (
    SIGMA_W_PER_M2_K4,
    BoolArray,
    Conductor,
    FloatArray,
    LoadSchedule,
    Network,
    Node,
    RadLink,
    SteadyResult,
    TransientResult,
)

_ROUNDOFF_FACTOR = 8.0 * float(np.finfo(np.float64).eps)
_CYCLE_FLOOR_K = 1.0e-12
_MAX_BRANCH_SWITCHES = 4
_GUESS_CEILING_K = 1000.0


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


@dataclass(slots=True, frozen=True)
class _NewtonLimits:
    """Limits of one Newton solve, taken from a SteadyConfig or an IntegratorConfig.

    Inputs (fields):
        residual_tol_w (float): residual tolerance, W.
        step_tol_k (float): update tolerance of a time step, K (unused in a steady solve).
        max_step_k (float): largest change of a node per iteration, K.
        max_iterations (int): iteration limit.
    """

    residual_tol_w: float
    step_tol_k: float
    max_step_k: float
    max_iterations: int


def _steady_limits(cfg: SteadyConfig) -> _NewtonLimits:
    """Newton limits of a steady solve.

    Inputs: cfg (SteadyConfig). Outputs: _NewtonLimits.
    Notes: ``step_tol_k`` is set to 0; the update criterion is never used in a steady
    solve.
    """
    return _NewtonLimits(cfg.residual_tol_w, 0.0, cfg.max_step_k, cfg.max_iterations)


def _step_limits(cfg: IntegratorConfig) -> _NewtonLimits:
    """Newton limits of one implicit time step.

    Inputs: cfg (IntegratorConfig). Outputs: _NewtonLimits.
    """
    return _NewtonLimits(
        cfg.residual_tol_w, cfg.step_tol_k, cfg.max_step_k, cfg.max_iterations_per_step
    )


def _newton(
    cn: CompiledNetwork,
    temps0: FloatArray,
    loads_w: FloatArray,
    states: Sequence[bool],
    cap_over_h: FloatArray | None,
    target_k: FloatArray | None,
    limits: _NewtonLimits,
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
        limits (_NewtonLimits): tolerances, step limit and iteration limit.
    Outputs: tuple (temps (FloatArray (N,)), largest absolute equation residual in W,
    converged (bool)).
    Notes: the equations are ``R_f(T) = 0`` (steady) or
    ``R_f(T) - cap_over_h * (T_f - target) = 0`` (step). A node has converged when its
    residual is below ``residual_tol_w + 8 eps * scale_i``, with ``scale_i = |J_ii| |T_i|
    + |load_i|`` the size of the terms being balanced (``J_ii`` includes ``cap_over_h``,
    eps the float64 machine epsilon). For ordinary networks the second term is below
    1e-9 W, so the steady balance is still ``residual_tol_w``; it matters only when
    ``C / h`` is so large that round-off in ``cap_over_h * T`` alone exceeds the
    tolerance. In step mode a regular Newton step whose largest entry is below
    ``step_tol_k`` also ends the solve as converged (the step is applied first); this is
    the fallback when even the scaled residual cannot resolve. The step criterion is not
    used for steady solves, whose Jacobian can be singular. A singular Jacobian falls
    back to least squares.
    """
    g, q_max = link_conductances(cn, states)
    free = cn.free_idx
    temps = temps0.copy()  # np.ndarray[float64, (N,)]
    load_abs = np.abs(loads_w[free])  # np.ndarray[float64, (F,)]
    stepping = cap_over_h is not None and target_k is not None
    worst = math.inf
    for _ in range(limits.max_iterations + 1):
        res, jac = residual_jacobian(cn, temps, loads_w, g, q_max, with_jacobian=True)
        assert jac is not None
        f = res[free]  # (F,)
        jff = jac[np.ix_(free, free)]  # (F, F)
        if cap_over_h is not None and target_k is not None:
            f = f - cap_over_h * (temps[free] - target_k)
            jff = jff - np.diag(cap_over_h)
        worst = float(np.max(np.abs(f))) if f.size else 0.0
        scale = np.abs(np.diag(jff)) * np.abs(temps[free]) + load_abs  # (F,)
        if bool(np.all(np.abs(f) < limits.residual_tol_w + _ROUNDOFF_FACTOR * scale)):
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
        if stepping and regular and big < limits.step_tol_k:
            temps[free] = temps[free] + step
            return temps, worst, True
        if big > limits.max_step_k:
            step = step * (limits.max_step_k / big)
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
    cfg: SteadyConfig,
) -> SteadyResult:
    """Steady solve on a compiled network for fixed switch states.

    Inputs: cn (CompiledNetwork); loads (FloatArray (N,)); states (tuple[bool, ...]);
    guess_k (FloatArray (N,) | None); cfg (SteadyConfig).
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
    temps, worst, ok = _newton(cn, start, loads, states, None, None, _steady_limits(cfg))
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
    cfg: SteadyConfig,
    switch_on: Sequence[bool] | None = None,
    guess_k: FloatArray | None = None,
) -> SteadyResult:
    """Solve for the steady temperatures of a network for fixed switch states.

    Inputs:
        net (Network): validated on entry (ValueError if bad).
        loads_w (FloatArray (N,)): heat loads, W; boundary entries ignored.
        cfg (SteadyConfig): Newton tolerance, step limit and iteration limit.
        switch_on (Sequence[bool] | None): switch states; None means
            ``initial_switch_states``.
        guess_k (FloatArray (N,) | None): start temperatures, K; None means a linearized
            solve about the mean boundary temperature.
    Outputs: SteadyResult. ``converged`` is True when every diffusion-node residual is
    below ``cfg.residual_tol_w`` plus a round-off allowance of ``8 eps`` times the size of
    the balanced terms (below 1e-9 W for ordinary networks; see ``_newton``). ``self_consistent`` is
    True when ``update_switches`` at the solution returns the assumed states.
    Notes: damped Newton with an analytic Jacobian; see the module notes.
    """
    validate(net)
    cn = compile_network(net)
    loads = _check_loads(cn, loads_w)
    states = cn.sw_initial if switch_on is None else tuple(bool(s) for s in switch_on)
    if len(states) != cn.sw_cond.size:
        raise ValueError(f"expected {cn.sw_cond.size} switch states")
    return _steady_compiled(cn, loads, states, guess_k, cfg)


def solve_steady_branches(
    net: Network, loads_w: FloatArray, cfg: SteadyConfig
) -> tuple[SteadyResult, ...]:
    """Solve the steady state for every combination of switch states.

    Inputs: net (Network); loads_w (FloatArray (N,)), W; cfg (SteadyConfig).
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
        res = _steady_compiled(cn, loads, tuple(combo), None, cfg)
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
    cfg: IntegratorConfig,
) -> FloatArray | None:
    """Attempt one implicit step of length h.

    Inputs: cn (CompiledNetwork); temps_n (FloatArray (N,)), current temperatures;
    hist (_History); h (float), s; loads_new (FloatArray (N,)), loads at the new time;
    allow_bdf2 (bool), False forces backward Euler; cfg (IntegratorConfig).
    Outputs: FloatArray (N,) of new temperatures, or None if Newton did not converge.
    Notes: variable-step BDF2 with ``w = h / h_prev``:
    ``T - (1+w)^2/(1+2w) T_n + w^2/(1+2w) T_(n-1) = h (1+w)/(1+2w) f(T)``.
    """
    free = cn.free_idx
    cap = cn.cap_j_per_k[free]  # (F,)
    prev = hist.temps_prev
    use_bdf2 = allow_bdf2 and prev is not None and h / hist.h_prev <= cfg.bdf2_max_step_ratio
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
        cn, guess, loads_new, hist.states, cap / (beta * h), target, _step_limits(cfg)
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
    cfg: IntegratorConfig,
) -> FloatArray:
    """Advance from t0 to t1, splitting the step in half on Newton failure.

    Inputs: cn (CompiledNetwork); schedule (LoadSchedule); temps_n (FloatArray (N,));
    hist (_History), updated in place; t0, t1 (float), s; loads_new (FloatArray (N,)),
    loads at t1; depth (int), current split depth; cfg (IntegratorConfig).
    Outputs: FloatArray (N,), temperatures at t1.
    Notes: split sub-steps are backward Euler. Switch states are not updated inside a
    split; the caller updates them after the whole step. Raises RuntimeError after
    ``cfg.max_split_depth`` levels of splitting.
    """
    h = t1 - t0
    new = _try_step(cn, temps_n, hist, h, loads_new, depth == 0, cfg)
    if new is not None:
        hist.temps_prev = temps_n
        hist.h_prev = h
        return new
    if depth >= cfg.max_split_depth:
        raise RuntimeError(f"implicit step did not converge at t = {t1:.6g} s")
    t_mid = 0.5 * (t0 + t1)
    loads_mid = loads_at_times(schedule, np.array([t_mid]))[0]
    hist.temps_prev = None
    mid = _advance(cn, schedule, temps_n, hist, t0, t_mid, loads_mid, depth + 1, cfg)
    hist.temps_prev = None
    end = _advance(cn, schedule, mid, hist, t_mid, t1, loads_new, depth + 1, cfg)
    hist.temps_prev = None
    return end


def _integrate(
    cn: CompiledNetwork,
    schedule: LoadSchedule,
    grid: FloatArray,
    loads: FloatArray,
    start_k: FloatArray,
    hist: _History,
    cfg: IntegratorConfig,
) -> tuple[FloatArray, BoolArray]:
    """Integrate over a precomputed grid.

    Inputs: cn (CompiledNetwork); schedule (LoadSchedule); grid (FloatArray (S + 1,)), s;
    loads (FloatArray (S + 1, N)), loads on the grid; start_k (FloatArray (N,)); hist
    (_History), updated in place; cfg (IntegratorConfig).
    Outputs: tuple (temps (FloatArray (S + 1, N)), states (BoolArray (S + 1, K))).
    Notes: switch states are updated after every accepted step; a change forces the next
    step to be backward Euler. A network without switches goes to the compiled kernel
    (``_integrate_compiled``) when ``accel.kernel_name()`` is ``"compiled"``; otherwise,
    and for every network with a switch, each step is made by ``_advance`` here.
    """
    n_out = grid.size
    k = int(cn.sw_cond.size)
    temps_out = np.empty((n_out, cn.n))  # np.ndarray[float64, (S + 1, N)]
    states_out = np.empty((n_out, k), dtype=np.bool_)  # np.ndarray[bool, (S + 1, K)]
    temps = start_k.copy()  # np.ndarray[float64, (N,)]
    temps_out[0] = temps
    states_out[0] = hist.states
    if k == 0 and accel.kernel_name() == accel.KERNEL_COMPILED:
        _integrate_compiled(cn, schedule, grid, loads, temps_out, hist, cfg)
        return temps_out, states_out
    for i in range(1, n_out):
        t0, t1 = float(grid[i - 1]), float(grid[i])
        temps = _advance(cn, schedule, temps, hist, t0, t1, loads[i], 0, cfg)
        new_states = update_switches_c(cn, temps, hist.states)
        if new_states != hist.states:
            hist.states = new_states
            hist.temps_prev = None
        temps_out[i] = temps
        states_out[i] = hist.states
    return temps_out, states_out


def _kernel_steps(
    cn: CompiledNetwork,
    grid: FloatArray,
    loads: FloatArray,
    temps_out: FloatArray,
    first: int,
    hist: _History,
    g: FloatArray,
    q_max: FloatArray,
    cfg: IntegratorConfig,
) -> int:
    """Run the compiled kernel from step ``first`` and write its history back into hist.

    Inputs: cn (CompiledNetwork); grid (FloatArray (S + 1,)), s; loads (FloatArray
    (S + 1, N)), W; temps_out (FloatArray (S + 1, N)), row ``first - 1`` holds the
    current state, rows ``first`` onward are written; first (int), >= 1; hist (_History),
    updated in place; g, q_max (FloatArray (L,)) from ``link_conductances``;
    cfg (IntegratorConfig).
    Outputs: int, ``S + 1`` when every step was made, else the index of the step the
    kernel handed back (its row is not written).
    Notes: needs Numba (imports ``tcs.solve_kernel`` lazily). The kernel takes the switch
    states only through ``g`` and ``q_max``, so tests may call this with the conductances
    of an ON switch; production calls it only for networks without switches. After the
    call ``hist.temps_prev`` is a fresh array (never a view into ``temps_out``) or None.
    """
    from . import solve_kernel

    prev = (
        np.zeros(cn.n) if hist.temps_prev is None else np.array(hist.temps_prev, dtype=np.float64)
    )  # np.ndarray[float64, (N,)]
    stop, has_prev, h_prev = solve_kernel.integrate_steps(
        np.ascontiguousarray(grid, dtype=np.float64),
        np.ascontiguousarray(loads, dtype=np.float64),
        temps_out,
        first,
        cn.free_idx,
        np.ascontiguousarray(cn.cap_j_per_k[cn.free_idx]),
        cn.cond_a,
        cn.cond_b,
        g,
        q_max,
        cn.rad_a,
        cn.rad_b,
        SIGMA_W_PER_M2_K4 * cn.rad_af,
        hist.temps_prev is not None,
        prev,
        float(hist.h_prev),
        float(cfg.residual_tol_w),
        _ROUNDOFF_FACTOR,
        float(cfg.step_tol_k),
        float(cfg.max_step_k),
        int(cfg.max_iterations_per_step),
        float(cfg.bdf2_max_step_ratio),
    )
    hist.temps_prev = prev if has_prev else None
    hist.h_prev = h_prev
    return int(stop)


def _integrate_compiled(
    cn: CompiledNetwork,
    schedule: LoadSchedule,
    grid: FloatArray,
    loads: FloatArray,
    temps_out: FloatArray,
    hist: _History,
    cfg: IntegratorConfig,
) -> None:
    """Fill temps_out with the compiled kernel, handing failed steps to ``_advance``.

    Inputs: cn (CompiledNetwork) without switches; schedule (LoadSchedule); grid
    (FloatArray (S + 1,)), s; loads (FloatArray (S + 1, N)), W; temps_out (FloatArray
    (S + 1, N)), row 0 holds the start, rows 1 onward are written; hist (_History),
    updated in place; cfg (IntegratorConfig).
    Outputs: None.
    Notes: the kernel runs until a step does not converge, has a singular matrix or a
    non-finite update. That step is made by ``_advance`` (splits and least squares, a
    RuntimeError after ``max_split_depth``), from a copy of the previous row so that
    ``hist.temps_prev`` never aliases the output. The kernel then continues after it with
    the history ``_advance`` left. The result equals the Python path up to the round-off
    of the linear solve.
    """
    g, q_max = link_conductances(cn, ())
    n_out = grid.size
    first = 1
    while first < n_out:
        stop = _kernel_steps(cn, grid, loads, temps_out, first, hist, g, q_max, cfg)
        if stop >= n_out:
            return
        t0, t1 = float(grid[stop - 1]), float(grid[stop])
        temps_n = temps_out[stop - 1].copy()  # np.ndarray[float64, (N,)]
        temps_out[stop] = _advance(cn, schedule, temps_n, hist, t0, t1, loads[stop], 0, cfg)
        first = stop + 1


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
    net: Network,
    schedule: LoadSchedule,
    start_k: FloatArray,
    t_end_s: float,
    dt_s: float,
    cfg: IntegratorConfig,
) -> TransientResult:
    """Integrate the network in time from t = 0 to t_end_s.

    Inputs:
        net (Network); schedule (LoadSchedule) with N columns.
        start_k (FloatArray (N,)): initial temperatures, K; boundary entries are replaced
            by the prescribed values.
        t_end_s (float): end time, s. dt_s (float): largest step, s.
        cfg (IntegratorConfig): Newton and BDF2 settings of a time step.
    Outputs: TransientResult with output at every step (t = 0 included),
    ``converged=True``, ``orbits_run=0``, ``cycle_error_k=0.0``.
    Notes: variable-step BDF2 with backward-Euler restarts (see the module notes).
    Switches start at ``initial_on`` and are updated after each accepted step.
    """
    cn, start = _prepare(net, schedule, start_k)
    grid = _time_grid(schedule, t_end_s, dt_s)
    loads = loads_at_times(schedule, grid)
    hist = _History(temps_prev=None, h_prev=dt_s, states=cn.sw_initial)
    temps, states = _integrate(cn, schedule, grid, loads, start, hist, cfg)
    return TransientResult(
        node_names=cn.names,
        t_s=grid,
        temps_k=temps,
        switch_on=states,
        converged=True,
        orbits_run=0,
        cycle_error_k=0.0,
    )


def warm_up(cfg: IntegratorConfig) -> bool:
    """Compile (or load from the cache) the time-step kernel in this process.

    Inputs: cfg (IntegratorConfig): the settings the cases will use.
    Outputs: bool: True when the compiled kernel ran; False without Numba (or with the
        test hook set), in which case nothing is integrated.
    Notes: a three-step transient of one node with a conductor and a radiation link to a
        boundary node: the argument types of the kernel are those of every production
        call, so no later call compiles again.
    """
    if accel.kernel_name() != accel.KERNEL_COMPILED:
        return False
    net = Network(
        (Node("n", 1000.0, False, 300.0), Node("b", 0.0, True, 290.0)),
        (Conductor("nb", "n", "b", 1.0, None),),
        (RadLink("rad:n:b", "n", "b", 0.01),),
    )
    schedule = LoadSchedule(np.array([0.0]), np.array([[1.0, 0.0]]), None)
    solve_transient(net, schedule, np.array([300.0, 290.0]), 30.0, 10.0, cfg)
    return True


@dataclass(slots=True, frozen=True)
class OrbitSegment:
    """One orbit, or the last part of an orbit, integrated by ``OrbitStepper``.

    Inputs (fields):
        t_s (FloatArray (S + 1,)): s from the start of this orbit; row 0 is 0.
        temps_k (FloatArray (S + 1, N)): temperatures, K; row 0 is the start state.
        switch_on (BoolArray (S + 1, K)): switch states after each step.
    """

    t_s: FloatArray  # np.ndarray[float64, (S + 1,)]
    temps_k: FloatArray  # np.ndarray[float64, (S + 1, N)]
    switch_on: BoolArray  # np.ndarray[bool, (S + 1, K)]


class OrbitStepper:
    """Integrate a periodic schedule one orbit at a time.

    Inputs:
        net (Network): validated and compiled once.
        schedule (LoadSchedule): must have ``period_s`` set (ValueError otherwise).
        start_k (FloatArray (N,)): start temperatures, K; boundary entries are replaced.
        dt_s (float): largest step, s.
        cfg (IntegratorConfig): Newton and BDF2 settings of a time step.
    Notes:
        - The period grid and its loads are built once. Every ``step`` uses the same
          grid, so the arithmetic of each orbit is the same as in ``solve_cyclic``.
        - The BDF2 history (previous state and step) and the switch states carry over
          from one call to the next, as in one long ``solve_transient``. The history
          starts empty (backward Euler first) with ``h_prev = dt_s``.
        - ``step_to(t_s)`` with ``t_s`` below the period ends the stepper; any further
          ``step`` or ``step_to`` raises ValueError.
    """

    __slots__ = (
        "_cn",
        "_schedule",
        "_dt_s",
        "_cfg",
        "_period",
        "_grid",
        "_loads",
        "_hist",
        "_temps",
        "_orbits",
        "_finished",
    )

    def __init__(
        self,
        net: Network,
        schedule: LoadSchedule,
        start_k: FloatArray,
        dt_s: float,
        cfg: IntegratorConfig,
    ) -> None:
        """Validate, compile, and build the period grid and its loads.

        Inputs: see the class docstring. Outputs: None.
        """
        if schedule.period_s is None:
            raise ValueError("OrbitStepper needs a periodic schedule")
        cn, start = _prepare(net, schedule, start_k)
        self._cn = cn
        self._schedule = schedule
        self._dt_s = dt_s
        self._cfg = cfg
        self._period: float = schedule.period_s
        self._grid = _time_grid(schedule, self._period, dt_s)  # np.ndarray[float64, (S + 1,)]
        self._loads = loads_at_times(schedule, self._grid)  # np.ndarray[float64, (S + 1, N)]
        self._hist = _History(temps_prev=None, h_prev=dt_s, states=cn.sw_initial)
        self._temps: FloatArray = start  # np.ndarray[float64, (N,)]
        self._orbits = 0
        self._finished = False

    @property
    def period_s(self) -> float:
        """Period of the schedule. Outputs: float, s."""
        return self._period

    @property
    def node_names(self) -> tuple[str, ...]:
        """Node names in column order. Outputs: tuple[str, ...]."""
        return self._cn.names

    @property
    def orbits_done(self) -> int:
        """Whole orbits integrated so far. Outputs: int."""
        return self._orbits

    @property
    def temps_k(self) -> FloatArray:
        """Current state. Outputs: FloatArray (N,), K, a copy."""
        return self._temps.copy()

    def _run(self, grid: FloatArray, loads: FloatArray) -> OrbitSegment:
        """Integrate over a grid from the current state and keep the end state.

        Inputs: grid (FloatArray (S + 1,)), s from the start of the orbit; loads
        (FloatArray (S + 1, N)), W. Outputs: OrbitSegment.
        """
        if self._finished:
            raise ValueError("the stepper ended with a part orbit; it cannot go on")
        temps, states = _integrate(
            self._cn, self._schedule, grid, loads, self._temps, self._hist, self._cfg
        )
        self._temps = temps[-1].copy()
        return OrbitSegment(t_s=grid.copy(), temps_k=temps, switch_on=states)

    def step(self) -> OrbitSegment:
        """Integrate one whole period from the current state.

        Outputs: OrbitSegment with ``t_s`` from 0 to the period.
        """
        segment = self._run(self._grid, self._loads)
        self._orbits += 1
        return segment

    def step_to(self, t_s: float) -> OrbitSegment:
        """Integrate the first ``t_s`` seconds of the next orbit.

        Inputs: t_s (float), s, in (0, period].
        Outputs: OrbitSegment with ``t_s`` from 0 to ``t_s``.
        Notes: the grid lands on the breakpoints of the part; the loads are the schedule
        at those times. ``t_s`` equal to the period counts as a whole orbit and the
        stepper goes on; a shorter part ends it.
        """
        if not 0.0 < t_s <= self._period:
            raise ValueError("t_s must be above 0 and at most the period")
        grid = _time_grid(self._schedule, t_s, self._dt_s)  # np.ndarray[float64, (S + 1,)]
        loads = loads_at_times(self._schedule, grid)  # np.ndarray[float64, (S + 1, N)]
        segment = self._run(grid, loads)
        if t_s < self._period:
            self._finished = True
        else:
            self._orbits += 1
        return segment


def solve_cyclic(
    net: Network,
    schedule: LoadSchedule,
    dt_s: float,
    tol_k: float,
    max_orbits: int,
    steady: SteadyConfig,
    integrator: IntegratorConfig,
    start_k: FloatArray | None = None,
) -> TransientResult:
    """Integrate whole periods until the temperatures repeat.

    Inputs:
        net (Network); schedule (LoadSchedule) with ``period_s`` set.
        dt_s (float): largest step, s. tol_k (float): repeat tolerance, K.
        max_orbits (int): largest number of periods to integrate, >= 1.
        steady (SteadyConfig): settings of the default start solve.
        integrator (IntegratorConfig): Newton and BDF2 settings of a time step.
        start_k (FloatArray (N,) | None): start temperatures; None means the steady
            solution for ``steady_loads(schedule)`` with the initial switch states.
    Outputs: TransientResult for the last period only, ``t_s`` from 0 to ``period_s``.
    ``converged`` is True when the estimated distance of the last period from the true
    periodic solution is below ``tol_k`` (see Notes). ``cycle_error_k`` is the raw drift
    ``d_n``, the largest absolute start-to-end difference over the last period.
    Notes:
        - The orbits are integrated by ``OrbitStepper``.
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
        first = _steady_compiled(cn0, steady_loads(schedule), cn0.sw_initial, None, steady)
        start_k = first.temps_k if first.converged else cn0.node_temp_k
    stepper = OrbitStepper(net, schedule, start_k, dt_s, integrator)
    drifts: list[float] = []
    converged = False
    segment = stepper.step()
    while True:
        drifts.append(float(np.max(np.abs(segment.temps_k[-1] - segment.temps_k[0]))))
        if _cycle_error_estimate(drifts) < tol_k:
            converged = True
            break
        if stepper.orbits_done >= max_orbits:
            break
        segment = stepper.step()
    return TransientResult(
        node_names=stepper.node_names,
        t_s=segment.t_s,
        temps_k=segment.temps_k,
        switch_on=segment.switch_on,
        converged=converged,
        orbits_run=stepper.orbits_done,
        cycle_error_k=drifts[-1],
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
