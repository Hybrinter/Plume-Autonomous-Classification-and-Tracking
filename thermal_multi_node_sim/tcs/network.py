"""Network assembly, validation, heat-flow helpers and load-schedule lookup.

This module holds the physics of a lumped network that does not depend on a solver:
the flow through each conductor and radiation link, the heat imbalance at each node,
the switch update rule, and load lookup from a ``LoadSchedule``. The solvers in
``tcs.solve`` call the private-by-convention helpers on a ``CompiledNetwork`` so that
the steady and transient paths share one residual and one Jacobian.

Non-obvious behavior:
    - ``compile_network`` resolves node names to integer indices once. Every public
      function that takes a ``Network`` compiles it on each call; solvers compile once.
    - The soft power limit of an ON switch is ``Q = Q_lin / (1 + (|Q_lin| / q_max)^8)^(1/8)``.
      Its derivative with respect to ``Q_lin`` is exactly ``(1 + r^8)^(-9/8)`` with
      ``r = |Q_lin| / q_max``, which the Jacobian uses as a tangent-conductance factor.
    - The switch state is an input. It changes only through ``update_switches``, which a
      solver calls between time steps, never inside a nonlinear solve.
    - ``validate`` treats a link as able to carry heat if its conductance (largest of the
      ON and OFF values for a switch) or area factor is positive. A diffusion node that
      reaches no boundary node through such links has no steady state and is rejected.
    - Load schedules use linear interpolation. A periodic schedule wraps from its last
      sample back to the first sample at ``period_s``. A non-periodic schedule holds its
      last sample.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .types import (
    SIGMA_W_PER_M2_K4,
    FloatArray,
    LoadSchedule,
    Network,
    SwitchSense,
)

IntArray = npt.NDArray[np.int64]

_SENSE_COLDER = 0
_SENSE_A = 1
_SENSE_B = 2
_RATIO_CLIP = 1.0e30


@dataclass(slots=True, frozen=True)
class CompiledNetwork:
    """Index-resolved, array form of a ``Network`` for fast residual evaluation.

    Inputs (fields):
        n (int): number of nodes N.
        names (tuple[str, ...]): node names in matrix order.
        boundary (BoolArray): True for prescribed-temperature nodes.
        free_idx (IntArray): indices of diffusion nodes.
        cap_j_per_k (FloatArray): capacitance of each node (boundary entries unused).
        node_temp_k (FloatArray): ``temp_k`` of each node.
        cond_a, cond_b (IntArray): end-node indices of each conductor.
        cond_g (FloatArray): fixed conductance of each conductor (switched entries unused).
        sw_cond (IntArray): conductor index of each switch, in switch order.
        sw_g_on, sw_g_off, sw_t_on, sw_t_off, sw_q_max (FloatArray): switch parameters.
        sw_sense (IntArray): sensed temperature code (colder end, node a, node b).
        sw_initial (tuple[bool, ...]): initial switch states.
        rad_a, rad_b (IntArray): end-node indices of each radiation link.
        rad_af (FloatArray): area factor of each radiation link.
        jac_idx (IntArray): flat (row * N + col) indices of the Jacobian entries in the
            order conductors [aa, ab, ba, bb] then radiation links [aa, ab, ba, bb].
    Notes: build it only with ``compile_network``.
    """

    n: int
    names: tuple[str, ...]
    boundary: npt.NDArray[np.bool_]  # np.ndarray[bool, (N,)]
    free_idx: IntArray  # np.ndarray[int64, (F,)]
    cap_j_per_k: FloatArray  # np.ndarray[float64, (N,)]
    node_temp_k: FloatArray  # np.ndarray[float64, (N,)]
    cond_a: IntArray  # np.ndarray[int64, (L,)]
    cond_b: IntArray  # np.ndarray[int64, (L,)]
    cond_g: FloatArray  # np.ndarray[float64, (L,)]
    sw_cond: IntArray  # np.ndarray[int64, (K,)]
    sw_g_on: FloatArray  # np.ndarray[float64, (K,)]
    sw_g_off: FloatArray  # np.ndarray[float64, (K,)]
    sw_t_on: FloatArray  # np.ndarray[float64, (K,)]
    sw_t_off: FloatArray  # np.ndarray[float64, (K,)]
    sw_q_max: FloatArray  # np.ndarray[float64, (K,)]
    sw_sense: IntArray  # np.ndarray[int64, (K,)]
    sw_initial: tuple[bool, ...]
    rad_a: IntArray  # np.ndarray[int64, (R,)]
    rad_b: IntArray  # np.ndarray[int64, (R,)]
    rad_af: FloatArray  # np.ndarray[float64, (R,)]
    jac_idx: IntArray  # np.ndarray[int64, (4 L + 4 R,)]


def _sense_code(sense: SwitchSense) -> int:
    """Map a ``SwitchSense`` to its integer code.

    Inputs: sense (SwitchSense).
    Outputs: int, one of the module ``_SENSE_*`` codes.
    """
    if sense is SwitchSense.NODE_A:
        return _SENSE_A
    if sense is SwitchSense.NODE_B:
        return _SENSE_B
    return _SENSE_COLDER


def compile_network(net: Network) -> CompiledNetwork:
    """Resolve a network into index arrays.

    Inputs: net (Network). It is not validated here; call ``validate`` first.
    Outputs: CompiledNetwork.
    Notes: raises ValueError if a link names an unknown node.
    """
    n = len(net.nodes)
    pos = {node.name: i for i, node in enumerate(net.nodes)}

    def look(name: str) -> int:
        """Return the index of a node name, raising ValueError if unknown.

        Inputs: name (str). Outputs: int.
        """
        if name not in pos:
            raise ValueError(f"unknown node: {name}")
        return pos[name]

    boundary = np.array([nd.boundary for nd in net.nodes], dtype=np.bool_)  # (N,)
    cond_a = np.array([look(c.node_a) for c in net.conductors], dtype=np.int64)  # (L,)
    cond_b = np.array([look(c.node_b) for c in net.conductors], dtype=np.int64)  # (L,)
    cond_g = np.array([c.g_w_per_k for c in net.conductors], dtype=np.float64)  # (L,)
    sw_list = [(i, c.switch) for i, c in enumerate(net.conductors) if c.switch is not None]
    rad_a = np.array([look(r.node_a) for r in net.rad_links], dtype=np.int64)  # (R,)
    rad_b = np.array([look(r.node_b) for r in net.rad_links], dtype=np.int64)  # (R,)
    jac_idx = np.concatenate(
        [
            cond_a * n + cond_a,
            cond_a * n + cond_b,
            cond_b * n + cond_a,
            cond_b * n + cond_b,
            rad_a * n + rad_a,
            rad_a * n + rad_b,
            rad_b * n + rad_a,
            rad_b * n + rad_b,
        ]
    ).astype(np.int64)  # (4 L + 4 R,)
    return CompiledNetwork(
        n=n,
        names=net.node_names(),
        boundary=boundary,
        free_idx=np.flatnonzero(~boundary).astype(np.int64),
        cap_j_per_k=np.array([nd.capacitance_j_per_k for nd in net.nodes], dtype=np.float64),
        node_temp_k=np.array([nd.temp_k for nd in net.nodes], dtype=np.float64),
        cond_a=cond_a,
        cond_b=cond_b,
        cond_g=cond_g,
        sw_cond=np.array([i for i, _ in sw_list], dtype=np.int64),
        sw_g_on=np.array([s.g_on_w_per_k for _, s in sw_list], dtype=np.float64),
        sw_g_off=np.array([s.g_off_w_per_k for _, s in sw_list], dtype=np.float64),
        sw_t_on=np.array([s.t_on_k for _, s in sw_list], dtype=np.float64),
        sw_t_off=np.array([s.t_off_k for _, s in sw_list], dtype=np.float64),
        sw_q_max=np.array([s.q_max_w for _, s in sw_list], dtype=np.float64),
        sw_sense=np.array([_sense_code(s.sense) for _, s in sw_list], dtype=np.int64),
        sw_initial=tuple(s.initial_on for _, s in sw_list),
        rad_a=rad_a,
        rad_b=rad_b,
        rad_af=np.array([r.area_factor_m2 for r in net.rad_links], dtype=np.float64),
        jac_idx=jac_idx,
    )


def validate(net: Network) -> None:
    """Check a network for errors that make it unsolvable or ill-defined.

    Inputs: net (Network).
    Outputs: None. Raises ValueError on the first problem found.
    Notes: rejects duplicate node names, links to unknown nodes, a link from a node to
    itself, non-positive capacitance on a diffusion node, a non-positive or non-finite
    node temperature, a negative or non-finite conductance or area factor, a non-positive switch
    ``q_max_w``, ``t_off_k > t_on_k``, and any diffusion node that reaches no boundary node
    through links that can carry heat.
    """
    names = [nd.name for nd in net.nodes]
    if len(set(names)) != len(names):
        raise ValueError("duplicate node names")
    known = set(names)
    for nd in net.nodes:
        if not math.isfinite(nd.temp_k) or nd.temp_k <= 0.0:
            raise ValueError(f"node {nd.name}: temperature must be positive and finite")
        if not nd.boundary and not nd.capacitance_j_per_k > 0.0:
            raise ValueError(f"node {nd.name}: capacitance must be positive")
    edges: list[tuple[str, str]] = []
    for c in net.conductors:
        if c.node_a not in known or c.node_b not in known:
            raise ValueError(f"conductor {c.name}: unknown node")
        if c.node_a == c.node_b:
            raise ValueError(f"conductor {c.name}: both ends on one node")
        sw = c.switch
        if sw is None:
            if not (c.g_w_per_k >= 0.0 and math.isfinite(c.g_w_per_k)):
                raise ValueError(f"conductor {c.name}: negative or non-finite conductance")
            g_max = c.g_w_per_k
        else:
            if not all(g >= 0.0 and math.isfinite(g) for g in (sw.g_on_w_per_k, sw.g_off_w_per_k)):
                raise ValueError(f"conductor {c.name}: negative or non-finite switch conductance")
            if not sw.q_max_w > 0.0:
                raise ValueError(f"conductor {c.name}: q_max_w must be positive")
            if sw.t_off_k > sw.t_on_k:
                raise ValueError(f"conductor {c.name}: t_off_k above t_on_k")
            g_max = max(sw.g_on_w_per_k, sw.g_off_w_per_k)
        if g_max > 0.0:
            edges.append((c.node_a, c.node_b))
    for r in net.rad_links:
        if r.node_a not in known or r.node_b not in known:
            raise ValueError(f"radiation link {r.name}: unknown node")
        if r.node_a == r.node_b:
            raise ValueError(f"radiation link {r.name}: both ends on one node")
        if not (r.area_factor_m2 >= 0.0 and math.isfinite(r.area_factor_m2)):
            raise ValueError(f"radiation link {r.name}: negative or non-finite area factor")
        if r.area_factor_m2 > 0.0:
            edges.append((r.node_a, r.node_b))
    adjacency: dict[str, list[str]] = {name: [] for name in names}
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    reached = {nd.name for nd in net.nodes if nd.boundary}
    stack = list(reached)
    while stack:
        cur = stack.pop()
        for nxt in adjacency[cur]:
            if nxt not in reached:
                reached.add(nxt)
                stack.append(nxt)
    for nd in net.nodes:
        if not nd.boundary and nd.name not in reached:
            raise ValueError(f"node {nd.name}: no path to a boundary node")


def n_switches(net: Network) -> int:
    """Count the conductors that carry a switch.

    Inputs: net (Network).
    Outputs: int, the number of switches K.
    """
    return sum(1 for c in net.conductors if c.switch is not None)


def initial_switch_states(net: Network) -> tuple[bool, ...]:
    """Return the ``initial_on`` flag of every switch, in switch order.

    Inputs: net (Network).
    Outputs: tuple[bool, ...] of length K.
    """
    return tuple(c.switch.initial_on for c in net.conductors if c.switch is not None)


def _check_states(cn: CompiledNetwork, switch_on: Sequence[bool]) -> npt.NDArray[np.bool_]:
    """Convert switch states to an array and check the count.

    Inputs: cn (CompiledNetwork), switch_on (Sequence[bool]).
    Outputs: BoolArray (K,). Raises ValueError on a length mismatch.
    """
    on = np.array(list(switch_on), dtype=np.bool_)  # (K,)
    if on.shape != (cn.sw_cond.size,):
        raise ValueError(f"expected {cn.sw_cond.size} switch states, got {on.size}")
    return on


def link_conductances(
    cn: CompiledNetwork, switch_on: Sequence[bool]
) -> tuple[FloatArray, FloatArray]:
    """Return the conductance and power limit of every conductor for given switch states.

    Inputs: cn (CompiledNetwork), switch_on (Sequence[bool]) of length K.
    Outputs: tuple (g (FloatArray (L,)), q_max (FloatArray (L,))). ``q_max`` is ``inf``
    for a plain conductor and for an OFF switch.
    """
    on = _check_states(cn, switch_on)
    g = cn.cond_g.copy()  # np.ndarray[float64, (L,)]
    q_max = np.full(cn.cond_g.size, np.inf)  # np.ndarray[float64, (L,)]
    g[cn.sw_cond] = np.where(on, cn.sw_g_on, cn.sw_g_off)
    q_max[cn.sw_cond] = np.where(on, cn.sw_q_max, np.inf)
    return g, q_max


def _limited(q_lin: FloatArray, q_max: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Apply the soft power limit to linear flows.

    Inputs: q_lin (FloatArray (L,)), linear flow a to b in W; q_max (FloatArray (L,)).
    Outputs: tuple (q (FloatArray (L,)), dq_dqlin (FloatArray (L,))).
    Notes: the ratio is clipped at 1e30 so ``r^8`` cannot overflow.
    """
    ratio = np.minimum(np.abs(q_lin) / q_max, _RATIO_CLIP)  # (L,)
    s = 1.0 + ratio**8  # (L,)
    return q_lin * s ** (-0.125), s ** (-1.125)


def cond_flows_c(
    cn: CompiledNetwork, temps_k: FloatArray, g: FloatArray, q_max: FloatArray
) -> FloatArray:
    """Return conductor flows a to b with the soft limit, compiled form.

    Inputs: cn (CompiledNetwork); temps_k (FloatArray (N,)); g, q_max (FloatArray (L,))
    from ``link_conductances``.
    Outputs: FloatArray (L,), W.
    """
    q_lin = g * (temps_k[cn.cond_a] - temps_k[cn.cond_b])  # (L,)
    return _limited(q_lin, q_max)[0]


def rad_flows_c(cn: CompiledNetwork, temps_k: FloatArray) -> FloatArray:
    """Return radiation-link flows a to b, compiled form.

    Inputs: cn (CompiledNetwork); temps_k (FloatArray (N,)).
    Outputs: FloatArray (R,), W.
    """
    return SIGMA_W_PER_M2_K4 * cn.rad_af * (temps_k[cn.rad_a] ** 4 - temps_k[cn.rad_b] ** 4)


def _scatter(idx: IntArray, weights: FloatArray, size: int) -> FloatArray:
    """Sum weights into bins (a typed wrapper of ``np.bincount``).

    Inputs: idx (IntArray (P,)), bin of each weight; weights (FloatArray (P,)); size (int).
    Outputs: FloatArray (size,).
    """
    return np.bincount(idx, weights=weights, minlength=size).astype(np.float64)


def residual_jacobian(
    cn: CompiledNetwork,
    temps_k: FloatArray,
    loads_w: FloatArray,
    g: FloatArray,
    q_max: FloatArray,
    with_jacobian: bool,
) -> tuple[FloatArray, FloatArray | None]:
    """Net heat into every node and its derivative with respect to every temperature.

    Inputs:
        cn (CompiledNetwork).
        temps_k (FloatArray (N,)): node temperatures, boundary nodes included.
        loads_w (FloatArray (N,)): heat loads, boundary entries ignored.
        g, q_max (FloatArray (L,)): from ``link_conductances``.
        with_jacobian (bool): False skips the Jacobian.
    Outputs: tuple (residual (FloatArray (N,)), jacobian (FloatArray (N, N)) or None).
    Notes: residual is ``Q_i - sum(flows out of i)`` and is NOT zeroed at boundary nodes;
    callers use the diffusion-node rows. The Jacobian is ``d residual_i / d T_j`` and
    includes the conduction terms, ``4 SIGMA k T^3`` radiation terms and the soft-limit
    derivative. Both are shared by the steady and transient solvers.
    """
    n = cn.n
    q_lin = g * (temps_k[cn.cond_a] - temps_k[cn.cond_b])  # (L,)
    q_c, dfac = _limited(q_lin, q_max)  # (L,), (L,)
    t_a = temps_k[cn.rad_a]  # (R,)
    t_b = temps_k[cn.rad_b]  # (R,)
    k_rad = SIGMA_W_PER_M2_K4 * cn.rad_af  # (R,)
    q_r = k_rad * (t_a**4 - t_b**4)  # (R,)
    out = (
        _scatter(cn.cond_a, q_c, n)
        - _scatter(cn.cond_b, q_c, n)
        + _scatter(cn.rad_a, q_r, n)
        - _scatter(cn.rad_b, q_r, n)
    )  # (N,)
    residual = loads_w - out  # (N,)
    if not with_jacobian:
        return residual, None
    g_t = g * dfac  # (L,)
    d_a = 4.0 * k_rad * t_a**3  # (R,)
    d_b = 4.0 * k_rad * t_b**3  # (R,)
    weights = np.concatenate([-g_t, g_t, g_t, -g_t, -d_a, d_b, d_a, -d_b])
    jac = _scatter(cn.jac_idx, weights, n * n).reshape(n, n)  # (N, N)
    return residual, jac


def conductance_matrix(net: Network, switch_on: Sequence[bool]) -> FloatArray:
    """Return the symmetric matrix of pair conductances for given switch states.

    Inputs: net (Network); switch_on (Sequence[bool]) of length K.
    Outputs: FloatArray (N, N), W/K. Entry (i, j) is the sum of conductances between i
    and j; the diagonal is zero. The power limit is ignored.
    """
    cn = compile_network(net)
    g, _ = link_conductances(cn, switch_on)
    flat = _scatter(cn.cond_a * cn.n + cn.cond_b, g, cn.n * cn.n)
    mat = flat.reshape(cn.n, cn.n)  # np.ndarray[float64, (N, N)]
    return mat + mat.T


def conductor_flows(net: Network, temps_k: FloatArray, switch_on: Sequence[bool]) -> FloatArray:
    """Return the heat flow through every conductor, a to b, with the soft limit applied.

    Inputs: net (Network); temps_k (FloatArray (N,)); switch_on (Sequence[bool]).
    Outputs: FloatArray (L,), W, in conductor order.
    """
    cn = compile_network(net)
    g, q_max = link_conductances(cn, switch_on)
    return cond_flows_c(cn, np.asarray(temps_k, dtype=np.float64), g, q_max)


def radiation_flows(net: Network, temps_k: FloatArray) -> FloatArray:
    """Return the heat flow through every radiation link, a to b.

    Inputs: net (Network); temps_k (FloatArray (N,)).
    Outputs: FloatArray (R,), W, in link order.
    """
    cn = compile_network(net)
    return rad_flows_c(cn, np.asarray(temps_k, dtype=np.float64))


def node_residual(
    net: Network, temps_k: FloatArray, loads_w: FloatArray, switch_on: Sequence[bool]
) -> FloatArray:
    """Return the net heat into every node.

    Inputs: net (Network); temps_k (FloatArray (N,)); loads_w (FloatArray (N,));
    switch_on (Sequence[bool]).
    Outputs: FloatArray (N,), W. Boundary entries are zero.
    """
    cn = compile_network(net)
    g, q_max = link_conductances(cn, switch_on)
    temps = np.asarray(temps_k, dtype=np.float64)  # (N,)
    loads = np.asarray(loads_w, dtype=np.float64)  # (N,)
    res, _ = residual_jacobian(cn, temps, loads, g, q_max, with_jacobian=False)
    res[cn.boundary] = 0.0
    return res


def update_switches_c(
    cn: CompiledNetwork, temps_k: FloatArray, switch_on: Sequence[bool]
) -> tuple[bool, ...]:
    """Apply the switch rule, compiled form. See ``update_switches``.

    Inputs: cn (CompiledNetwork); temps_k (FloatArray (N,)); switch_on (Sequence[bool]).
    Outputs: tuple[bool, ...] of length K.
    """
    on = _check_states(cn, switch_on)
    if on.size == 0:
        return ()
    t_a = temps_k[cn.cond_a[cn.sw_cond]]  # (K,)
    t_b = temps_k[cn.cond_b[cn.sw_cond]]  # (K,)
    sensed = np.where(
        cn.sw_sense == _SENSE_A,
        t_a,
        np.where(cn.sw_sense == _SENSE_B, t_b, np.minimum(t_a, t_b)),
    )  # (K,)
    new = np.where(on, ~(sensed < cn.sw_t_off), sensed > cn.sw_t_on)  # (K,)
    return tuple(bool(x) for x in new)


def update_switches(
    net: Network, temps_k: FloatArray, switch_on: Sequence[bool]
) -> tuple[bool, ...]:
    """Return the switch states that follow from the current states and temperatures.

    Inputs: net (Network); temps_k (FloatArray (N,)); switch_on (Sequence[bool]).
    Outputs: tuple[bool, ...] of length K.
    Notes: an OFF switch turns ON when the sensed temperature is strictly above
    ``t_on_k``; an ON switch turns OFF when it is strictly below ``t_off_k``. Otherwise the
    state is kept (hysteresis). The sensed temperature is the colder end, node a or node
    b, per ``SwitchSense``.
    """
    cn = compile_network(net)
    return update_switches_c(cn, np.asarray(temps_k, dtype=np.float64), switch_on)


def _extended(schedule: LoadSchedule) -> tuple[FloatArray, FloatArray]:
    """Return sample times and loads, with the wrap sample appended for a periodic schedule.

    Inputs: schedule (LoadSchedule).
    Outputs: tuple (t (FloatArray (M',)), q (FloatArray (M', N))). For a periodic
    schedule M' = M + 1 and the extra sample is ``q[0]`` at ``period_s``.
    Notes: raises ValueError on bad shapes, non-increasing times, or a last sample not
    before the period.
    """
    t = np.asarray(schedule.t_s, dtype=np.float64)  # (M,)
    q = np.asarray(schedule.q_w, dtype=np.float64)  # (M, N)
    if q.ndim != 2 or t.ndim != 1 or q.shape[0] != t.size or t.size == 0:
        raise ValueError("schedule shapes do not match")
    if t[0] != 0.0 or np.any(np.diff(t) <= 0.0):
        raise ValueError("schedule times must start at 0 and strictly increase")
    if schedule.period_s is None:
        return t, q
    if not t[-1] < schedule.period_s:
        raise ValueError("last schedule sample must be before period_s")
    return np.append(t, schedule.period_s), np.vstack([q, q[:1]])


def loads_at_times(schedule: LoadSchedule, times_s: FloatArray) -> FloatArray:
    """Return the loads at many times at once.

    Inputs: schedule (LoadSchedule); times_s (FloatArray (S,)), s, any values >= 0.
    Outputs: FloatArray (S, N), W.
    Notes: periodic schedules wrap with ``t mod period_s``; non-periodic schedules hold
    the last sample after the end. Interpolation is linear between samples.
    """
    t_ext, q_ext = _extended(schedule)
    times = np.atleast_1d(np.asarray(times_s, dtype=np.float64))  # (S,)
    if schedule.period_s is not None:
        times = np.mod(times, schedule.period_s)
    times = np.clip(times, t_ext[0], t_ext[-1])
    if t_ext.size == 1:
        return np.repeat(q_ext, times.size, axis=0)
    j = np.clip(np.searchsorted(t_ext, times, side="right") - 1, 0, t_ext.size - 2)  # (S,)
    w = (times - t_ext[j]) / (t_ext[j + 1] - t_ext[j])  # (S,)
    return q_ext[j] * (1.0 - w)[:, None] + q_ext[j + 1] * w[:, None]


def schedule_at(schedule: LoadSchedule, t_s: float) -> FloatArray:
    """Return the loads at one time.

    Inputs: schedule (LoadSchedule); t_s (float), s.
    Outputs: FloatArray (N,), W.
    Notes: linear interpolation; periodic wrap if ``period_s`` is set, otherwise the last
    sample is held.
    """
    loads: FloatArray = loads_at_times(schedule, np.array([t_s], dtype=np.float64))[0]  # (N,)
    return loads


def steady_loads(schedule: LoadSchedule) -> FloatArray:
    """Return the time-average of a periodic schedule over one period.

    Inputs: schedule (LoadSchedule) with ``period_s`` set.
    Outputs: FloatArray (N,), W.
    Notes: trapezoid rule over the periodic extension, which is exact for the
    piecewise-linear interpolant. Raises ValueError for a non-periodic schedule.
    """
    if schedule.period_s is None:
        raise ValueError("steady_loads needs a periodic schedule")
    t_ext, q_ext = _extended(schedule)
    dt = np.diff(t_ext)  # (M,)
    area = np.sum(0.5 * (q_ext[1:] + q_ext[:-1]) * dt[:, None], axis=0)  # (N,)
    mean: FloatArray = area / schedule.period_s  # (N,)
    return mean


def breakpoints(schedule: LoadSchedule, t_end_s: float) -> FloatArray:
    """Return the times in (0, t_end_s) where the load has a kink or a step.

    Inputs: schedule (LoadSchedule); t_end_s (float), s.
    Outputs: FloatArray (B,), sorted, s.
    Notes: a sample is a breakpoint unless the load is collinear across it (relative
    tolerance 1e-9 of the largest absolute load). A step change written as two close
    samples gives two breakpoints. Periodic schedules repeat their breakpoints every
    period, and the wrap at ``period_s`` counts as a sample.
    """
    _extended(schedule)
    t = np.asarray(schedule.t_s, dtype=np.float64)  # (M,)
    q = np.asarray(schedule.q_w, dtype=np.float64)  # (M, N)
    m = t.size
    period = schedule.period_s
    if period is None:
        t_prev = np.append(-1.0, t[:-1])  # (M,)
        q_prev = np.vstack([q[:1], q[:-1]])  # (M, N)
        t_next = np.append(t[1:], t[-1] + 1.0)  # (M,)
        q_next = np.vstack([q[1:], q[-1:]])  # (M, N)
    else:
        t_prev = np.append(t[-1] - period, t[:-1])
        q_prev = np.vstack([q[-1:], q[:-1]])
        t_next = np.append(t[1:], period)
        q_next = np.vstack([q[1:], q[:1]])
    scale = 1.0e-9 * max(1.0, float(np.max(np.abs(q))))
    w = (t - t_prev) / (t_next - t_prev)  # (M,)
    interp = q_prev * (1.0 - w)[:, None] + q_next * w[:, None]  # (M, N)
    is_kink = np.max(np.abs(q - interp), axis=1) > scale if m > 0 else np.zeros(0, bool)
    base = t[is_kink]  # (B0,)
    if period is not None and base.size > 0:
        n_rep = int(math.ceil(t_end_s / period)) + 1
        base = (base[None, :] + period * np.arange(n_rep)[:, None]).ravel()
    return np.sort(base[(base > 0.0) & (base < t_end_s)])
