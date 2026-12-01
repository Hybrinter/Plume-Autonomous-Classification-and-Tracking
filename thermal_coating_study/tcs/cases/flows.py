"""Heat flows of one solved point: the rows of ``tables/flows_<case>__<point>.csv`` and the
node temperatures of the heat-flow page (spec 5.10, 5.11 (d); notes R25).

Rows per coating, in this order (positive ``mean_w`` runs from ``a`` to ``b``):
    - ``conductor``: every conductor (graph conductors, ``mount``, environment
      conductors: the order of the resolved graph); ``id`` the conductor id, ``a``/``b``
      its nodes.
    - ``radiation``: every link ``rad:<a>:<b>`` (sorted by name), ``a``/``b`` its nodes.
    - ``power``: every node with power; ``id`` = ``a`` = the node, ``b`` empty.
    - ``env_solar``, ``env_albedo``, ``env_earth_ir``: one row per real surface (payload
      and near) that absorbs power of the band (also a surface that has no incident load
      of its own but absorbs reflections); ``id`` the surface, ``a`` its node, ``b``
      empty. The value is the power of the band that the surface absorbs: its own
      incident load times its absorptivity plus what it absorbs of the reflections from
      the other surfaces (``sum_i P_i share[i, j]``, R11). The rows of the surfaces of a
      node sum to the environmental load of that node used by the solver, so power,
      environment rows and the conductor and radiation flows into a diffusion node close
      its balance (steady: exactly; repeating orbit: the orbit means, to the cycle
      tolerance and the time-step error of rule E1).
    - ``surface_net_to_space``: one row per real surface that sees space; ``id`` the
      surface, ``a`` its node, ``b`` ``space``:
      ``sigma eps_i A_i B[i, space] (T_node^4 - T_space^4)``.

For a history (repeating orbit, transient) ``mean_w`` is the trapezoid time mean over
the output times and ``min_w`` / ``max_w`` the extremes; for a steady point (branch 0)
the three are equal (loads: their orbit means).

Functions: point_flows, node_temps_c.

Satisfies: spec 5.10, 5.11 (d), notes R25.
"""

import numpy as np

from ..inputs.study_schema import Coating
from ..report.tables import FlowKind, FlowRow
from ..resolve.exchange import SPACE, Life
from ..types import SIGMA_W_PER_M2_K4, ZERO_C_K, BoolArray, FloatArray
from .assemble import Assembler, Bands, periodic_mean
from .energy import link_flows, time_mean
from .results import PointSolution


def _stats(t_s: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean, min and max of every column. Inputs: t_s (T,); values (T, C)."""
    return time_mean(t_s, values), np.min(values, axis=0), np.max(values, axis=0)


def _history(sol: PointSolution) -> tuple[FloatArray, FloatArray, BoolArray]:
    """Times, temperatures and switch states of a solution (steady: one sample).

    Inputs: sol. Outputs: (t_s (T,), temps_k (T, N), states (T, K)).
    """
    if sol.series is not None:
        return sol.series.t_s, sol.series.temps_k, sol.series.switch_on
    br = sol.branches[0]
    states = np.array([br.switch_on], dtype=np.bool_).reshape(1, len(br.switch_on))
    return np.array([0.0]), br.temps_k[None, :], states


def _bands(asm: Assembler, sol: PointSolution, coating: Coating, life: Life) -> Bands:
    """Loads at the output times, or their orbit means for a steady point."""
    cond = sol.point.cond
    if sol.series is not None:
        return asm.bands_at(cond, coating, life, sol.series.t_s)
    times, period = asm.sample_times(cond)
    b = asm.bands_at(cond, coating, life, times)
    return Bands(
        periodic_mean(times, b.solar, period)[None, :],
        periodic_mean(times, b.albedo, period)[None, :],
        periodic_mean(times, b.earth_ir, period)[None, :],
        periodic_mean(times, b.power, period)[None, :],
    )


def point_flows(asm: Assembler, sol: PointSolution, coating: Coating, life: Life) -> list[FlowRow]:
    """Flow rows of one point and coating (see module notes).

    Inputs: asm (the environment's Assembler); sol (PointSolution); coating; life.
    Outputs: list[FlowRow]; empty for a failed solve.
    """
    if sol.error is not None or not sol.branches:
        return []
    cond = sol.point.cond
    net = asm.network(cond, coating)
    t_s, temps, states = _history(sol)
    q_c, q_r = link_flows(net, temps, states)
    bands = _bands(asm, sol, coating, life)
    c = coating.id
    out: list[FlowRow] = []
    mean, lo, hi = _stats(t_s, q_c)
    for i, cd in enumerate(net.conductors):
        out.append(FlowRow(c, FlowKind.CONDUCTOR, cd.name, cd.node_a, cd.node_b,
                           float(mean[i]), float(lo[i]), float(hi[i])))  # fmt: skip
    mean, lo, hi = _stats(t_s, q_r)
    for i, link in enumerate(net.rad_links):
        out.append(FlowRow(c, FlowKind.RADIATION, link.name, link.node_a, link.node_b,
                           float(mean[i]), float(lo[i]), float(hi[i])))  # fmt: skip
    names = net.node_names()
    mean, lo, hi = _stats(t_s, bands.power)
    for i, name in enumerate(names):
        if np.any(bands.power[:, i] != 0.0):
            out.append(FlowRow(c, FlowKind.POWER, name, name, None, float(mean[i]),
                               float(lo[i]), float(hi[i])))  # fmt: skip
    ex = asm.exchange(cond)
    kinds = (FlowKind.ENV_SOLAR, FlowKind.ENV_ALBEDO, FlowKind.ENV_EARTH_IR)
    for kind, values in zip(kinds, (bands.solar, bands.albedo, bands.earth_ir), strict=True):
        mean, lo, hi = _stats(t_s, values)
        for j, (sid, node) in enumerate(zip(ex.ids, ex.nodes, strict=True)):
            if np.any(values[:, j] != 0.0):
                out.append(FlowRow(c, kind, sid, node, None, float(mean[j]), float(lo[j]),
                                   float(hi[j])))  # fmt: skip
    ea = asm.space_factors(cond, coating)  # np.ndarray[float64, (S,)]
    t_space = asm.setup.study.space_temp_k
    for j, (sid, node) in enumerate(zip(ex.ids, ex.nodes, strict=True)):
        if ea[j] <= 0.0:
            continue
        col = temps[:, asm.index[node]]  # np.ndarray[float64, (T,)]
        q = SIGMA_W_PER_M2_K4 * ea[j] * (col**4 - t_space**4)  # np.ndarray[float64, (T,)]
        m, low, high = _stats(t_s, q[:, None])
        out.append(FlowRow(c, FlowKind.SURFACE_NET_TO_SPACE, sid, node, SPACE,
                           float(m[0]), float(low[0]), float(high[0])))  # fmt: skip
    return out


def node_temps_c(asm: Assembler, sol: PointSolution) -> dict[str, tuple[float, float, float]]:
    """Mean, min and max temperature of every written node, deg C (heat-flow page).

    Inputs: asm; sol. Outputs: dict node -> (mean, min, max); empty for a failed solve.
    """
    if sol.error is not None or not sol.branches:
        return {}
    t_s, temps, _ = _history(sol)
    mean, lo, hi = _stats(t_s, temps)
    return {
        asm.names[i]: (float(mean[i]) - ZERO_C_K, float(lo[i]) - ZERO_C_K, float(hi[i]) - ZERO_C_K)
        for i in asm.outputs
    }
