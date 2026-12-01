"""Heat flows of one solved point: the rows of ``tables/flows_<case>__<point>.csv``
(spec 5.10, 5.11 (d); notes R25).

Rows per coating, in this order: every conductor (graph conductors, ``mount``,
environment conductors: the order of the resolved graph), every radiation link (sorted by
id), the power of every node that has some, the absorbed direct solar, albedo and Earth
infrared of every node that absorbs some, and the net radiation of every surface to
space (``sigma eps_i A_i B[i, space] (T_node^4 - T_space^4)``, ``a`` the node, ``b``
``space``). Signs: conductor and link flows positive from ``a`` to ``b``; loads positive
into the node.

For a history (repeating orbit, transient) ``mean_w`` is the trapezoid time mean over
the output times and ``min_w`` / ``max_w`` the extremes; for a steady point (branch 0)
the three are equal.

Functions: point_flows.

Satisfies: spec 5.10, 5.11 (d), notes R25.
"""

import numpy as np

from ..inputs.study_schema import Coating
from ..report.tables import FlowKind, FlowRow
from ..resolve.exchange import SPACE, Life
from ..types import SIGMA_W_PER_M2_K4, FloatArray
from .assemble import Assembler, periodic_mean
from .energy import link_flows, time_mean
from .results import PointSolution


def _stats(t_s: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean, min and max of every column. Inputs: t_s (T,); values (T, C)."""
    return time_mean(t_s, values), np.min(values, axis=0), np.max(values, axis=0)


def point_flows(
    asm: Assembler, sol: PointSolution, coating: Coating, life: Life
) -> list[FlowRow]:
    """Flow rows of one point and coating (see module notes).

    Inputs: asm (the environment's Assembler); sol (PointSolution, solved); coating;
        life. Outputs: list[FlowRow]; empty for a failed solve.
    """
    if sol.error is not None or not sol.branches:
        return []
    cond = sol.point.cond
    net = asm.network(cond, coating)
    if sol.series is not None:
        t_s = sol.series.t_s
        temps = sol.series.temps_k  # np.ndarray[float64, (T, N)]
        states = sol.series.switch_on
    else:
        br = sol.branches[0]
        t_s = np.array([0.0])
        temps = br.temps_k[None, :]
        states = np.array([br.switch_on], dtype=np.bool_).reshape(1, len(br.switch_on))
    q_c, q_r = link_flows(net, temps, states)
    if sol.series is not None:
        bands = asm.bands_at(cond, coating, life, t_s)
        loads = (bands.power, bands.solar, bands.albedo, bands.earth_ir)
    else:
        times, period = asm.sample_times(cond)
        bands = asm.bands_at(cond, coating, life, times)
        loads = tuple(
            periodic_mean(times, x, period)[None, :]
            for x in (bands.power, bands.solar, bands.albedo, bands.earth_ir)
        )
    out: list[FlowRow] = []
    c = coating.id
    for (mean, lo, hi), cond_def in zip(
        zip(*_stats(t_s, q_c), strict=True), net.conductors, strict=True
    ):
        out.append(FlowRow(c, FlowKind.CONDUCTOR, cond_def.name, cond_def.node_a,
                           cond_def.node_b, float(mean), float(lo), float(hi)))  # fmt: skip
    for (mean, lo, hi), link in zip(zip(*_stats(t_s, q_r), strict=True), net.rad_links, strict=True):
        out.append(FlowRow(c, FlowKind.RADIATION, link.name, link.node_a, link.node_b,
                           float(mean), float(lo), float(hi)))  # fmt: skip
    kinds = (FlowKind.POWER, FlowKind.ENV_SOLAR, FlowKind.ENV_ALBEDO, FlowKind.ENV_EARTH_IR)
    names = net.node_names()
    for kind, values in zip(kinds, loads, strict=True):
        mean, lo, hi = _stats(t_s, values)
        for i, name in enumerate(names):
            if np.any(values[:, i] != 0.0):
                out.append(FlowRow(c, kind, name, name, None, float(mean[i]), float(lo[i]),
                                   float(hi[i])))  # fmt: skip
    ex = asm.exchange(cond)
    ea = asm.space_factors(cond, coating)  # np.ndarray[float64, (S,)]
    t_space = asm.setup.study.space_temp_k
    for j, (sid, node) in enumerate(zip(ex.ids, ex.nodes, strict=True)):
        if ea[j] <= 0.0:
            continue
        col = temps[:, asm.index[node]]  # np.ndarray[float64, (T,)]
        q = SIGMA_W_PER_M2_K4 * ea[j] * (col**4 - t_space**4)  # np.ndarray[float64, (T,)]
        mean, lo, hi = _stats(t_s, q[:, None])
        out.append(FlowRow(c, FlowKind.SURFACE_NET_TO_SPACE, sid, node, SPACE,
                           float(mean[0]), float(lo[0]), float(hi[0])))  # fmt: skip
    return out
