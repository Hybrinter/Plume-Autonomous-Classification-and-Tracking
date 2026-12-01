"""Radiation exchange inside an enclosure of diffuse, gray surfaces.

The module turns a view-factor matrix into Gebhart absorption factors and condenses those
into node-to-node radiation links for the thermal network, and it holds two closed-form
view factors used as test references. All functions are pure: no I/O, no global state.
View factors of real geometry come from ``tcs.geometry.trace``.

Functions
---------
gebhart
    Gebhart absorption factors from one dense linear solve.
radiation_links
    Node-to-node area factors from the symmetric part of ``eps_i A_i B_ij``. Surfaces that
    share a node are merged and self terms are dropped.
parallel_rect_view_factor, perpendicular_rect_view_factor
    Closed-form references for checking traced view factors.
"""

import math
from collections.abc import Sequence

import numpy as np

from .types import FloatArray, RadLink, ViewFactors


def gebhart(f: FloatArray, eps: FloatArray) -> FloatArray:
    """Compute Gebhart absorption factors of a diffuse gray enclosure.

    Inputs:
        f (FloatArray, (n, n)): view factors, rows summing to 1.
        eps (FloatArray, (n,)): emittance (or absorptivity) of each surface, 0 to 1.
    Outputs: FloatArray, shape (n, n). ``B[i, j]`` is the fraction of energy leaving
    surface i by emission that is finally absorbed by surface j.
    Notes: solves ``(I - F diag(1 - eps)) B = F diag(eps)``. Rows of B sum to 1 when the
    rows of F do. An opening is a black surface (eps = 1). The system is singular for a
    closed enclosure in which every surface has eps = 0.
    """
    f_arr = np.asarray(f, dtype=np.float64)  # np.ndarray[float64, (n, n)]
    e = np.asarray(eps, dtype=np.float64).reshape(-1)  # np.ndarray[float64, (n,)]
    n = e.shape[0]
    if f_arr.shape != (n, n):
        raise ValueError("f must be square and match eps")
    if bool(np.any(e < 0.0)) or bool(np.any(e > 1.0)):
        raise ValueError("eps must be between 0 and 1")
    lhs = np.eye(n) - f_arr * (1.0 - e)[None, :]  # np.ndarray[float64, (n, n)]
    rhs = f_arr * e[None, :]  # np.ndarray[float64, (n, n)]
    out = np.asarray(np.linalg.solve(lhs, rhs), dtype=np.float64)  # (n, n)
    return out


def radiation_links(vf: ViewFactors, eps: FloatArray, nodes: Sequence[str]) -> tuple[RadLink, ...]:
    """Condense an enclosure into node-to-node radiation links.

    Inputs:
        vf (ViewFactors): enclosure view factors.
        eps (FloatArray, (S,)): infrared emittance of each surface.
        nodes (Sequence[str]): thermal node of each surface, in ``vf.names`` order.
    Outputs: tuple[RadLink, ...], one link per unordered pair of different nodes, sorted
    by link name ``"rad:<node_a>:<node_b>"`` with ``node_a < node_b``.
    Notes: ``area_factor_m2`` sums ``0.5 (eps_i A_i B_ij + eps_j A_j B_ji)`` over the
    surface pairs of the two nodes. Using the symmetric part means equal temperatures
    give exactly zero net flow. Pairs with a zero factor are kept so the link set depends
    only on the node list. Exchange between surfaces of one node is dropped.
    """
    e = np.asarray(eps, dtype=np.float64).reshape(-1)  # np.ndarray[float64, (S,)]
    n_surf = len(vf.names)
    if e.shape[0] != n_surf or len(nodes) != n_surf:
        raise ValueError("eps and nodes must have one entry per surface")
    b = gebhart(vf.f, e)  # np.ndarray[float64, (S, S)]
    g = (e * vf.areas_m2)[:, None] * b  # np.ndarray[float64, (S, S)]
    sym = 0.5 * (g + g.T)  # np.ndarray[float64, (S, S)]
    node_names = sorted(set(nodes))
    member = np.zeros((n_surf, len(node_names)), dtype=np.float64)  # (S, N)
    for i, node in enumerate(nodes):
        member[i, node_names.index(node)] = 1.0
    g_nodes = member.T @ sym @ member  # np.ndarray[float64, (N, N)]
    links: list[RadLink] = []
    for a in range(len(node_names)):
        for c in range(a + 1, len(node_names)):
            links.append(
                RadLink(
                    name=f"rad:{node_names[a]}:{node_names[c]}",
                    node_a=node_names[a],
                    node_b=node_names[c],
                    area_factor_m2=float(g_nodes[a, c]),
                )
            )
    return tuple(links)


def parallel_rect_view_factor(width_m: float, height_m: float, gap_m: float) -> float:
    """View factor between two identical, directly opposed parallel rectangles.

    Inputs: width_m, height_m (float), rectangle edge lengths, m; gap_m (float),
        separation, m. All positive.
    Outputs: float, the view factor from one rectangle to the other.
    Notes: source Incropera, DeWitt, Bergman and Lavine, Fundamentals of Heat and Mass
    Transfer, Table 13.2 (aligned parallel rectangles); same as Howell catalog C-11.
    A unit cube gives 0.19982.
    """
    x = width_m / gap_m
    y = height_m / gap_m
    x2 = x * x
    y2 = y * y
    term = (
        0.5 * math.log((1.0 + x2) * (1.0 + y2) / (1.0 + x2 + y2))
        + x * math.sqrt(1.0 + y2) * math.atan(x / math.sqrt(1.0 + y2))
        + y * math.sqrt(1.0 + x2) * math.atan(y / math.sqrt(1.0 + x2))
        - x * math.atan(x)
        - y * math.atan(y)
    )
    return 2.0 / (math.pi * x * y) * term


def perpendicular_rect_view_factor(common_m: float, width_i_m: float, width_j_m: float) -> float:
    """View factor between two perpendicular rectangles that share a common edge.

    Inputs:
        common_m (float): length of the common edge, m.
        width_i_m (float): width of the emitting rectangle i, normal to the edge, m.
        width_j_m (float): width of the receiving rectangle j, normal to the edge, m.
    Outputs: float, the view factor from i to j.
    Notes: source Incropera, DeWitt, Bergman and Lavine, Fundamentals of Heat and Mass
    Transfer, Table 13.2 (perpendicular rectangles with a common edge), with
    ``H = width_j / common`` and ``W = width_i / common``; same as Howell catalog C-14.
    A unit cube gives 0.20004.
    """
    h = width_j_m / common_m
    w = width_i_m / common_m
    h2 = h * h
    w2 = w * w
    hw2 = h2 + w2
    log_arg = (
        (1.0 + w2)
        * (1.0 + h2)
        / (1.0 + hw2)
        * (w2 * (1.0 + hw2) / ((1.0 + w2) * hw2)) ** w2
        * (h2 * (1.0 + hw2) / ((1.0 + h2) * hw2)) ** h2
    )
    term = (
        w * math.atan(1.0 / w)
        + h * math.atan(1.0 / h)
        - math.sqrt(hw2) * math.atan(1.0 / math.sqrt(hw2))
        + 0.25 * math.log(log_arg)
    )
    return term / (math.pi * w)
