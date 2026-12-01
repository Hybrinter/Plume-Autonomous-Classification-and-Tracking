"""Radiative exchange of a placed geometry: the full view-factor matrix with black sinks,
infrared node links per coating, and the absorption matrices of each band (notes R7,
R11, R33; spec 5.6 steps 6 and 8).

Columns. Real surfaces (payload and near, in trace order) then the black sinks: ``space``
first, then one sink per sky-region NODE in first-listed order (regions on one node
merge). The escaped column of the closed trace matrix is divided with the sky split
(``geometry.sky.split_all``): ``F[i, space] = e_i s_i0``, ``F[i, node(k)] += e_i s_ik``.

Gebhart solve with sinks (R7). The kept ``radiation.gebhart`` is applied to the square
matrix over real surfaces and sinks; a sink has an all-zero row except a 1 on itself and
an absorptivity of 1, so it absorbs everything that reaches it and sends nothing back.

Links (``ir_links``). Between real surfaces the symmetric part
``(eps_i A_i B_ij + eps_j A_j B_ji) / 2`` (equal temperatures give zero flow); from a
surface to a sink the one-sided ``eps_i A_i B_i,sink`` (a sink has no area). Terms are
summed over the surfaces of each node and named ``rad:<a>:<b>`` with ``a < b``; self terms
are dropped and only pairs with a positive factor are kept. A region node that also owns
near surfaces gets both contributions in one link.

Absorption (``absorption``, R11). For incident power P_i on surface i, node n absorbs
``sum_i P_i (a_i [node(i) = n] + (1 - a_i) sum_{j in n} B_band[i, j])`` and the share
``(1 - a_i) sum_sinks B_band[i, sink]`` is lost (it reaches space or a region). Rows of
``to_nodes`` plus ``lost`` sum to 1 for every surface, which is rule E3. ``to_surfaces``
keeps the same shares per real surface (before the sum into nodes), so that the power a
surface absorbs, ``sum_i P_i to_surfaces[i, j]``, can be reported per surface.

Classes: Life, Exchange, Absorption. Functions: build_exchange, gebhart_full, ir_links,
absorption, surface_optics, g300_w_per_k.

Satisfies: spec 5.6 steps 6 and 8, notes R7, R11, R33.
"""

import enum
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..inputs.graph_schema import FixedFinish
from ..inputs.study_schema import Coating
from ..radiation import gebhart
from ..types import SIGMA_W_PER_M2_K4, FloatArray, RadLink

SPACE = "space"
T_LINEAR_K: float = 300.0


class Life(enum.Enum):
    """Coating life: beginning (BOL) or end (EOL) of life."""

    BOL = "BOL"
    EOL = "EOL"


@dataclass(frozen=True, slots=True, eq=False)
class Exchange:
    """View factors over real surfaces and black sinks.

    Fields: ids (tuple[str, ...]): real surfaces (S); nodes (tuple[str, ...]): node of
    each real surface; areas_m2 (FloatArray, (S,)); sinks (tuple[str, ...]): sink node
    names (K), ``space`` first; f (FloatArray, (S, S + K)): rows sum to 1.
    """

    ids: tuple[str, ...]
    nodes: tuple[str, ...]
    areas_m2: FloatArray  # np.ndarray[float64, (S,)]
    sinks: tuple[str, ...]
    f: FloatArray  # np.ndarray[float64, (S, S + K)]

    def node_order(self) -> tuple[str, ...]:
        """Every node: surface nodes in first-use order, then sink nodes not among them.

        Outputs: tuple[str, ...].
        """
        out: list[str] = []
        for name in (*self.nodes, *self.sinks):
            if name not in out:
                out.append(name)
        return tuple(out)


@dataclass(frozen=True, slots=True, eq=False)
class Absorption:
    """Where incident power of one band ends.

    Fields: nodes (tuple[str, ...]); to_nodes (FloatArray, (S, N)): share of the power
    incident on surface i absorbed by node n; lost (FloatArray, (S,)): share that reaches
    a sink; to_surfaces (FloatArray, (S, S)): share of the power incident on surface i
    absorbed by real surface j (``to_nodes`` is its sum over the surfaces of each node).
    """

    nodes: tuple[str, ...]
    to_nodes: FloatArray  # np.ndarray[float64, (S, N)]
    lost: FloatArray  # np.ndarray[float64, (S,)]
    to_surfaces: FloatArray  # np.ndarray[float64, (S, S)]


def sink_nodes(region_nodes: Sequence[str]) -> tuple[str, ...]:
    """Sink names: space, then each region node once in first-listed order.

    Inputs: region_nodes (Sequence[str]): node of each region. Outputs: tuple[str, ...].
    """
    out = [SPACE]
    for name in region_nodes:
        if name not in out:
            out.append(name)
    return tuple(out)


def build_exchange(
    ids: Sequence[str],
    nodes: Sequence[str],
    areas_m2: FloatArray,
    final: FloatArray,
    split: FloatArray,
    region_nodes: Sequence[str],
) -> Exchange:
    """Full view-factor matrix with sinks from the closed trace matrix and the sky split.

    Inputs: ids, nodes (Sequence[str]): per real surface; areas_m2 (FloatArray, (S,));
    final (FloatArray, (S, S + 1)): closed trace matrix, last column escaped; split
    (FloatArray, (S, 1 + R)): space then each region; region_nodes (Sequence[str], (R,)).
    Outputs: Exchange.
    Notes: raises ValueError on inconsistent shapes.
    """
    n_s = len(ids)
    n_r = len(region_nodes)
    if final.shape != (n_s, n_s + 1) or split.shape != (n_s, 1 + n_r) or len(nodes) != n_s:
        raise ValueError("exchange: trace matrix, sky split and surface lists do not match")
    sinks = sink_nodes(region_nodes)
    f = np.zeros((n_s, n_s + len(sinks)), dtype=np.float64)  # np.ndarray[float64, (S, S + K)]
    f[:, :n_s] = final[:, :n_s]
    escaped = final[:, n_s]  # np.ndarray[float64, (S,)]
    f[:, n_s] = escaped * split[:, 0]
    for k, name in enumerate(region_nodes):
        f[:, n_s + sinks.index(name)] += escaped * split[:, 1 + k]
    return Exchange(tuple(ids), tuple(nodes), np.asarray(areas_m2, dtype=np.float64), sinks, f)


def gebhart_full(ex: Exchange, absorptivity: FloatArray) -> FloatArray:
    """Gebhart factors from every real surface to every real surface and sink.

    Inputs: ex (Exchange); absorptivity (FloatArray, (S,)): emittance (infrared band) or
    absorptance (solar band) of each real surface.
    Outputs: FloatArray, (S, S + K); rows sum to 1.
    """
    n_s, n_k = len(ex.ids), len(ex.sinks)
    square = np.zeros((n_s + n_k, n_s + n_k), dtype=np.float64)  # (S + K, S + K)
    square[:n_s] = ex.f
    square[n_s:, n_s:] = np.eye(n_k)
    eps = np.concatenate([np.asarray(absorptivity, dtype=np.float64), np.ones(n_k)])
    out: FloatArray = gebhart(square, eps)[:n_s]
    return out


def _membership(ex: Exchange, names: tuple[str, ...]) -> FloatArray:
    """0/1 matrix of every column (real then sinks) to its node.

    Inputs: ex (Exchange); names (tuple[str, ...]): node order. Outputs: FloatArray (S + K, N).
    """
    cols = (*ex.nodes, *ex.sinks)
    out = np.zeros((len(cols), len(names)), dtype=np.float64)  # np.ndarray[float64, (S+K, N)]
    for i, name in enumerate(cols):
        out[i, names.index(name)] = 1.0
    return out


def ir_links(ex: Exchange, emittance: FloatArray) -> tuple[RadLink, ...]:
    """Infrared node-to-node links (see module notes).

    Inputs: ex (Exchange); emittance (FloatArray, (S,)).
    Outputs: tuple[RadLink, ...] sorted by name; only positive factors.
    """
    eps = np.asarray(emittance, dtype=np.float64)  # np.ndarray[float64, (S,)]
    n_s, n_k = len(ex.ids), len(ex.sinks)
    b = gebhart_full(ex, eps)  # np.ndarray[float64, (S, S + K)]
    g = (eps * ex.areas_m2)[:, None] * b  # np.ndarray[float64, (S, S + K)]
    h = np.zeros((n_s + n_k, n_s + n_k), dtype=np.float64)  # np.ndarray[float64, (S+K, S+K)]
    h[:n_s, :n_s] = 0.5 * (g[:, :n_s] + g[:, :n_s].T)
    h[:n_s, n_s:] = g[:, n_s:]
    h[n_s:, :n_s] = g[:, n_s:].T
    names = ex.node_order()
    member = _membership(ex, names)
    g_nodes = member.T @ h @ member  # np.ndarray[float64, (N, N)]
    links: list[RadLink] = []
    for a in range(len(names)):
        for c in range(a + 1, len(names)):
            value = float(g_nodes[a, c])
            if value > 0.0:
                lo, hi = sorted((names[a], names[c]))
                links.append(RadLink(f"rad:{lo}:{hi}", lo, hi, value))
    return tuple(sorted(links, key=lambda link: link.name))


def surface_shares(ex: Exchange, absorptivity: FloatArray) -> FloatArray:
    """Where power incident on each surface ends, per real surface and sink (R11).

    Inputs: ex (Exchange); absorptivity (FloatArray, (S,)).
    Outputs: FloatArray, (S, S + K): ``a_i delta_ij + (1 - a_i) B[i, j]``; rows sum to 1.
    """
    a = np.asarray(absorptivity, dtype=np.float64)  # np.ndarray[float64, (S,)]
    n_s = len(ex.ids)
    out: FloatArray = (1.0 - a)[:, None] * gebhart_full(ex, a)  # (S, S + K)
    out[:, :n_s] += np.diag(a)
    return out


def absorption(ex: Exchange, absorptivity: FloatArray) -> Absorption:
    """Absorption matrix of one band (R11).

    Inputs: ex (Exchange); absorptivity (FloatArray, (S,)): absorptance (solar band) or
    emittance (infrared band).
    Outputs: Absorption over ``ex.node_order()``.
    """
    n_s = len(ex.ids)
    share = surface_shares(ex, absorptivity)  # np.ndarray[float64, (S, S + K)]
    names = ex.node_order()
    member = _membership(ex, names)[:n_s]  # np.ndarray[float64, (S, N)]
    to_surfaces = share[:, :n_s]  # np.ndarray[float64, (S, S)]
    to_nodes = to_surfaces @ member  # np.ndarray[float64, (S, N)]
    lost = np.sum(share[:, n_s:], axis=1)  # np.ndarray[float64, (S,)]
    return Absorption(names, to_nodes, lost, to_surfaces)


def coating_absorptance(coating: Coating, life: Life) -> float:
    """Absorptance of a coating at a life.

    Inputs: coating (Coating); life (Life). Outputs: float.
    Notes: raises ValueError when the value is missing (rule S5 reports it first).
    """
    value = coating.absorptance_bol if life is Life.BOL else coating.absorptance_eol
    if value is None:
        raise ValueError(f"coating '{coating.id}': no {life.value.lower()} absorptance")
    return value


def surface_optics(
    finishes: Sequence[str | None],
    fixed: dict[str, FixedFinish],
    coating: Coating,
    life: Life,
) -> tuple[FloatArray, FloatArray]:
    """Absorptance and emittance of every surface for one coating and life.

    Inputs: finishes (Sequence[str | None]): fixed finish id per surface, None for the
    swept coating; fixed (dict[str, FixedFinish]): the graph's and the environment's
    finishes merged; coating (Coating); life (Life).
    Outputs: (absorptance, emittance), FloatArray (S,) each.
    Notes: raises ValueError for an unknown finish id (rule S4 reports it first).
    """
    alpha = np.empty(len(finishes), dtype=np.float64)  # np.ndarray[float64, (S,)]
    eps = np.empty(len(finishes), dtype=np.float64)  # np.ndarray[float64, (S,)]
    coat_alpha = coating_absorptance(coating, life)
    for i, finish in enumerate(finishes):
        if finish is None:
            alpha[i], eps[i] = coat_alpha, coating.emittance
        elif finish in fixed:
            alpha[i], eps[i] = fixed[finish].absorptance, fixed[finish].emittance
        else:
            raise ValueError(f"finish '{finish}' is not defined; add it to 'finishes'")
    return alpha, eps


def g300_w_per_k(area_factor_m2: float) -> float:
    """Radiation link linearised at 300 K: ``4 sigma T^3 ea``.

    Inputs: area_factor_m2 (float). Outputs: float, W/K.
    """
    return 4.0 * SIGMA_W_PER_M2_K4 * T_LINEAR_K**3 * area_factor_m2
