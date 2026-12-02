"""Heat flows of a solved bound or ``orbit`` case: the rows of ``flows.csv`` /
``flows_<flux>.csv`` and the node temperatures of the heat-flow page (spec 3.1, 5.4, 6).

Rows, in this order (positive ``mean_w`` runs from ``a`` to ``b``):
    - ``conductor``: every conductor of the network (graph conductors, ``mount``,
      environment conductors); ``id`` the conductor, ``a``/``b`` its nodes.
    - ``radiation``: every link ``rad:<a>:<b>``; ``a``/``b`` its nodes.
    - ``power``: every node with power; ``id`` = ``a`` = the node, ``b`` empty.
    - ``env_solar``, ``env_albedo``, ``env_earth_ir``: one row per real surface that
      absorbs power of the band; ``id`` the surface, ``a`` its node. The value is what
      the surface absorbs (its own incident load plus the reflections it receives,
      ``Bands``), so the rows of the surfaces of a node sum to the node's load.
    - ``surface_net_to_space``: one row per real surface that sees space,
      ``sigma eps_i A_i B[i, space] (T_node^4 - T_space^4)``. It splits the radiation
      links to ``space`` by surface and is not a term of the node balance.

Non-obvious behaviour:
    - ``orbit``: the last orbit of the repeating orbit. ``mean_w`` is the trapezoid time
      mean over the output times, ``min_w`` / ``max_w`` the extremes. The surface loads
      are ``Assembler.bands_at`` at the output times.
    - Bounds: branch 0 of each flux set; mean = min = max. The loads are those of the
      bound, or the balance does not close (spec 5.4). Cold: the Earth infrared band
      at beta 0 and ``BOL`` at the sample where each node's own load is smallest (the
      cold load is that minimum); no solar and no albedo row. Hot: each node took its
      envelope load at its own beta, flux sample and life (``HotEnvelope``); the rows of
      the surfaces of node n are the absorbed loads of that (beta, life) at that sample,
      the direct solar at weight 1 where the sample is sunlit (``envelope_samples``).
      The nodes are grouped by (beta, life), so each pair is assembled once. The
      surface loads are read on the flux grid (``_surface_grid``): ``bands_at`` needs a
      schedule, which a bound point has not, and at a grid time it gives the grid value.
    - Power of a bound: ``problem.mean_loads_w - env_loads_w`` (the mode power).
    - ``node_balance``: per diffusion node ``|power + loads - net outflow|`` over the gross
      flow (half the sum of the absolute terms). For a steady state it is rounding; for
      a repeating orbit it is the cycle tolerance and the time-step error (rule E1).
    - A transient has no heat-flow page (spec 4.1): ``case_flows`` raises ValueError.
    - ``write_heatflow_files`` reuses the assemblers it is given (those of the solve, whose
      views and loads are cached) and builds one, with the view store it is given, for
      any other environment. The values do not depend on which: an assembler is
      deterministic and its caches hold exact results.

Classes: CaseFlows. Functions: orbit_flows, bound_flows, case_flows, node_balance,
heatflow_solutions, write_heatflow_files.

Satisfies: spec 3.1, 4.1 (``heatflow``), 5.4, 6 (``flows.csv``, ``heatflow*.html``), 9
(Energy: the balance of a bound case uses the loads of the bound).
"""

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..inputs.case_schema import CaseDef, CaseKind
from ..orbit import sunlit_fraction
from ..report.flow_rows import FlowKind, FlowRow
from ..report.heatflow_page import FlowPage, PageSource, write_flow_files
from ..report.html_view_data import JsonObj
from ..report.tables import case_dir
from ..resolve.exchange import SPACE
from ..types import SIGMA_W_PER_M2_K4, ZERO_C_K, BoolArray, FloatArray, Life, Network
from .assemble import Assembler, EnvSetup
from .bounds import BoundSolve, envelope_samples
from .energy import link_flows, time_mean
from .envload import ViewStore
from .point import Point
from .solve_case import (
    BoundSolution,
    CaseSolution,
    OrbitSolution,
    TransientSolution,
    bound_point,
)

BAND_KINDS: tuple[FlowKind, ...] = (FlowKind.ENV_SOLAR, FlowKind.ENV_ALBEDO, FlowKind.ENV_EARTH_IR)
LOAD_KINDS: frozenset[FlowKind] = frozenset({FlowKind.POWER, *BAND_KINDS})
LINK_KINDS: frozenset[FlowKind] = frozenset({FlowKind.CONDUCTOR, FlowKind.RADIATION})

type TempsC = dict[str, tuple[float, float, float]]


@dataclass(frozen=True, slots=True, eq=False)
class CaseFlows:
    """The flows of one case and flux set.

    Inputs (fields):
        case (str): case id; flux (str): flux set id; bound (bool): a bound case (the
            file names carry the flux id); environment, pose (str); life (Life | None):
            None for a bound; rows (tuple[FlowRow, ...]): module order;
        temps_c (dict[str, tuple[float, float, float]]): output node -> (mean, min, max)
            deg C (equal for a bound);
        diffusion (tuple[str, ...]): the diffusion nodes of the network.
    """

    case: str
    flux: str
    bound: bool
    environment: str
    pose: str
    life: Life | None
    rows: tuple[FlowRow, ...]
    temps_c: TempsC
    diffusion: tuple[str, ...]

    def page(self) -> FlowPage:
        """The heat-flow page record of these flows. Outputs: FlowPage."""
        life = None if self.life is None else self.life.value.lower()
        file_flux = self.flux if self.bound else None
        scene = (self.environment, self.pose, life)
        return FlowPage(self.case, self.flux, file_flux, scene, self.rows, self.temps_c)


def _stats(t_s: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean, min and max of every column.

    Inputs: t_s (FloatArray (T,)); values (FloatArray (T, C)).
    Outputs: (mean, min, max), FloatArray (C,) each; the mean is the trapezoid time mean.
    """
    return time_mean(t_s, values), np.min(values, axis=0), np.max(values, axis=0)


def _rows(
    kind: FlowKind,
    ends: Sequence[tuple[str, str, str | None]],
    t_s: FloatArray,
    values: FloatArray,
    nonzero: bool,
) -> list[FlowRow]:
    """Rows of one kind from a (T, C) history.

    Inputs: kind (FlowKind); ends (Sequence[(id, a, b)]): one per column; t_s
        (FloatArray (T,)); values (FloatArray (T, C)), W; nonzero (bool): leave out a
        column that is zero at every time.
    Outputs: list[FlowRow].
    """
    mean, lo, hi = _stats(t_s, values)
    out: list[FlowRow] = []
    for j, (rid, a, b) in enumerate(ends):
        if nonzero and not np.any(values[:, j] != 0.0):
            continue
        out.append(FlowRow(kind, rid, a, b, float(mean[j]), float(lo[j]), float(hi[j])))
    return out


def _flow_rows(
    asm: Assembler,
    point: Point,
    net: Network,
    history: tuple[FloatArray, FloatArray, BoolArray],
    loads: tuple[FloatArray, FloatArray, FloatArray, FloatArray],
) -> list[FlowRow]:
    """Every row of one history (module order).

    Inputs: asm (Assembler); point (Point): for the exchange and the space factors; net
        (Network); history (t_s (T,), temps_k (T, N), switch states (T, K)); loads
        (solar, albedo, earth_ir (T, S) per surface; power (T, N) per node), W.
    Outputs: list[FlowRow].
    """
    t_s, temps, states = history
    q_c, q_r = link_flows(net, temps, states)
    out = _rows(
        FlowKind.CONDUCTOR, [(c.name, c.node_a, c.node_b) for c in net.conductors], t_s, q_c, False
    )
    out += _rows(
        FlowKind.RADIATION, [(r.name, r.node_a, r.node_b) for r in net.rad_links], t_s, q_r, False
    )
    names = net.node_names()
    out += _rows(FlowKind.POWER, [(n, n, None) for n in names], t_s, loads[3], True)
    ex = asm.exchange(point)
    surf = [(sid, node, None) for sid, node in zip(ex.ids, ex.nodes, strict=True)]
    for kind, values in zip(BAND_KINDS, loads[:3], strict=True):
        out += _rows(kind, surf, t_s, values, True)
    ea = asm.space_factors(point)  # np.ndarray[float64, (S,)]
    t_space = asm.setup.study.space_temp_k
    for j, (sid, node) in enumerate(zip(ex.ids, ex.nodes, strict=True)):
        if ea[j] <= 0.0:
            continue
        col = temps[:, asm.index[node]]  # np.ndarray[float64, (T,)]
        q = SIGMA_W_PER_M2_K4 * ea[j] * (col**4 - t_space**4)  # np.ndarray[float64, (T,)]
        out += _rows(FlowKind.SURFACE_NET_TO_SPACE, [(sid, node, SPACE)], t_s, q[:, None], False)
    return out


def _temps_c(asm: Assembler, t_s: FloatArray, temps_k: FloatArray) -> TempsC:
    """(mean, min, max) deg C of every output node.

    Inputs: asm (Assembler); t_s (FloatArray (T,)); temps_k (FloatArray (T, N)), K.
    Outputs: dict node -> (mean, min, max), deg C.
    """
    mean, lo, hi = _stats(t_s, temps_k)
    return {
        asm.names[i]: (float(mean[i]) - ZERO_C_K, float(lo[i]) - ZERO_C_K, float(hi[i]) - ZERO_C_K)
        for i in asm.outputs
    }


def _diffusion(net: Network) -> tuple[str, ...]:
    """Names of the diffusion nodes. Inputs: net (Network). Outputs: tuple[str, ...]."""
    return tuple(n.name for n in net.nodes if not n.boundary)


def orbit_flows(asm: Assembler, sol: OrbitSolution) -> CaseFlows:
    """Flows of the last orbit of an ``orbit`` case (module notes).

    Inputs: asm (Assembler): the environment of the case; sol (OrbitSolution).
    Outputs: CaseFlows (``bound`` False, ``life`` the case's).
    """
    series = sol.result.series
    net = sol.problem.network
    bands = asm.bands_at(sol.point, series.t_s)
    history = (series.t_s, series.temps_k, series.switch_on)
    loads = (bands.solar, bands.albedo, bands.earth_ir, bands.power)
    rows = _flow_rows(asm, sol.point, net, history, loads)
    p = sol.point
    temps = _temps_c(asm, series.t_s, series.temps_k)
    return CaseFlows(
        sol.case.id, p.flux, False, p.environment, p.pose, p.life, tuple(rows), temps,
        _diffusion(net),
    )  # fmt: skip


def _surface_grid(asm: Assembler, point: Point) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Absorbed loads per surface and band on the flux grid of a point.

    Inputs: asm (Assembler); point (Point): no schedule needed.
    Outputs: (solar, albedo, earth_ir), FloatArray (T, S) each, W: what each surface
        absorbs (``Bands``), the direct solar weighted by the sunlit part of its interval.
    """
    inc = asm.incident(point).incident
    areas = asm.exchange(point).areas_m2  # np.ndarray[float64, (S,)]
    a_sol, a_ir = asm.absorptions(point)
    solar: FloatArray = (inc.solar_w_per_m2 * areas) @ a_sol.to_surfaces  # (T, S)
    albedo: FloatArray = (inc.albedo_w_per_m2 * areas) @ a_sol.to_surfaces  # (T, S)
    earth_ir: FloatArray = (inc.earth_ir_w_per_m2 * areas) @ a_ir.to_surfaces  # (T, S)
    return solar, albedo, earth_ir


def _hot_loads(asm: Assembler, point: Point, solve: BoundSolve) -> FloatArray:
    """Surface loads of a hot bound: each node's surfaces at its own beta, sample, life.

    Inputs: asm (Assembler); point (Point): the bound point; solve (BoundSolve): hot.
    Outputs: FloatArray (3, S), W: solar (sunlit samples at weight 1), albedo, Earth
        infrared per surface.
    """
    env = solve.envelope
    assert env is not None
    ex = asm.exchange(point)
    out = np.zeros((3, len(ex.ids)), dtype=np.float64)  # np.ndarray[float64, (3, S)]
    groups: dict[tuple[float, Life], list[int]] = {}
    for j, node in enumerate(ex.nodes):
        n = asm.index[node]
        groups.setdefault((float(env.beta_deg[n]), env.life[n]), []).append(j)
    altitude = asm.setup.study.orbit.altitude_m
    for (beta, life), surfaces in groups.items():
        p = dataclasses.replace(point, beta_deg=beta, life=life)
        solar, albedo, earth_ir = _surface_grid(asm, p)
        sunlit = asm.incident(p).incident.sunlit  # np.ndarray[bool, (T,)]
        lit = sunlit_fraction(beta, altitude, solar.shape[0])  # np.ndarray[float64, (T,)]
        zero = np.zeros_like(solar)  # np.ndarray[float64, (T, S)]
        weighted = envelope_samples(solar, zero, zero, sunlit, lit)  # np.ndarray[(T, S)]
        for j in surfaces:
            k = int(env.sample[asm.index[ex.nodes[j]]])
            out[:, j] = (weighted[k, j], albedo[k, j], earth_ir[k, j])
    return out


def _cold_loads(asm: Assembler, point: Point) -> FloatArray:
    """Surface loads of a cold bound: Earth infrared only (module notes).

    Inputs: asm (Assembler); point (Point): the bound point.
    Outputs: FloatArray (3, S), W: zero solar, zero albedo, Earth infrared per surface.
    """
    p = dataclasses.replace(point, beta_deg=0.0, life=Life.BOL)
    _, _, _, node_ir, _ = asm.flux_bands(p)
    k_min = np.argmin(node_ir, axis=0)  # np.ndarray[int64, (N,)]
    earth_ir = _surface_grid(asm, p)[2]
    ex = asm.exchange(p)
    out = np.zeros((3, len(ex.ids)), dtype=np.float64)  # np.ndarray[float64, (3, S)]
    for j, node in enumerate(ex.nodes):
        out[2, j] = earth_ir[int(k_min[asm.index[node]]), j]
    return out


def bound_flows(asm: Assembler, case: CaseDef, solve: BoundSolve) -> CaseFlows:
    """Flows of one flux set of a bound case at its steady state (branch 0).

    Inputs: asm (Assembler); case (CaseDef): ``bound_hot`` or ``bound_cold``; solve
        (BoundSolve): of that case.
    Outputs: CaseFlows (``bound`` True, ``life`` None).
    """
    point = bound_point(case, solve.flux)
    net = solve.problem.network
    branch = solve.branches[0]
    t_s = np.zeros(1, dtype=np.float64)  # np.ndarray[float64, (1,)]
    temps = branch.temps_k[None, :]  # np.ndarray[float64, (1, N)]
    states = np.array([branch.switch_on], dtype=np.bool_).reshape(1, len(branch.switch_on))
    if solve.envelope is not None:
        surf = _hot_loads(asm, point, solve)
    else:
        surf = _cold_loads(asm, point)
    power = (solve.problem.mean_loads_w - solve.env_loads_w)[None, :]  # (1, N)
    loads = (surf[0][None, :], surf[1][None, :], surf[2][None, :], power)
    rows = _flow_rows(asm, point, net, (t_s, temps, states), loads)
    temps_c = _temps_c(asm, t_s, temps)
    return CaseFlows(
        case.id, solve.flux, True, point.environment, point.pose, None, tuple(rows), temps_c,
        _diffusion(net),
    )  # fmt: skip


def case_flows(asm: Assembler, solution: CaseSolution, flux: str | None) -> list[CaseFlows]:
    """Flows of a solved case: one per flux set of a bound, one for an ``orbit``.

    Inputs: asm (Assembler): the environment of the case; solution (CaseSolution); flux
        (str | None): only this flux set of a bound; None for every one.
    Outputs: list[CaseFlows]: empty for a failed bound or orbit case, or a flux set the
        bound has not.
    Notes: raises ValueError for a transient, solved or failed (spec 4.1: no page).
    """
    if isinstance(solution, BoundSolution):
        solves = [s for s in solution.solves if flux is None or s.flux == flux]
        return [bound_flows(asm, solution.case, s) for s in solves]
    if isinstance(solution, OrbitSolution):
        return [orbit_flows(asm, solution)]
    if isinstance(solution, TransientSolution) or solution.case.kind is CaseKind.TRANSIENT:
        raise ValueError(
            f"case '{solution.case.id}' is a transient; a heat-flow page is written for a "
            "bound or an orbit case only"
        )
    return []


def node_balance(flows: CaseFlows) -> dict[str, float]:
    """Relative energy balance residual of every diffusion node (module notes).

    Inputs: flows (CaseFlows).
    Outputs: dict diffusion node -> ``|in - out| / max(gross, 1e-12)``, from the
        ``mean_w`` of the power, load, conductor and radiation rows.
    """
    net = dict.fromkeys(flows.diffusion, 0.0)
    gross = dict.fromkeys(flows.diffusion, 0.0)

    def add(node: str | None, value: float) -> None:
        """Add one term into a node. Inputs: node (str | None); value (float), W."""
        if node in net:
            net[node] += value
            gross[node] += 0.5 * abs(value)

    for row in flows.rows:
        if row.kind in LOAD_KINDS:
            add(row.a, row.mean_w)
        elif row.kind in LINK_KINDS:
            add(row.a, -row.mean_w)
            add(row.b, row.mean_w)
    return {n: abs(net[n]) / max(gross[n], 1e-12) for n in flows.diffusion}


def heatflow_solutions(solutions: Mapping[str, CaseSolution]) -> list[CaseSolution]:
    """The solved bound and ``orbit`` cases that ask for a heat-flow page.

    Inputs: solutions (Mapping[str, CaseSolution]). Outputs: list[CaseSolution], in order.
    """
    return [
        s for s in solutions.values()
        if isinstance(s, BoundSolution | OrbitSolution) and s.case.heatflow
    ]  # fmt: skip


def write_heatflow_files(
    run_dir: Path,
    solutions: Sequence[CaseSolution],
    setups: Mapping[str, EnvSetup],
    source: PageSource,
    flux: str | None,
    assemblers: Mapping[str, Assembler] | None = None,
    views: ViewStore | None = None,
) -> list[Path]:
    """Write the flow table and the page of every flux set of the given cases.

    Inputs: run_dir (Path): ``runs/<graph>/<cases>`` (or its temporary folder);
        solutions (Sequence[CaseSolution]): the cases to write (``heatflow_solutions`` in
        a run); setups (Mapping[str, EnvSetup]): environment name -> setup; source
        (PageSource): the resolved data of the pages; flux (str | None): only this flux
        set of a bound; assemblers (Mapping[str, Assembler] | None): environment name ->
        an assembler of this process to reuse (those of the solve); views (ViewStore |
        None): the view store of an assembler built here; None for a private one.
    Outputs: list[Path] written, into ``case_dir(run_dir, id)``.
    Notes: one ``Assembler`` (given or built here) and one page base per environment; a
        failed case writes nothing; raises ValueError for a transient.
    """
    used: dict[str, Assembler] = dict(assemblers) if assemblers is not None else {}
    bases: dict[str, JsonObj] = {}
    written: list[Path] = []
    for solution in solutions:
        env = solution.case.environment or ""
        if env not in used:
            used[env] = Assembler(setups[env], views)
        for flows in case_flows(used[env], solution, flux):
            if env not in bases:
                bases[env] = source.base(env)
            folder = case_dir(run_dir, solution.case.id)
            written += write_flow_files(folder, bases[env], flows.page())
    return written
