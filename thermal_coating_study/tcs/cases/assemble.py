"""Point conditions + coating + life -> ``Network`` and ``LoadSchedule`` (spec 5.6 steps
6 to 8, 5.7; notes R7, R10, R11, R12, R13, R33).

``Assembler`` holds one environment (graph, environment, study and the traced geometry
of every pose) and builds the solver input of any point. It reuses work: the geometry
is traced once (``EnvSetup``), the load view once per pose and frame, the incident loads
once per (pose, frame, beta, flux set) (a small LRU, so the caller should take all
lives and coatings of a point together), and only the absorption matrices and the
infrared links change per coating and life.

Network (node order): payload nodes in graph order (diffusion, heat capacity from the
mass items), environment nodes in file order (boundary nodes at the temperature of the
case's flux set, diffusion nodes with their heat capacity), then ``space`` (boundary, at
``space_temp_k``). Sky-region nodes are environment boundary nodes; with ``space`` they
are the black sinks of the exchange (R7). Conductors: the graph's (switches mapped to
``ThermalSwitch``), ``mount`` (payload mount node to the environment node), the
environment's. Radiation: ``exchange.ir_links`` of the coating's emittances.

Loads: per band the incident power per surface (flux x net area) times the absorption
matrix of that band (R11), summed into nodes; plus the power of the schedule's modes.
The load schedule is periodic with the orbit period; its samples are the flux grid plus
the 1 s step samples of the power (R13); the flux is interpolated linearly and
periodically at the extra samples. The steady loads are ``network.steady_loads`` of that
schedule: the orbit mean of the absorbed loads plus the time-weighted mean power (R12).

Frames: a station environment uses ``station_frames(attitude)``; a free one
``free_frames(orientation)``. The exchange depends on the orientation only in a free
environment with sky regions (``build.exchange_for`` per orientation).

Classes: EnvSetup, Problem, Bands, Assembler. Functions: periodic_interp, periodic_mean,
node_names, output_nodes.

Satisfies: spec 5.6 steps 6 to 8, 5.7, notes R7, R10, R11, R12, R13, R33.
"""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from ..cases.envload import (
    Frames,
    LoadView,
    SurfaceLoads,
    free_frames,
    incident_loads,
    prepare_view,
    station_frames,
)
from ..geometry.cache import GeometryResult
from ..geometry.place import PlacedGeometry, kernel_regions
from ..inputs.derive import conductor_g_w_per_k, node_heat_capacity_j_per_k
from ..inputs.env_schema import Environment, EnvNodeKind
from ..inputs.graph_schema import ConductorDef, FixedFinish, Graph
from ..inputs.study_schema import Coating, Study
from ..resolve.build import exchange_for
from ..resolve.exchange import (
    SPACE,
    Absorption,
    Exchange,
    Life,
    absorption,
    gebhart_full,
    ir_links,
    surface_optics,
)
from ..resolve.refloads import flux_params
from ..types import Conductor, FloatArray, LoadSchedule, Network, Node, RadLink
from .points import Conditions, is_free
from .schedule import ModePlan, mode_plan, power_at, sample_times

DEFAULT_START_K: float = 293.15
LRU_SIZE: int = 16

FrameKey = tuple[str, int | str]


@dataclass(frozen=True, slots=True, eq=False)
class EnvSetup:
    """One environment ready to assemble.

    Inputs: graph (Graph); env (Environment); study (Study); geometry (dict[str,
        tuple[PlacedGeometry, GeometryResult]]): by pose, every pose the cases use.
    """

    graph: Graph
    env: Environment
    study: Study
    geometry: dict[str, tuple[PlacedGeometry, GeometryResult]]


@dataclass(frozen=True, slots=True, eq=False)
class Problem:
    """Solver input of one point, coating and life.

    Inputs: network (Network); schedule (LoadSchedule | None): periodic loads, None when
        only the steady state is needed; mean_loads_w (FloatArray, (N,)): steady loads;
        plan (ModePlan); beta_deg, altitude_m (float): for the sunlit flag;
        mount_index (int | None): conductor index of ``mount``; outputs (tuple[int,
        ...]): indices of the nodes written to the tables; e3_error (float): largest
        relative bookkeeping error of the two bands (rule E3).
    """

    network: Network
    schedule: LoadSchedule | None
    mean_loads_w: FloatArray  # np.ndarray[float64, (N,)]
    plan: ModePlan
    beta_deg: float
    altitude_m: float
    mount_index: int | None
    outputs: tuple[int, ...]
    e3_error: float


@dataclass(frozen=True, slots=True, eq=False)
class Bands:
    """Absorbed environment loads per surface and power per node at given times.

    Inputs: solar, albedo, earth_ir (FloatArray, (M, S)): W per real surface, the power
        that surface absorbs, ``sum_i P_i to_surfaces[i, j]``: its own incident load
        times its absorptivity plus what it absorbs of the reflections from the other
        surfaces (R11). Summed over the surfaces of a node it is that node's environmental
        load of the band; power (FloatArray, (M, N)), W per network node.
    """

    solar: FloatArray  # np.ndarray[float64, (M, S)]
    albedo: FloatArray  # np.ndarray[float64, (M, S)]
    earth_ir: FloatArray  # np.ndarray[float64, (M, S)]
    power: FloatArray  # np.ndarray[float64, (M, N)]


def periodic_interp(
    grid_t: FloatArray, values: FloatArray, period: float, times: FloatArray
) -> FloatArray:
    """Linear interpolation of a periodic sampled signal.

    Inputs: grid_t (FloatArray, (T,)): from 0, below the period; values (FloatArray,
        (T, N)); period (float); times (FloatArray, (M,)), any values.
    Outputs: FloatArray, (M, N).
    """
    t_ext = np.append(grid_t, period)  # np.ndarray[float64, (T + 1,)]
    v_ext = np.vstack([values, values[:1]])  # np.ndarray[float64, (T + 1, N)]
    tm = np.mod(np.asarray(times, dtype=np.float64), period)  # np.ndarray[float64, (M,)]
    j = np.clip(np.searchsorted(t_ext, tm, side="right") - 1, 0, t_ext.size - 2)
    w = (tm - t_ext[j]) / (t_ext[j + 1] - t_ext[j])  # np.ndarray[float64, (M,)]
    out: FloatArray = v_ext[j] * (1.0 - w)[:, None] + v_ext[j + 1] * w[:, None]
    return out


def periodic_mean(times: FloatArray, values: FloatArray, period: float) -> FloatArray:
    """Mean over one period of a periodic piecewise-linear signal (exact trapezoid).

    Inputs: times (FloatArray, (M,)): from 0, below the period; values (FloatArray,
        (M, N)); period (float). Outputs: FloatArray, (N,).
    """
    dt = np.diff(np.append(times, period))  # np.ndarray[float64, (M,)]
    nxt = np.vstack([values[1:], values[:1]])  # np.ndarray[float64, (M, N)]
    out: FloatArray = np.sum(0.5 * (values + nxt) * dt[:, None], axis=0) / period
    return out


def node_names(graph: Graph, env: Environment) -> tuple[str, ...]:
    """Network node order: payload, environment, ``space``. Outputs: tuple[str, ...]."""
    return (*(n.id for n in graph.nodes), *(n.id for n in env.nodes), SPACE)


def output_nodes(graph: Graph, env: Environment) -> tuple[str, ...]:
    """Nodes written to the tables: payload nodes, then environment diffusion nodes.

    Inputs: graph; env. Outputs: tuple[str, ...].
    """
    diffusion = (n.id for n in env.nodes if n.kind is EnvNodeKind.DIFFUSION)
    return (*(n.id for n in graph.nodes), *diffusion)


class Assembler:
    """Builds the solver input of any point of one environment (see module notes).

    Inputs (constructor): setup (EnvSetup).
    Notes: mutable caches; use it in one process only.
    """

    def __init__(self, setup: EnvSetup) -> None:
        """Store the setup and empty caches. Inputs: setup (EnvSetup). Outputs: None."""
        self.setup = setup
        self.names = node_names(setup.graph, setup.env)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.regions = kernel_regions(setup.env)
        fixed: dict[str, FixedFinish] = dict(setup.graph.finishes)
        fixed.update(setup.env.finishes)
        self.fixed = fixed
        self._views: dict[tuple[str, FrameKey], LoadView] = {}
        self._exchanges: dict[tuple[str, int | None], Exchange] = {}
        self._absorb: dict[tuple[str, int | None, str, Life], tuple[Absorption, Absorption]] = {}
        self._links: dict[tuple[str, int | None, str], tuple[RadLink, ...]] = {}
        self._incident: OrderedDict[tuple[str, FrameKey, float, str], SurfaceLoads] = OrderedDict()
        outs = output_nodes(setup.graph, setup.env)
        self.outputs = tuple(self.index[name] for name in outs)

    def frames(self, cond: Conditions) -> tuple[FrameKey, Frames]:
        """Frame key and frames of a point. Inputs: cond. Outputs: (FrameKey, Frames)."""
        if is_free(self.setup.env):
            k = cond.orientation if cond.orientation is not None else 0
            return ("O", k), free_frames(k)
        if cond.attitude is None:
            raise ValueError("a station environment needs an attitude for every case.")
        return ("A", cond.attitude.value), station_frames(cond.attitude)

    def _geo(self, pose: str) -> tuple[PlacedGeometry, GeometryResult]:
        """Placed geometry and trace of a pose. Inputs: pose. Outputs: tuple."""
        if pose not in self.setup.geometry:
            raise ValueError(f"pose '{pose}' was not traced; it is not used by any case.")
        return self.setup.geometry[pose]

    def exchange_key(self, cond: Conditions) -> tuple[str, int | None]:
        """Key of the exchange of a point (pose and, if it matters, the orientation)."""
        if is_free(self.setup.env) and self.setup.env.sky:
            return cond.pose, cond.orientation if cond.orientation is not None else 0
        return cond.pose, None

    def exchange(self, cond: Conditions) -> Exchange:
        """Exchange matrix of a point (cached). Inputs: cond. Outputs: Exchange."""
        key = self.exchange_key(cond)
        if key not in self._exchanges:
            placed, geo = self._geo(cond.pose)
            self._exchanges[key] = exchange_for(placed, geo, self.setup.env, self.frames(cond)[1])
        return self._exchanges[key]

    def view(self, cond: Conditions) -> LoadView:
        """Load view of a point (cached per pose and frame). Outputs: LoadView."""
        fkey, frames = self.frames(cond)
        key = (cond.pose, fkey)
        if key not in self._views:
            geo = self._geo(cond.pose)[1]
            altitude = self.setup.study.orbit.altitude_m
            self._views[key] = prepare_view(geo.visibility, frames, self.regions, altitude)
        return self._views[key]

    def incident(self, cond: Conditions) -> SurfaceLoads:
        """Incident flux of a point (LRU cache). Inputs: cond. Outputs: SurfaceLoads."""
        key = (cond.pose, self.frames(cond)[0], float(cond.beta_deg), cond.flux)
        if key in self._incident:
            self._incident.move_to_end(key)
            return self._incident[key]
        study = self.setup.study
        loads = incident_loads(
            self.view(cond),
            cond.beta_deg,
            flux_params(study, cond.flux),
            study.numerics.flux_steps_per_orbit,
            study.orbit.albedo_sza_correction,
            False,
        )
        self._incident[key] = loads
        if len(self._incident) > LRU_SIZE:
            self._incident.popitem(last=False)
        return loads

    def _finishes(self, pose: str) -> list[str | None]:
        """Fixed finish per placed surface. Inputs: pose. Outputs: list[str | None]."""
        return [p.finish for p in self._geo(pose)[0].surfaces]

    def absorptions(
        self, cond: Conditions, coating: Coating, life: Life
    ) -> tuple[Absorption, Absorption]:
        """Absorption matrices of the solar and the infrared band (cached).

        Inputs: cond; coating; life. Outputs: (solar, infrared) Absorption.
        """
        ekey = self.exchange_key(cond)
        key = (ekey[0], ekey[1], coating.id, life)
        if key not in self._absorb:
            ex = self.exchange(cond)
            alpha, eps = surface_optics(self._finishes(cond.pose), self.fixed, coating, life)
            self._absorb[key] = (absorption(ex, alpha), absorption(ex, eps))
        return self._absorb[key]

    def links(self, cond: Conditions, coating: Coating) -> tuple[RadLink, ...]:
        """Infrared links of a point and coating (cached; emittance has no life)."""
        ekey = self.exchange_key(cond)
        key = (ekey[0], ekey[1], coating.id)
        if key not in self._links:
            _, eps = surface_optics(self._finishes(cond.pose), self.fixed, coating, Life.BOL)
            self._links[key] = ir_links(self.exchange(cond), eps)
        return self._links[key]

    def space_factors(self, cond: Conditions, coating: Coating) -> FloatArray:
        """``eps_i A_i B[i, space]`` of every real surface (for net flows to space).

        Inputs: cond; coating. Outputs: FloatArray, (S,), m^2.
        """
        ex = self.exchange(cond)
        _, eps = surface_optics(self._finishes(cond.pose), self.fixed, coating, Life.BOL)
        b = gebhart_full(ex, eps)  # np.ndarray[float64, (S, S + K)]
        out: FloatArray = eps * ex.areas_m2 * b[:, len(ex.ids)]
        return out

    def network(self, cond: Conditions, coating: Coating) -> Network:
        """Network of a point and coating (see module notes). Outputs: Network."""
        graph, env, study = self.setup.graph, self.setup.env, self.setup.study
        nodes: list[Node] = [
            Node(n.id, node_heat_capacity_j_per_k(n, graph.materials), False, DEFAULT_START_K)
            for n in graph.nodes
        ]
        for e in env.nodes:
            if e.kind is EnvNodeKind.BOUNDARY:
                temps = e.temp.temps_k if e.temp is not None else {}
                if cond.flux not in temps:
                    raise ValueError(f"node '{e.id}' has no temperature for flux '{cond.flux}'.")
                nodes.append(Node(e.id, 0.0, True, temps[cond.flux]))
            else:
                cap = e.heat_capacity_j_per_k if e.heat_capacity_j_per_k is not None else 0.0
                nodes.append(Node(e.id, cap, False, DEFAULT_START_K))
        nodes.append(Node(SPACE, 0.0, True, study.space_temp_k))
        conductors: list[Conductor] = []
        for c in graph.conductors:
            conductors.append(self._conductor(c, graph))
        if env.mount is not None and graph.mount is not None:
            conductors.append(
                Conductor("mount", graph.mount.node, env.mount.to, env.mount.g_w_per_k, None)
            )
        for c in env.conductors:
            conductors.append(self._conductor(c, graph))
        return Network(tuple(nodes), tuple(conductors), self.links(cond, coating))

    @staticmethod
    def _conductor(c: ConductorDef, graph: Graph) -> Conductor:
        """One conductor of the network. Inputs: c (ConductorDef); graph. Outputs: Conductor."""
        if c.switch is not None:
            return Conductor(c.id, c.a, c.b, 0.0, c.switch.to_thermal_switch())
        g = conductor_g_w_per_k(c, graph.materials)
        return Conductor(c.id, c.a, c.b, 0.0 if g is None else g, None)

    def _to_network(self, absorb: Absorption) -> FloatArray:
        """0/1 matrix from absorption node order to network order. Outputs: (Nx, N)."""
        out = np.zeros((len(absorb.nodes), len(self.names)), dtype=np.float64)  # (Nx, N)
        for i, name in enumerate(absorb.nodes):
            out[i, self.index[name]] = 1.0
        return out

    def flux_bands(
        self, cond: Conditions, coating: Coating, life: Life
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
        """Absorbed load per node and band on the flux grid, and the E3 error.

        Inputs: cond; coating; life.
        Outputs: (t_s (T,), solar (T, N), albedo (T, N), earth_ir (T, N), e3 (float)).
        """
        inc = self.incident(cond).incident
        areas = self.exchange(cond).areas_m2  # np.ndarray[float64, (S,)]
        a_sol, a_ir = self.absorptions(cond, coating, life)
        m_sol, m_ir = self._to_network(a_sol), self._to_network(a_ir)
        p_dir = inc.solar_w_per_m2 * areas  # np.ndarray[float64, (T, S)]
        p_alb = inc.albedo_w_per_m2 * areas  # np.ndarray[float64, (T, S)]
        p_ir = inc.earth_ir_w_per_m2 * areas  # np.ndarray[float64, (T, S)]
        e3 = 0.0
        for power, ab in ((np.mean(p_dir + p_alb, axis=0), a_sol), (np.mean(p_ir, axis=0), a_ir)):
            total = float(np.sum(power))
            ends = float(np.sum(power @ ab.to_nodes) + power @ ab.lost)
            e3 = max(e3, abs(ends - total) / max(abs(total), 1e-300))
        solar = p_dir @ a_sol.to_nodes @ m_sol  # np.ndarray[float64, (T, N)]
        albedo = p_alb @ a_sol.to_nodes @ m_sol  # np.ndarray[float64, (T, N)]
        earth_ir = p_ir @ a_ir.to_nodes @ m_ir  # np.ndarray[float64, (T, N)]
        return inc.t_s, solar, albedo, earth_ir, e3

    def plan(self, cond: Conditions) -> ModePlan:
        """Mode plan of a point. Inputs: cond. Outputs: ModePlan."""
        period = self.incident(cond).incident.period_s
        return mode_plan(self.setup.study, cond.schedule, cond.duty, cond.beta_deg, period)

    def bands_at(self, cond: Conditions, coating: Coating, life: Life, times: FloatArray) -> Bands:
        """Absorbed loads per surface and band, and power, at given times (heat-flow tables).

        Inputs: cond; coating; life; times (FloatArray, (M,)), s from orbit noon.
        Outputs: Bands.
        Notes: the surface loads are mapped from the incident loads on the flux grid and
            then interpolated; interpolation is linear, so their sum per node equals the
            node loads of ``problem`` at the same times to rounding.
        """
        inc = self.incident(cond).incident
        areas = self.exchange(cond).areas_m2  # np.ndarray[float64, (S,)]
        a_sol, a_ir = self.absorptions(cond, coating, life)
        s_sol, s_ir = a_sol.to_surfaces, a_ir.to_surfaces  # np.ndarray[float64, (S, S)]
        period = inc.period_s
        return Bands(
            periodic_interp(inc.t_s, (inc.solar_w_per_m2 * areas) @ s_sol, period, times),
            periodic_interp(inc.t_s, (inc.albedo_w_per_m2 * areas) @ s_sol, period, times),
            periodic_interp(inc.t_s, (inc.earth_ir_w_per_m2 * areas) @ s_ir, period, times),
            power_at(self.plan(cond), self.setup.graph, self.names, times),
        )

    def sample_times(self, cond: Conditions) -> tuple[FloatArray, float]:
        """Sample times of the load schedule of a point and the period.

        Inputs: cond. Outputs: (FloatArray, (M,), period (float)).
        """
        inc = self.incident(cond).incident
        return sample_times(inc.t_s, self.plan(cond)), inc.period_s

    def problem(
        self, cond: Conditions, coating: Coating, life: Life, with_schedule: bool
    ) -> Problem:
        """Solver input of one point, coating and life.

        Inputs: cond; coating; life; with_schedule (bool): False leaves the periodic
            schedule out (steady solves only).
        Outputs: Problem.
        """
        t_s, solar, albedo, earth_ir, e3 = self.flux_bands(cond, coating, life)
        period = self.incident(cond).incident.period_s
        plan = self.plan(cond)
        env_load = solar + albedo + earth_ir  # np.ndarray[float64, (T, N)]
        times = sample_times(t_s, plan)  # np.ndarray[float64, (M,)]
        q = periodic_interp(t_s, env_load, period, times)  # np.ndarray[float64, (M, N)]
        q = q + power_at(plan, self.setup.graph, self.names, times)
        mean = periodic_mean(times, q, period)  # np.ndarray[float64, (N,)]
        schedule = LoadSchedule(times, q, period) if with_schedule else None
        network = self.network(cond, coating)
        mount = next((i for i, c in enumerate(network.conductors) if c.name == "mount"), None)
        return Problem(
            network=network,
            schedule=schedule,
            mean_loads_w=mean,
            plan=plan,
            beta_deg=cond.beta_deg,
            altitude_m=self.setup.study.orbit.altitude_m,
            mount_index=mount,
            outputs=self.outputs,
            e3_error=e3,
        )
