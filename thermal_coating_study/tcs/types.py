"""Shared data types and the interface contract for the thermal coating study.

This module is the only coupling between the work packages. It holds data only: no
physics, no I/O. Every other module in ``tcs`` imports from here and from numpy/scipy.
Nothing in ``tcs`` imports from the rest of the repository.

Units: SI everywhere. Temperatures are kelvin inside the model and are converted to
deg C only when results are reported. Angles in the public API are degrees where the
name ends in ``_deg`` and radians otherwise.

Frames
------
LVLH (local orbital) frame:
    +x = velocity direction (ram), +z = nadir, +y = z cross x = minus the orbit normal
    ``r x v``. In the +XVV station attitude +y is starboard.
Body (payload) frame:
    +x = stowed lens direction, +y = outward normal of the starboard kickplate,
    +z = open side of the payload (aperture side). The mounting plate is on the -z side.
    Envelope: 0.200 m along x, 0.150 m along y, 0.150 m along z.
On-facility in +XVV the body frame equals the LVLH frame: +x ram, -x wake (backstop),
+y starboard (motor), -y port (Jetson), +z nadir (aperture), -z zenith (mounting plate).
An attitude is a 3x3 rotation ``r_body_to_lvlh`` so that ``n_lvlh = r_body_to_lvlh @ n_body``.
Beta is positive when the Sun is on the ``r x v`` side, which is -y in LVLH: at positive
beta the port face is sunlit in +XVV.

Sign conventions
----------------
Heat flow through a conductor or radiation link is positive from ``node_a`` to
``node_b``. A heat load is positive into its node.

Interface contract (functions each module must provide)
-------------------------------------------------------
tcs.finishes
    FINISHES: Mapping[str, Finish]
    get_finish(name: str) -> Finish
    optical(finish: Finish, state: FinishState, corner: Corner) -> Optical
tcs.env
    ENV_HOT, ENV_NOMINAL, ENV_COLD: EnvParams; ENV_SETS: Mapping[str, EnvParams]
    orbit_period_s(altitude_m: float) -> float
    eclipse_fraction(beta_deg: float, altitude_m: float) -> float
    earth_view_factor(normal_lvlh: FloatArray, altitude_m: float) -> float
    attitude_matrix(attitude: Attitude) -> FloatArray            # (3, 3)
    axis_aligned_rotations() -> FloatArray                       # (24, 3, 3)
    random_rotations(n: int, seed: int) -> FloatArray            # (n, 3, 3)
    face_fluxes(normals_lvlh: FloatArray, orbit: OrbitCase, n_steps: int) -> FluxHistory
tcs.radiation
    rect_patch(name, surface, origin, edge_u, edge_v) -> Patch
    box_patches(surface: str, center: FloatArray, size: FloatArray) -> tuple[Patch, ...]
    view_factors(patches: Sequence[Patch], n_rays: int, seed: int) -> ViewFactors
    gebhart(f: FloatArray, eps: FloatArray) -> FloatArray        # (n, n)
    radiation_links(vf: ViewFactors, eps: FloatArray, nodes: Sequence[str]) -> tuple[RadLink, ...]
    absorbed_fractions(vf: ViewFactors, absorptivity: FloatArray, source: str) -> FloatArray
tcs.network
    conductance_matrix(net: Network, switch_on: Sequence[bool]) -> FloatArray
    conductor_flows(net: Network, temps_k: FloatArray, switch_on: Sequence[bool]) -> FloatArray
    radiation_flows(net: Network, temps_k: FloatArray) -> FloatArray
    update_switches(net, temps_k, switch_on: Sequence[bool]) -> tuple[bool, ...]
tcs.solve
    solve_steady(net, loads_w, switch_on=None, guess_k=None) -> SteadyResult
    solve_steady_branches(net, loads_w) -> tuple[SteadyResult, ...]
    solve_transient(net, schedule, start_k, t_end_s, dt_s) -> TransientResult
    solve_cyclic(net, schedule, dt_s, tol_k, max_orbits, start_k=None) -> TransientResult
"""

import enum
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

SIGMA_W_PER_M2_K4: float = 5.670374419e-8
ZERO_C_K: float = 273.15
T_SPACE_K: float = 3.0


def c_to_k(temp_c: float) -> float:
    """Convert a temperature from deg C to kelvin.

    Inputs: temp_c (float), temperature in deg C.
    Outputs: float, temperature in kelvin.
    """
    return temp_c + ZERO_C_K


def k_to_c(temp_k: float) -> float:
    """Convert a temperature from kelvin to deg C.

    Inputs: temp_k (float), temperature in kelvin.
    Outputs: float, temperature in deg C.
    """
    return temp_k - ZERO_C_K


class Level(enum.Enum):
    """Which end of an uncertainty band to use."""

    LOW = "LOW"
    NOM = "NOM"
    HIGH = "HIGH"


class FinishState(enum.Enum):
    """Age of a surface finish: start of life, or after 6 months on the ISS exterior."""

    NEW = "NEW"
    AGED = "AGED"


class Attitude(enum.Enum):
    """Named station attitudes. Each maps the body frame to the LVLH frame on-facility.

    XVV_POS is the baseline (+x body = ram). XVV_NEG is a 180 deg yaw. YVV_POS and
    YVV_NEG are +/-90 deg yaws, which put a kickplate normal on the velocity vector.
    """

    XVV_POS = "XVV_POS"
    XVV_NEG = "XVV_NEG"
    YVV_POS = "YVV_POS"
    YVV_NEG = "YVV_NEG"


class SwitchSense(enum.Enum):
    """Which temperature a thermal switch reads to decide its state."""

    COLDER_END = "COLDER_END"
    NODE_A = "NODE_A"
    NODE_B = "NODE_B"


@dataclass(slots=True, frozen=True)
class Band:
    """A low / nominal / high value of one uncertain quantity.

    Inputs: lo, nom, hi (float), in the quantity's own SI unit, with lo <= nom <= hi.
    Notes: ``pick`` selects one of the three by Level.
    """

    lo: float
    nom: float
    hi: float

    def pick(self, level: Level) -> float:
        """Return the band value for a level.

        Inputs: level (Level).
        Outputs: float, the lo, nom or hi value.
        """
        if level is Level.LOW:
            return self.lo
        if level is Level.HIGH:
            return self.hi
        return self.nom


@dataclass(slots=True, frozen=True)
class Corner:
    """A correlated choice of band levels for the uncertain inputs.

    Inputs:
        name (str): label used in result tables.
        absorptance (Level): level for every solar absorptance band.
        emittance (Level): level for every infrared emittance band.
        joints (Level): level for bolted-joint conductances.
        links (Level): level for straps, the motor path and lens threads.
    Notes: three corners are predefined below. Screening studies vary one field at a time.
    """

    name: str
    absorptance: Level
    emittance: Level
    joints: Level
    links: Level


CORNER_COLD = Corner("COLD", Level.LOW, Level.HIGH, Level.HIGH, Level.HIGH)
CORNER_NOMINAL = Corner("NOMINAL", Level.NOM, Level.NOM, Level.NOM, Level.NOM)
CORNER_HOT = Corner("HOT", Level.HIGH, Level.LOW, Level.LOW, Level.LOW)


@dataclass(slots=True, frozen=True)
class Finish:
    """Thermo-optical description of one surface finish.

    Inputs:
        name (str): key used in design configurations.
        absorptance_new (Band): solar absorptance at start of life.
        absorptance_aged (Band): solar absorptance after 6 months external exposure.
        emittance (Band): infrared emittance (treated as stable with age).
        specular (bool): True if the finish is largely specular. Used only as a
            non-thermal constraint flag in the decision matrix.
        min_service_temp_k (float | None): lowest rated temperature of the finish or its
            adhesive, or None if no rating applies. Constraint flag only.
        source (str): where the numbers come from (INPUTS.md section or research note).
    """

    name: str
    absorptance_new: Band
    absorptance_aged: Band
    emittance: Band
    specular: bool
    min_service_temp_k: float | None
    source: str


@dataclass(slots=True, frozen=True)
class Optical:
    """One resolved pair of surface properties.

    Inputs: absorptance (float, solar, 0 to 1), emittance (float, infrared, 0 to 1).
    """

    absorptance: float
    emittance: float


@dataclass(slots=True, frozen=True)
class EnvParams:
    """One natural-environment parameter set.

    Inputs:
        name (str): label, for example "HOT" or a paired-set identifier.
        solar_w_per_m2 (float): solar constant.
        albedo (float): Earth albedo coefficient, before any solar-zenith correction.
        olr_w_per_m2 (float): Earth outgoing longwave radiation at the top of atmosphere.
    """

    name: str
    solar_w_per_m2: float
    albedo: float
    olr_w_per_m2: float


@dataclass(slots=True, frozen=True)
class OrbitCase:
    """One orbit and environment combination.

    Inputs:
        beta_deg (float): solar beta angle, positive toward ``r x v`` (see module notes).
        altitude_m (float): circular orbit altitude.
        env (EnvParams): natural-environment parameters.
    """

    beta_deg: float
    altitude_m: float
    env: EnvParams


@dataclass(slots=True, frozen=True)
class FluxHistory:
    """Incident environmental flux on a set of flat faces over one orbit.

    Inputs:
        t_s: time from orbit noon, uniform grid over one period, endpoint excluded.
        period_s (float): orbit period.
        sunlit: True where the spacecraft is outside the Earth's shadow.
        solar_w_per_m2, albedo_w_per_m2, earth_ir_w_per_m2: INCIDENT flux per face. The
            caller multiplies by absorptance or emittance and by area.
    Notes: array shapes are given at each field. Faces are in the order of the normals
    passed to ``face_fluxes``.
    """

    t_s: FloatArray  # np.ndarray[float64, (T,)]
    period_s: float
    sunlit: BoolArray  # np.ndarray[bool, (T,)]
    solar_w_per_m2: FloatArray  # np.ndarray[float64, (T, F)]
    albedo_w_per_m2: FloatArray  # np.ndarray[float64, (T, F)]
    earth_ir_w_per_m2: FloatArray  # np.ndarray[float64, (T, F)]


@dataclass(slots=True, frozen=True)
class Patch:
    """One flat one-sided rectangle used for view-factor ray casting.

    Inputs:
        name (str): unique patch label.
        surface (str): name of the radiating surface this patch belongs to. Several
            patches may share one surface (for example the six faces of a box).
        origin: one corner of the rectangle, body frame, metres.
        edge_u, edge_v: the two edge vectors from the origin, metres, perpendicular.
    Notes: the emitting side is the side of ``edge_u x edge_v``. Rays arriving from the
    back side are still intercepted (the patch is opaque).
    """

    name: str
    surface: str
    origin: FloatArray  # np.ndarray[float64, (3,)]
    edge_u: FloatArray  # np.ndarray[float64, (3,)]
    edge_v: FloatArray  # np.ndarray[float64, (3,)]


@dataclass(slots=True, frozen=True)
class ViewFactors:
    """View factors between named radiating surfaces of one enclosure.

    Inputs:
        names (tuple[str, ...]): surface names, in matrix order.
        areas_m2: emitting area of each surface.
        f: view-factor matrix, ``f[i, j]`` from surface i to surface j. Reciprocity
            (``A_i f_ij = A_j f_ji``) holds and every row sums to 1.
        leak_fraction (float): largest fraction of rays from any surface that hit
            nothing before normalization. A closed enclosure gives a value near 0.
    """

    names: tuple[str, ...]
    areas_m2: FloatArray  # np.ndarray[float64, (S,)]
    f: FloatArray  # np.ndarray[float64, (S, S)]
    leak_fraction: float


@dataclass(slots=True, frozen=True)
class Node:
    """One lumped thermal node.

    Inputs:
        name (str): unique label.
        capacitance_j_per_k (float): heat capacity. Ignored for boundary nodes.
        boundary (bool): True if the temperature is prescribed.
        temp_k (float): prescribed temperature for a boundary node, default initial
            temperature otherwise.
    """

    name: str
    capacitance_j_per_k: float
    boundary: bool
    temp_k: float


@dataclass(slots=True, frozen=True)
class ThermalSwitch:
    """A latching, power-limited conductance used for heat pipes and thermal switches.

    Inputs:
        g_on_w_per_k (float): conductance when on.
        g_off_w_per_k (float): conductance when off (for example a frozen pipe wall).
        t_on_k (float): the switch turns on when the sensed temperature rises above this.
        t_off_k (float): the switch turns off when the sensed temperature falls below
            this. Must be <= t_on_k; the gap is the hysteresis band.
        sense (SwitchSense): which temperature is sensed.
        q_max_w (float): transport limit when on. Use ``math.inf`` for no limit.
        initial_on (bool): state at the start of a transient.
    Notes: the state changes only between solver steps, never inside a nonlinear solve,
    so it cannot chatter. A steady-state solve is done per assumed state.
    """

    g_on_w_per_k: float
    g_off_w_per_k: float
    t_on_k: float
    t_off_k: float
    sense: SwitchSense
    q_max_w: float
    initial_on: bool


@dataclass(slots=True, frozen=True)
class Conductor:
    """A conduction link between two nodes.

    Inputs:
        name (str): unique label, used in heat-flow tables.
        node_a, node_b (str): node names.
        g_w_per_k (float): conductance. Ignored if ``switch`` is set.
        switch (ThermalSwitch | None): optional latching behavior.
    """

    name: str
    node_a: str
    node_b: str
    g_w_per_k: float
    switch: ThermalSwitch | None


@dataclass(slots=True, frozen=True)
class RadLink:
    """A radiation link between two nodes.

    Inputs:
        name (str): unique label.
        node_a, node_b (str): node names.
        area_factor_m2 (float): the product (emittance x area x exchange factor) so that
            the heat flow is ``SIGMA * area_factor_m2 * (T_a**4 - T_b**4)``.
    """

    name: str
    node_a: str
    node_b: str
    area_factor_m2: float


@dataclass(slots=True, frozen=True)
class Network:
    """A complete lumped thermal network.

    Inputs:
        nodes (tuple[Node, ...]): diffusion and boundary nodes, in matrix order.
        conductors (tuple[Conductor, ...]): conduction links. Switches are indexed by
            their position among the conductors that have ``switch`` set.
        rad_links (tuple[RadLink, ...]): radiation links.
    """

    nodes: tuple[Node, ...]
    conductors: tuple[Conductor, ...]
    rad_links: tuple[RadLink, ...]

    def index(self, name: str) -> int:
        """Return the matrix index of a node.

        Inputs: name (str), node name.
        Outputs: int, position in ``nodes``. Raises ValueError if the name is unknown.
        """
        for i, node in enumerate(self.nodes):
            if node.name == name:
                return i
        raise ValueError(f"unknown node: {name}")

    def node_names(self) -> tuple[str, ...]:
        """Return all node names in matrix order.

        Outputs: tuple[str, ...].
        """
        return tuple(node.name for node in self.nodes)


@dataclass(slots=True, frozen=True)
class LoadSchedule:
    """Heat loads on every node against time.

    Inputs:
        t_s: strictly increasing sample times, starting at 0.
        q_w: load on each node at each sample time, in node order. Boundary-node columns
            are ignored. Values between samples are linearly interpolated; a step change
            is written as two samples a small time apart.
        period_s (float | None): if set, the schedule repeats with this period (the last
            sample must be before ``period_s``). If None the last sample is held.
    """

    t_s: FloatArray  # np.ndarray[float64, (M,)]
    q_w: FloatArray  # np.ndarray[float64, (M, N)]
    period_s: float | None


@dataclass(slots=True, frozen=True)
class SteadyResult:
    """Result of one steady-state solve.

    Inputs:
        node_names (tuple[str, ...]): node order.
        temps_k: node temperatures, boundary nodes included.
        residual_w (float): largest absolute heat imbalance over the diffusion nodes.
        converged (bool): True if the residual is below the solver tolerance.
        switch_on (tuple[bool, ...]): switch states assumed for this solution.
        self_consistent (bool): True if every switch state agrees with the solved
            temperatures (always True when the network has no switch).
    """

    node_names: tuple[str, ...]
    temps_k: FloatArray  # np.ndarray[float64, (N,)]
    residual_w: float
    converged: bool
    switch_on: tuple[bool, ...]
    self_consistent: bool


@dataclass(slots=True, frozen=True)
class TransientResult:
    """Result of one transient or cyclic solve.

    Inputs:
        node_names (tuple[str, ...]): node order.
        t_s: output times. For a cyclic solve this is the last orbit only, from 0.
        temps_k: node temperatures at each output time.
        switch_on: switch states at each output time (zero columns if no switch).
        converged (bool): for a cyclic solve, True if the repeat criterion was met;
            always True for a plain transient.
        orbits_run (int): number of orbits integrated (0 for a plain transient).
        cycle_error_k (float): largest end-to-start temperature difference over the last
            orbit (0.0 for a plain transient).
    """

    node_names: tuple[str, ...]
    t_s: FloatArray  # np.ndarray[float64, (T,)]
    temps_k: FloatArray  # np.ndarray[float64, (T, N)]
    switch_on: BoolArray  # np.ndarray[bool, (T, K)]
    converged: bool
    orbits_run: int
    cycle_error_k: float


class Severity(enum.Enum):
    """Severity of a validation finding.

    ERROR stops a run; WARN and INFO are reported only.
    """

    ERROR = "ERROR"
    WARN = "WARN"
    INFO = "INFO"


@dataclass(slots=True, frozen=True)
class Finding:
    """One result of an input or result check.

    Inputs:
        rule (str): rule id of the spec, for example ``"S2"``.
        severity (Severity): ERROR, WARN or INFO.
        obj (str): the object the finding is about, ``<file>:<json-like path>``, for
            example ``baseline.json:nodes[kick_stbd].surfaces[stbd_outer].x_m``.
        message (str): one sentence that says what is wrong and what to do.
    Notes: findings are data. No check prints or raises for a rule violation.
    """

    rule: str
    severity: Severity
    obj: str
    message: str
