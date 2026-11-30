"""Boundary models (on-facility, off-facility), case assembly, solving and reporting.

``build_case`` attaches space, a station hardware sink, the mount plane and either the
facility node or a transfer tray to a ``PayloadModel``, adds the environmental loads of
one orbit and the internal power schedule, and returns a ``CaseModel`` that the solvers in
``tcs.solve`` can run directly. ``solve_case_steady`` picks a self-consistent steady branch.

Non-obvious points:
- View of each payload face (and of each opening), per body direction (+x, -x, +y, -y,
  +z, -z), is split in this order: the mount plane takes ``plane_view``; of the rest,
  neighbors on the tray take ``neighbor_blocked``; of what is left, station hardware takes
  ``blocked``; the remainder is space. Every incident environmental flux is scaled by the
  space share (stated simplification: blockers hide the Earth as much as the sky).
- Radiation links per face: ``e A share`` to space, to the hardware sink (prescribed
  ``hardware_sink_k``), to the mount plane (the facility node on-facility, the tray node
  off-facility) and to the neighbors (the tray node: unpowered neighbors sit near the tray
  temperature). The plane and the blockers are treated as black. The exterior is convex.
- The mount-plane fractions come from the closed-form perpendicular-rectangle view factor
  of each side wall (0.150 m high) to the strip of plane in front of it: on-facility the
  SNIPPET carrier plate (0.45 m along body x, 0.24 m along y, ASSUMED orientation) with
  the payload centred, which gives 0.19 for the +x and -x faces and 0.11 for the +y and
  -y faces; off-facility a square tray of the tray area. The plane under the payload is
  the payload's own exposed plate where ``plate_exposed_area_m2`` > 0; it is still linked
  to the facility node (stated simplification). No payload face points -z; the zenith
  side of the payload is the mounting plate itself.
- Openings: the incident flux on the opening's outward normal times ``A * space share``
  enters as diffuse flux and is spread with the solar-band (solar and albedo) or
  infrared-band (Earth infrared) absorbed fractions of ``tcs.payload``. Every cavity link
  that ends on an opening is split like an exterior face.
- On-facility the mounting plate is a payload node connected to a prescribed facility
  node by ``mount_g_w_per_k``. The baseline mount is isolated (0.05 W/K); 1 W/K and above
  is a variant that needs a facility heat-flow allowance. Off-facility the plate is
  either adiabatic (no tray) or bolted to a tray modelled as its own diffusion node: a
  flat plate normal to body z that radiates from both sides and receives environmental
  flux in the payload attitude.
- Power steps are written as two samples ``2 POWER_STEP_HALF_WIDTH_S`` apart; the
  environmental load is linearly interpolated (periodically) onto those extra samples.
  Imaging is centred on orbit noon (t = 0) and clipped to the sunlit arc, because
  imaging does not run in eclipse (GIVEN).
- Reporting helpers (``summarize``, ``energy_check``) refuse a steady result that did not
  converge or whose switch states do not match its temperatures.
- ``build_case`` takes the environmental flux from ``cached_face_fluxes``, an in-memory
  cache keyed on the exact face normals, orbit and sample count, so sweeps that do not
  change the attitude, beta or environment compute the flux once.
"""

import enum
import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from .env import attitude_matrix, axis_aligned_rotations, eclipse_fraction, face_fluxes
from .finishes import get_finish, optical
from .network import (
    conductor_flows,
    initial_switch_states,
    loads_at_times,
    n_switches,
    radiation_flows,
    steady_loads,
)
from .payload import (
    CARRIER_PLATE_A_M,
    CARRIER_PLATE_B_M,
    ENV_Y_HALF_M,
    ENV_Z_MAX_M,
    ENV_Z_MIN_M,
    GUIDELINE_MAX_C,
    GUIDELINE_MIN_C,
    KICK_LEN_X_M,
    LENS_NODES,
    LIMITS,
    P_JETSON_OTHER_W,
    P_JETSON_TRACKING_W,
    P_MOTOR_W,
    P_SWIR_CAMERA_W,
    P_TOTAL_FULL_W,
    P_VIS_CAMERA_W,
    DesignConfig,
    PayloadModel,
    PowerState,
    eps_loss_w,
    power_by_node,
)
from .radiation import perpendicular_rect_view_factor
from .solve import solve_steady, solve_steady_branches
from .types import (
    T_SPACE_K,
    Attitude,
    Band,
    Conductor,
    Corner,
    FloatArray,
    FluxHistory,
    Level,
    LoadSchedule,
    Network,
    Node,
    OrbitCase,
    RadLink,
    SteadyResult,
    TransientResult,
    c_to_k,
    k_to_c,
)

DIRECTIONS: tuple[str, ...] = ("+x", "-x", "+y", "-y", "+z", "-z")
Six = tuple[float, float, float, float, float, float]
NO_VIEW: Six = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
Shares = tuple[float, float, float, float]  # space, station, plane, neighbor

STARBOARD_BLOCKED_BASELINE: float = 0.75  # ASSUMED meaning of "starboard blocked"
MOUNT_TEMP_COLD_C: float = 0.0  # GIVEN Aegis estimate, cold value
MOUNT_TEMP_HOT_C: float = 30.0  # GIVEN Aegis estimate, hot value
MOUNT_G_ISOLATED_W_PER_K: float = 0.05  # ASSUMED isolating washers (conduction notes)
MOUNT_G_BAND = Band(0.0, 0.05, 5.0)  # ASSUMED sweep ends: adiabatic, isolated, hard-bolted
MOUNT_G_SWEEP_W_PER_K: tuple[float, ...] = (0.0, 0.05, 0.3, 1.0, 5.0)  # ASSUMED sweep
MOUNT_G_ALLOWANCE_VARIANT_W_PER_K: float = 1.0  # at or above: needs a facility allowance
FACILITY_ALLOWANCE_FRACTION: float = 0.10  # ASSUMED until Aegis gives a number
FACILITY_ALLOWANCE_W: float = FACILITY_ALLOWANCE_FRACTION * P_TOTAL_FULL_W  # DERIVED 5 W
HARDWARE_STARBOARD_C = Band(-50.0, -10.0, 50.0)  # ASSUMED facility notes, site 5 starboard
CARRIER_PLATE_X_M: float = CARRIER_PLATE_A_M  # ASSUMED long carrier edge along body x
CARRIER_PLATE_Y_M: float = CARRIER_PLATE_B_M  # ASSUMED short carrier edge along body y
WALL_HEIGHT_M: float = ENV_Z_MAX_M - ENV_Z_MIN_M  # DERIVED 0.150 m side-face height
PAYLOAD_Y_M: float = 2.0 * ENV_Y_HALF_M  # DERIVED 0.150 m payload width

RESEARCH_BLOCKED: Mapping[Level, Six] = MappingProxyType(
    {
        Level.LOW: (0.10, 0.15, 0.60, 0.10, 0.30, 0.0),  # ASSUMED facility notes, site 5
        Level.NOM: (0.25, 0.30, 0.75, 0.20, 0.50, 0.0),  # ASSUMED facility notes, site 5
        Level.HIGH: (0.40, 0.45, 0.90, 0.35, 0.90, 0.0),  # ASSUMED, nadir 0.90 per review
    }
)
RESEARCH_HARDWARE_C: Mapping[Level, float] = MappingProxyType(
    {Level.LOW: -60.0, Level.NOM: -10.0, Level.HIGH: 50.0}  # ASSUMED facility notes 1.3
)
RESEARCH_FACILITY_C: Mapping[Level, float] = MappingProxyType(
    {Level.LOW: -20.0, Level.NOM: 15.0, Level.HIGH: 45.0}  # ASSUMED facility notes 6
)

OFF_FACILITY_STATION_C: float = -40.0  # ASSUMED station structure seen off-facility
TRAY_AREA_M2: float = 1.0  # ASSUMED transfer tray plan area
TRAY_FINISH: str = "clear_anodize"  # ASSUMED tray finish
TRAY_CAPACITANCE_J_PER_K: float = 18000.0  # ASSUMED, about 20 kg of aluminum
TRAY_G_PLATE_W_PER_K: float = 1.0  # ASSUMED plate-to-tray conductance

IMAGING_MIN_DEFAULT: float = 45.0  # ASSUMED about 50 percent utilization
JETSON_ECLIPSE_DEFAULT_W: float = P_JETSON_OTHER_W  # ASSUMED (25 W heater mode is an option)
MOTOR_IDLE_DEFAULT_W: float = 0.0  # GIVEN no power while holding position
POWER_STEP_HALF_WIDTH_S: float = 1.0  # numerical half width of a written power step
FLUX_CACHE_SIZE: int = 256  # environmental flux histories kept in memory per process

SPACE_NODE = "space"
SINK_NODE = "hw_sink"
FACILITY_NODE = "facility"
TRAY_NODE = "tray"
MOUNT_CONDUCTOR = "mount"
LABEL_ADIABATIC = "adiabatic"
LABEL_ISOLATED = "isolated"
LABEL_ALLOWANCE = "needs facility allowance"
LABEL_TRAY = "tray"


class Phase(enum.Enum):
    """Mission phase of a boundary case."""

    ON_FACILITY = "ON_FACILITY"
    OFF_FACILITY = "OFF_FACILITY"


@dataclass(slots=True, frozen=True)
class TrayConfig:
    """Transfer tray used as the off-facility mount.

    Inputs:
        area_m2 (float): plan area of the tray (each side), taken as a square.
        finish (str): finish key of both tray faces.
        capacitance_j_per_k (float): heat capacity.
        g_plate_w_per_k (float): mounting-plate-to-tray conductance.
    """

    area_m2: float
    finish: str
    capacitance_j_per_k: float
    g_plate_w_per_k: float


def default_tray() -> TrayConfig:
    """Return the ASSUMED default transfer tray.

    Outputs: TrayConfig (1 m^2, clear anodize, 18 kJ/K, 1 W/K).
    """
    return TrayConfig(TRAY_AREA_M2, TRAY_FINISH, TRAY_CAPACITANCE_J_PER_K, TRAY_G_PLATE_W_PER_K)


@dataclass(slots=True, frozen=True)
class BoundaryCase:
    """Thermal surroundings of the payload.

    Inputs:
        name (str): label.
        phase (Phase).
        r_body_to_lvlh (FloatArray, (3, 3)): attitude, ``n_lvlh = r @ n_body``.
        blocked (Six): view fraction blocked by station hardware per body direction, in
            the order of ``DIRECTIONS``, applied after the plane and the neighbors.
        hardware_sink_k (float): temperature of that station hardware. Explicit in every
            factory: on-facility hot +50 C, cold -50 C; off-facility -40 C.
        mount_temp_k (float | None): facility node temperature (on-facility).
        mount_g_w_per_k (float | None): plate-to-facility conductance (on-facility).
        tray (TrayConfig | None): transfer tray (off-facility), None for an adiabatic
            mount.
        neighbor_blocked (Six): view fraction blocked by unpowered neighbors on the tray,
            applied after the plane; exchanges with the tray node (off-facility only).
        plane_view (Six): view fraction of the mount plane (facility or tray).
    """

    name: str
    phase: Phase
    r_body_to_lvlh: FloatArray  # np.ndarray[float64, (3, 3)]
    blocked: Six
    hardware_sink_k: float
    mount_temp_k: float | None
    mount_g_w_per_k: float | None
    tray: TrayConfig | None
    neighbor_blocked: Six = NO_VIEW
    plane_view: Six = NO_VIEW


def plane_view_fractions(plane_x_m: float, plane_y_m: float) -> Six:
    """Return the view fraction of a mount plane from each payload direction.

    Inputs: plane_x_m, plane_y_m (float), plane edges along body x and y, m; the payload
        is centred on it.
    Outputs: Six, fractions for +x, -x, +y, -y (0 for +z and -z).
    Notes: ``perpendicular_rect_view_factor`` from a 0.150 m high wall to the strip of
    plane in front of it (same length as the wall, as deep as the margin). A margin of 0
    gives 0. The strip ignores the plane beside the wall, so the value is a lower bound.
    """
    margin_x = max(0.5 * (plane_x_m - KICK_LEN_X_M), 0.0)
    margin_y = max(0.5 * (plane_y_m - PAYLOAD_Y_M), 0.0)
    f_x = (
        perpendicular_rect_view_factor(PAYLOAD_Y_M, WALL_HEIGHT_M, margin_x)
        if margin_x > 0.0
        else 0.0
    )
    f_y = (
        perpendicular_rect_view_factor(KICK_LEN_X_M, WALL_HEIGHT_M, margin_y)
        if margin_y > 0.0
        else 0.0
    )
    return (f_x, f_x, f_y, f_y, 0.0, 0.0)


def facility_plane_view() -> Six:
    """Return the mount-plane view fractions on the SNIPPET carrier plate.

    Outputs: Six (about 0.19 on +x and -x, 0.11 on +y and -y).
    """
    return plane_view_fractions(CARRIER_PLATE_X_M, CARRIER_PLATE_Y_M)


def tray_plane_view(tray: TrayConfig) -> Six:
    """Return the mount-plane view fractions on a square tray.

    Inputs: tray (TrayConfig). Outputs: Six.
    """
    side = math.sqrt(tray.area_m2)
    return plane_view_fractions(side, side)


def on_facility_baseline(
    hot: bool,
    attitude: Attitude = Attitude.XVV_POS,
    starboard_blocked: float = STARBOARD_BLOCKED_BASELINE,
    mount_g_w_per_k: float = MOUNT_G_ISOLATED_W_PER_K,
    hardware_sink_k: float | None = None,
    plane_view: Six | None = None,
) -> BoundaryCase:
    """Return the owner-baseline on-facility boundary.

    Inputs:
        hot (bool): True for the 30 C mounting surface, False for 0 C (GIVEN).
        attitude (Attitude): station attitude (default +XVV).
        starboard_blocked (float): blocked fraction of the starboard (+y) view.
        mount_g_w_per_k (float): plate-to-facility conductance; default isolated
            0.05 W/K. 0 is the adiabatic bound; 1 W/K and above needs an allowance.
        hardware_sink_k (float | None): station hardware temperature; None means +50 C
            for the hot case and -50 C for the cold case (ASSUMED, facility notes).
        plane_view (Six | None): mount-plane fractions; None means ``facility_plane_view``.
    Outputs: BoundaryCase.
    Notes: owner baseline: starboard blocked, port, ram and wake clear, nadir sees the
    Earth. The side faces see the carrier plane at the facility temperature.
    """
    mount_k = c_to_k(MOUNT_TEMP_HOT_C if hot else MOUNT_TEMP_COLD_C)
    hw_default = c_to_k(HARDWARE_STARBOARD_C.hi if hot else HARDWARE_STARBOARD_C.lo)
    return BoundaryCase(
        name=f"on_baseline_{'hot' if hot else 'cold'}_{attitude.value}",
        phase=Phase.ON_FACILITY,
        r_body_to_lvlh=attitude_matrix(attitude),
        blocked=(0.0, 0.0, starboard_blocked, 0.0, 0.0, 0.0),
        hardware_sink_k=hw_default if hardware_sink_k is None else hardware_sink_k,
        mount_temp_k=mount_k,
        mount_g_w_per_k=mount_g_w_per_k,
        tray=None,
        neighbor_blocked=NO_VIEW,
        plane_view=facility_plane_view() if plane_view is None else plane_view,
    )


def on_facility_research_alternative(
    level: Level,
    attitude: Attitude = Attitude.XVV_POS,
    mount_g_w_per_k: float = MOUNT_G_ISOLATED_W_PER_K,
    hardware_level: Level | None = None,
) -> BoundaryCase:
    """Return the research-alternative on-facility boundary (a sensitivity case).

    Inputs: level (Level), LOW = cold, NOM, HIGH = hot, for the blockage and the facility
        temperature; attitude (Attitude); mount_g_w_per_k (float); hardware_level
        (Level | None), level of the hardware temperature, None means ``level``.
    Outputs: BoundaryCase.
    Notes: blockage per direction from ``facility_boundary.md`` for the outboard site 5
    (ram, wake, starboard, port, nadir), with the review's 0.90 nadir high bound; hardware
    temperature -60 / -10 / +50 C; facility node -20 / +15 / +45 C. A different
    ``hardware_level`` gives the cross cases (high blockage with cold hardware, low
    blockage with hot hardware).
    """
    hw = level if hardware_level is None else hardware_level
    return BoundaryCase(
        name=f"on_research_{level.value}_hw{hw.value}_{attitude.value}",
        phase=Phase.ON_FACILITY,
        r_body_to_lvlh=attitude_matrix(attitude),
        blocked=RESEARCH_BLOCKED[level],
        hardware_sink_k=c_to_k(RESEARCH_HARDWARE_C[hw]),
        mount_temp_k=c_to_k(RESEARCH_FACILITY_C[level]),
        mount_g_w_per_k=mount_g_w_per_k,
        tray=None,
        neighbor_blocked=NO_VIEW,
        plane_view=facility_plane_view(),
    )


def off_facility(
    r_body_to_lvlh: FloatArray,
    tray: TrayConfig | None,
    neighbor_blocked: Six = NO_VIEW,
    station_blocked: float = 0.0,
    station_temp_k: float = c_to_k(OFF_FACILITY_STATION_C),
    name: str = "off_facility",
    plane_view: Six | None = None,
) -> BoundaryCase:
    """Return an off-facility (transfer or worksite) boundary.

    Inputs:
        r_body_to_lvlh (FloatArray, (3, 3)): attitude of the tray and payload.
        tray (TrayConfig | None): tray, or None for an adiabatic, free-standing payload.
        neighbor_blocked (Six): blockage by unpowered neighbor carriers per body
            direction (fixed to the tray); exchanges with the tray node. Needs a tray.
        station_blocked (float): blockage by station structure, the same for every
            direction.
        station_temp_k (float): temperature of that station structure (ASSUMED -40 C).
        name (str): label.
        plane_view (Six | None): mount-plane fractions; None means ``tray_plane_view``
            with a tray and no plane without one.
    Outputs: BoundaryCase.
    Notes: there is no owner baseline for this phase; every value here is a study
    assumption. Raises ValueError for neighbors without a tray.
    """
    if tray is None and any(nb > 0.0 for nb in neighbor_blocked):
        raise ValueError("neighbor blockage needs a tray")
    if plane_view is None:
        plane_view = NO_VIEW if tray is None else tray_plane_view(tray)
    sb = station_blocked
    return BoundaryCase(
        name=name,
        phase=Phase.OFF_FACILITY,
        r_body_to_lvlh=np.asarray(r_body_to_lvlh, dtype=np.float64),
        blocked=(sb, sb, sb, sb, sb, sb),
        hardware_sink_k=station_temp_k,
        mount_temp_k=None,
        mount_g_w_per_k=None,
        tray=tray,
        neighbor_blocked=neighbor_blocked,
        plane_view=plane_view,
    )


def mount_label(boundary: BoundaryCase) -> str:
    """Return the label of the mount condition of a boundary.

    Inputs: boundary (BoundaryCase).
    Outputs: str: "adiabatic", "isolated", "needs facility allowance" (on-facility mount
    conductance at or above ``MOUNT_G_ALLOWANCE_VARIANT_W_PER_K``) or "tray".
    """
    if boundary.phase is Phase.OFF_FACILITY:
        return LABEL_ADIABATIC if boundary.tray is None else LABEL_TRAY
    g = boundary.mount_g_w_per_k or 0.0
    if g <= 0.0:
        return LABEL_ADIABATIC
    if g < MOUNT_G_ALLOWANCE_VARIANT_W_PER_K:
        return LABEL_ISOLATED
    return LABEL_ALLOWANCE


@dataclass(slots=True, frozen=True)
class OperatingSchedule:
    """Powered operation over one orbit.

    Inputs:
        imaging_min_per_orbit (float): imaging time, centred on orbit noon and clipped to
            the sunlit arc; ``math.inf`` means the whole sunlit arc.
        jetson_imaging_w (float): Jetson while imaging (GIVEN 25 W tracking).
        jetson_idle_sun_w (float): Jetson idle in sunlight (GIVEN about 10 W).
        jetson_eclipse_w (float): Jetson in eclipse (ASSUMED 10 W; 25 W heater mode).
        motor_imaging_w (float): motor while imaging (GIVEN 10 W).
        motor_idle_w (float): motor while not imaging (GIVEN 0 W holding power).
        vis_camera_w, swir_camera_w (float): cameras, on only while imaging (GIVEN 5 W).
    Notes: the EPS loss is 10 percent of the EPS input (``tcs.payload.eps_loss_w``).
    """

    imaging_min_per_orbit: float = IMAGING_MIN_DEFAULT
    jetson_imaging_w: float = P_JETSON_TRACKING_W
    jetson_idle_sun_w: float = P_JETSON_OTHER_W
    jetson_eclipse_w: float = JETSON_ECLIPSE_DEFAULT_W
    motor_imaging_w: float = P_MOTOR_W
    motor_idle_w: float = MOTOR_IDLE_DEFAULT_W
    vis_camera_w: float = P_VIS_CAMERA_W
    swir_camera_w: float = P_SWIR_CAMERA_W

    def power(self, imaging: bool, sunlit: bool) -> PowerState:
        """Return the power state for one operating condition.

        Inputs: imaging (bool); sunlit (bool).
        Outputs: PowerState, EPS loss included.
        """
        if imaging:
            jet, vis, swir, mot = (
                self.jetson_imaging_w,
                self.vis_camera_w,
                self.swir_camera_w,
                self.motor_imaging_w,
            )
        else:
            jet = self.jetson_idle_sun_w if sunlit else self.jetson_eclipse_w
            vis, swir, mot = 0.0, 0.0, self.motor_idle_w
        return PowerState(jet, vis, swir, mot, eps_loss_w(jet + vis + swir + mot))


def full_operation() -> OperatingSchedule:
    """Return the schedule that images over the whole sunlit arc at full power.

    Outputs: OperatingSchedule with ``imaging_min_per_orbit = inf``.
    """
    return OperatingSchedule(imaging_min_per_orbit=math.inf)


@dataclass(slots=True, frozen=True)
class SurfaceFlux:
    """Environmental flux bookkeeping of one exterior face, opening or tray face.

    Inputs:
        name (str): surface label.
        incident_solar, incident_albedo, incident_ir (FloatArray (T,)): unblocked
            incident flux, W/m^2.
        absorbed_w (FloatArray (T,)): total absorbed in the model through this surface.
        absorbed_solar_w (FloatArray (T,)): part of ``absorbed_w`` from direct sunlight.
    """

    name: str
    incident_solar: FloatArray  # np.ndarray[float64, (T,)]
    incident_albedo: FloatArray  # np.ndarray[float64, (T,)]
    incident_ir: FloatArray  # np.ndarray[float64, (T,)]
    absorbed_w: FloatArray  # np.ndarray[float64, (T,)]
    absorbed_solar_w: FloatArray  # np.ndarray[float64, (T,)]


@dataclass(slots=True, frozen=True)
class CaseModel:
    """A complete, solvable case.

    Inputs:
        name (str): label.
        network (Network): payload nodes plus boundary nodes (space, hardware sink,
            facility) and the tray node when present.
        schedule (LoadSchedule): periodic loads over one orbit (environment plus power).
        steady_loads_w (FloatArray (N,)): orbit-average loads.
        flux_t_s (FloatArray (T,)): times of the environmental samples.
        env_loads_w (FloatArray (T, N)): environmental absorbed load per node.
        sunlit (BoolArray-like FloatArray (T,)): 1 where sunlit.
        surfaces (tuple[SurfaceFlux, ...]): per-surface flux bookkeeping.
        ext_links (Mapping[str, tuple[str, ...]]): radiation link names of each exterior
            face (and tray face): space, sink, then plane and neighbor where present.
        opening_links (Mapping[str, tuple[str, ...]]): links from the cavity out through
            each opening.
        cavity_exchange_links (tuple[str, ...]): cavity links between imaging nodes and
            structure nodes.
        mount_conductor (str | None): conductor to the facility or tray.
        imaging_nodes (tuple[str, ...]): rotating-assembly nodes.
        period_s (float): orbit period.
        payload_nodes (tuple[str, ...]): the payload diffusion nodes.
        plane_node (str | None): node of the mount plane (facility or tray).
        mount_label (str): see ``mount_label``.
        internal_power_w (float): orbit-average internal dissipation.
        phase (Phase): mission phase.
    """

    name: str
    network: Network
    schedule: LoadSchedule
    steady_loads_w: FloatArray  # np.ndarray[float64, (N,)]
    flux_t_s: FloatArray  # np.ndarray[float64, (T,)]
    env_loads_w: FloatArray  # np.ndarray[float64, (T, N)]
    sunlit: FloatArray  # np.ndarray[float64, (T,)]
    surfaces: tuple[SurfaceFlux, ...]
    ext_links: Mapping[str, tuple[str, ...]]
    opening_links: Mapping[str, tuple[str, ...]]
    cavity_exchange_links: tuple[str, ...]
    mount_conductor: str | None
    imaging_nodes: tuple[str, ...]
    period_s: float
    payload_nodes: tuple[str, ...]
    plane_node: str | None
    mount_label: str
    internal_power_w: float
    phase: Phase


def direction_index(normal_body: FloatArray) -> int:
    """Return the ``DIRECTIONS`` index of an axis-aligned body normal.

    Inputs: normal_body (FloatArray (3,)).
    Outputs: int, 0 to 5.
    """
    n = np.asarray(normal_body, dtype=np.float64)  # np.ndarray[float64, (3,)]
    axis = int(np.argmax(np.abs(n)))
    return 2 * axis + (0 if n[axis] > 0.0 else 1)


def view_shares(plane: float, neighbor: float, station: float) -> tuple[float, float, float, float]:
    """Split a face's hemisphere among space, station hardware, the plane and neighbors.

    Inputs: plane, neighbor, station (float), fractions 0 to 1 (see the module notes).
    Outputs: tuple (space, station, plane, neighbor) shares, summing to 1.
    """
    rest = 1.0 - plane
    return (
        rest * (1.0 - neighbor) * (1.0 - station),
        rest * (1.0 - neighbor) * station,
        plane,
        rest * neighbor,
    )


def _check_boundary(boundary: BoundaryCase) -> None:
    """Raise ValueError for an inconsistent boundary.

    Inputs: boundary (BoundaryCase). Outputs: None.
    Notes: every fraction must be in [0, 1]; neighbors need a tray and are off-facility
    only; a plane view needs a facility or a tray.
    """
    for group in (boundary.blocked, boundary.neighbor_blocked, boundary.plane_view):
        for b in group:
            if not 0.0 <= b <= 1.0:
                raise ValueError("view fractions must be between 0 and 1")
    has_tray = boundary.phase is Phase.OFF_FACILITY and boundary.tray is not None
    if any(nb > 0.0 for nb in boundary.neighbor_blocked) and not has_tray:
        raise ValueError("neighbor blockage needs an off-facility tray")
    if any(p > 0.0 for p in boundary.plane_view):
        if boundary.phase is Phase.OFF_FACILITY and not has_tray:
            raise ValueError("a mount-plane view needs a facility or a tray")


def _power_events(
    schedule: OperatingSchedule, period_s: float, ecl_frac: float
) -> tuple[float, float, list[float]]:
    """Return the imaging half window, the eclipse half width and the step times.

    Inputs: schedule (OperatingSchedule); period_s (float); ecl_frac (float).
    Outputs: tuple (imaging half window s, eclipse half width s, sorted step times s in
    [0, period)).
    Notes: an imaging half window that covers the whole sunlit arc of a fully sunlit
    orbit means "always imaging" and has no steps.
    """
    ecl_half = 0.5 * ecl_frac * period_s
    sun_half = 0.5 * period_s - ecl_half
    want = 0.5 * 60.0 * schedule.imaging_min_per_orbit
    img_half = min(want, sun_half)
    if img_half < 2.0 * POWER_STEP_HALF_WIDTH_S:
        img_half = 0.0
    steps: list[float] = []
    always = ecl_frac == 0.0 and img_half >= sun_half
    if img_half > 0.0 and not always:
        steps.extend([img_half, period_s - img_half])
    if ecl_half > 0.0:
        steps.extend([0.5 * period_s - ecl_half, 0.5 * period_s + ecl_half])
    merged: list[float] = []
    for s in sorted(steps):
        if not merged or s - merged[-1] > 2.0 * POWER_STEP_HALF_WIDTH_S:
            merged.append(s)
    return img_half, ecl_half, merged


def _power_at(
    schedule: OperatingSchedule, t_s: float, period_s: float, img_half: float, ecl_half: float
) -> PowerState:
    """Return the power state at one time of the orbit.

    Inputs: schedule (OperatingSchedule); t_s (float), s from orbit noon; period_s;
    img_half, ecl_half (float), from ``_power_events``.
    Outputs: PowerState.
    """
    t = t_s % period_s
    dist_noon = min(t, period_s - t)
    sunlit = abs(t - 0.5 * period_s) >= ecl_half or ecl_half == 0.0
    imaging = sunlit and img_half > 0.0 and dist_noon <= img_half
    return schedule.power(imaging, sunlit)


def _sample_times(
    grid: FloatArray, steps: Sequence[float], period_s: float
) -> tuple[FloatArray, FloatArray]:
    """Merge the flux grid with the two samples of every power step.

    Inputs: grid (FloatArray (T,)), uniform flux times from 0; steps (Sequence[float]);
    period_s (float).
    Outputs: tuple (times (FloatArray (M,)), sorted, from 0, below the period; probe
    times (FloatArray (M,)) at which to evaluate the power, equal to the times except that
    the two samples of a step are probed just outside the step).
    """
    eps = POWER_STEP_HALF_WIDTH_S
    keep = np.ones(grid.size, dtype=np.bool_)  # np.ndarray[bool, (T,)]
    for s in steps:
        d = np.abs(grid - s)  # np.ndarray[float64, (T,)]
        d = np.minimum(d, period_s - d)
        keep &= d > 2.0 * eps
    keep[0] = True
    extra_t: list[float] = []
    extra_p: list[float] = []
    for s in steps:
        extra_t.extend([(s - eps) % period_s, (s + eps) % period_s])
        extra_p.extend([(s - 2.0 * eps) % period_s, (s + 2.0 * eps) % period_s])
    times = np.concatenate([grid[keep], np.array(extra_t, dtype=np.float64)])  # (M,)
    probes = np.concatenate([grid[keep], np.array(extra_p, dtype=np.float64)])  # (M,)
    order = np.argsort(times, kind="stable")  # np.ndarray[int64, (M,)]
    return times[order], probes[order]


def _periodic_interp(
    t_grid: FloatArray, values: FloatArray, t_new: FloatArray, period_s: float
) -> FloatArray:
    """Linearly interpolate periodic samples onto new times.

    Inputs: t_grid (FloatArray (T,)); values (FloatArray (T, N)); t_new (FloatArray (M,));
    period_s (float).
    Outputs: FloatArray (M, N).
    """
    tg = np.append(t_grid, period_s)  # np.ndarray[float64, (T + 1,)]
    vg = np.vstack([values, values[:1]])  # np.ndarray[float64, (T + 1, N)]
    out = np.empty((t_new.size, values.shape[1]), dtype=np.float64)  # (M, N)
    for k in range(values.shape[1]):
        out[:, k] = np.interp(t_new, tg, vg[:, k])
    return out


def _split_links(
    prefix: str,
    node: str,
    factor: float,
    shares: tuple[float, float, float, float],
    plane_node: str | None,
    neighbor_node: str | None,
) -> list[RadLink]:
    """Split one radiating area factor into links to space, sink, plane and neighbors.

    Inputs: prefix (str), link name prefix; node (str), payload node; factor (float),
        ``e A`` or a cavity area factor, m^2; shares (space, station, plane, neighbor);
        plane_node, neighbor_node (str | None), targets, None if absent (share must be 0).
    Outputs: list[RadLink], names ``<prefix>:space``, ``:sink``, ``:plane``, ``:neighbor``.
    """
    sp, st, pl, nb = shares
    out = [
        RadLink(f"{prefix}:space", node, SPACE_NODE, factor * sp),
        RadLink(f"{prefix}:sink", node, SINK_NODE, factor * st),
    ]
    if plane_node is not None:
        out.append(RadLink(f"{prefix}:plane", node, plane_node, factor * pl))
    if neighbor_node is not None:
        out.append(RadLink(f"{prefix}:neighbor", node, neighbor_node, factor * nb))
    return out


@functools.lru_cache(maxsize=FLUX_CACHE_SIZE)
def _face_fluxes_by_key(
    normals_bytes: bytes, n_faces: int, orbit: OrbitCase, n_steps: int
) -> FluxHistory:
    """Return ``face_fluxes`` for normals packed as bytes, cached in memory.

    Inputs: normals_bytes (bytes), C-order float64 (n_faces, 3) array; n_faces (int);
    orbit (OrbitCase); n_steps (int).
    Outputs: FluxHistory. Callers must not modify the returned arrays.
    """
    normals = np.frombuffer(normals_bytes, dtype=np.float64).reshape(n_faces, 3)  # (F, 3)
    return face_fluxes(normals, orbit, n_steps)


def cached_face_fluxes(normals_lvlh: FloatArray, orbit: OrbitCase, n_steps: int) -> FluxHistory:
    """Return the incident flux of ``tcs.env.face_fluxes``, cached per exact input.

    Inputs: normals_lvlh (FloatArray (F, 3)); orbit (OrbitCase); n_steps (int).
    Outputs: FluxHistory, identical to ``face_fluxes(normals_lvlh, orbit, n_steps)``.
    Notes: the key is the exact bytes of the normals plus the orbit and the sample count,
    so a sweep over finishes, corners or conductances at one attitude, beta and
    environment computes the flux once per process. ``FLUX_CACHE_SIZE`` entries are kept.
    The returned arrays are shared between callers and must be treated as read-only.
    """
    arr = np.ascontiguousarray(normals_lvlh, dtype=np.float64)  # np.ndarray[float64, (F, 3)]
    return _face_fluxes_by_key(arr.tobytes(), int(arr.shape[0]), orbit, n_steps)


def _check_unique(net: Network) -> None:
    """Raise ValueError if two conductors or two radiation links share a name.

    Inputs: net (Network). Outputs: None.
    """
    for label, names in (
        ("conductor", [c.name for c in net.conductors]),
        ("radiation link", [r.name for r in net.rad_links]),
    ):
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate {label} names: {dup}")


def build_case(
    model: PayloadModel,
    cfg: DesignConfig,
    corner: Corner,
    boundary: BoundaryCase,
    orbit: OrbitCase,
    schedule: OperatingSchedule | None,
    n_steps: int,
) -> CaseModel:
    """Assemble a complete case from a payload model, a boundary and an orbit.

    Inputs:
        model (PayloadModel): from ``tcs.payload.build_payload`` with the same cfg/corner.
        cfg (DesignConfig): design (finish state for the tray finish).
        corner (Corner): uncertainty corner (tray finish level).
        boundary (BoundaryCase): surroundings.
        orbit (OrbitCase): beta, altitude, environment.
        schedule (OperatingSchedule | None): powered operation, None for unpowered.
        n_steps (int): environmental samples per orbit.
    Outputs: CaseModel.
    Notes: see the module notes for the load and link rules. Raises ValueError for an
    inconsistent boundary (``_check_boundary``), an on-facility case without a mount, or
    duplicate conductor or link names.
    """
    _check_boundary(boundary)
    r = np.asarray(boundary.r_body_to_lvlh, dtype=np.float64)  # np.ndarray[float64, (3, 3)]
    nodes: list[Node] = list(model.nodes)
    conductors: list[Conductor] = list(model.conductors)
    rad: list[RadLink] = []
    nodes.append(Node(SPACE_NODE, 0.0, True, T_SPACE_K))
    nodes.append(Node(SINK_NODE, 0.0, True, boundary.hardware_sink_k))
    mount_name: str | None = None
    plane_node: str | None = None
    neighbor_node: str | None = None
    if boundary.phase is Phase.ON_FACILITY:
        if boundary.mount_temp_k is None or boundary.mount_g_w_per_k is None:
            raise ValueError("on-facility case needs mount_temp_k and mount_g_w_per_k")
        nodes.append(Node(FACILITY_NODE, 0.0, True, boundary.mount_temp_k))
        conductors.append(
            Conductor(
                MOUNT_CONDUCTOR, model.plate_node, FACILITY_NODE, boundary.mount_g_w_per_k, None
            )
        )
        mount_name = MOUNT_CONDUCTOR
        plane_node = FACILITY_NODE
    elif boundary.tray is not None:
        nodes.append(Node(TRAY_NODE, boundary.tray.capacitance_j_per_k, False, c_to_k(0.0)))
        conductors.append(
            Conductor(
                MOUNT_CONDUCTOR, model.plate_node, TRAY_NODE, boundary.tray.g_plate_w_per_k, None
            )
        )
        mount_name = MOUNT_CONDUCTOR
        plane_node = TRAY_NODE
        neighbor_node = TRAY_NODE

    def shares_of(normal: FloatArray) -> tuple[float, float, float, float]:
        """Return the view shares of a payload face or opening with this normal."""
        d = direction_index(normal)
        return view_shares(
            boundary.plane_view[d], boundary.neighbor_blocked[d], boundary.blocked[d]
        )

    # Radiating faces: (name, node, area, normal_body, a, e, shares, payload face)
    faces: list[tuple[str, str, float, FloatArray, float, float, Shares, bool]] = [
        (
            s.name,
            s.node,
            s.area_m2,
            s.normal_body,
            s.optical.absorptance,
            s.optical.emittance,
            shares_of(s.normal_body),
            True,
        )
        for s in model.exterior
    ]
    if boundary.phase is Phase.OFF_FACILITY and boundary.tray is not None:
        tray_opt = optical(get_finish(boundary.tray.finish), cfg.finish_state, corner)
        top = max(boundary.tray.area_m2 - model.plate_area_m2, 0.0)
        for nm, area, nz in (("tray_top", top, 1.0), ("tray_bottom", boundary.tray.area_m2, -1.0)):
            normal = np.array([0.0, 0.0, nz])  # np.ndarray[float64, (3,)]
            b = boundary.blocked[direction_index(normal)]
            faces.append(
                (
                    nm,
                    TRAY_NODE,
                    area,
                    normal,
                    tray_opt.absorptance,
                    tray_opt.emittance,
                    (1.0 - b, b, 0.0, 0.0),
                    False,
                )
            )
    n_face = len(faces)
    normals_body = [f[3] for f in faces] + [o.normal_body for o in model.openings]
    normals_lvlh = np.array([r @ n for n in normals_body], dtype=np.float64)  # (F + O, 3)
    flux = cached_face_fluxes(normals_lvlh, orbit, n_steps)
    names = [n.name for n in nodes]
    idx = {nm: i for i, nm in enumerate(names)}
    t_count = flux.t_s.size
    env = np.zeros((t_count, len(nodes)), dtype=np.float64)  # np.ndarray[float64, (T, N)]
    surfaces: list[SurfaceFlux] = []
    ext_links: dict[str, tuple[str, ...]] = {}
    for k, (nm, node, area, _normal, a, e, shares, payload_face) in enumerate(faces):
        sp = shares[0]
        sol = flux.solar_w_per_m2[:, k]  # np.ndarray[float64, (T,)]
        alb = flux.albedo_w_per_m2[:, k]  # np.ndarray[float64, (T,)]
        ir = flux.earth_ir_w_per_m2[:, k]  # np.ndarray[float64, (T,)]
        absorbed = area * sp * (a * (sol + alb) + e * ir)  # (T,)
        env[:, idx[node]] += absorbed
        surfaces.append(SurfaceFlux(nm, sol, alb, ir, absorbed, area * sp * a * sol))
        links = _split_links(
            f"ext:{nm}",
            node,
            e * area,
            shares,
            plane_node if payload_face else None,
            neighbor_node if payload_face else None,
        )
        rad.extend(links)
        ext_links[nm] = tuple(link.name for link in links)
    opening_names = {o.name for o in model.openings}
    opening_links: dict[str, list[str]] = {o.name: [] for o in model.openings}
    for j, op in enumerate(model.openings):
        k = n_face + j
        sp = shares_of(op.normal_body)[0]
        sol = flux.solar_w_per_m2[:, k]
        alb = flux.albedo_w_per_m2[:, k]
        ir = flux.earth_ir_w_per_m2[:, k]
        p_sol = op.area_m2 * sp * (sol + alb)  # np.ndarray[float64, (T,)]
        p_dir = op.area_m2 * sp * sol  # np.ndarray[float64, (T,)]
        p_ir = op.area_m2 * sp * ir  # np.ndarray[float64, (T,)]
        total = np.zeros(t_count, dtype=np.float64)  # np.ndarray[float64, (T,)]
        for node, frac in op.solar_fractions:
            env[:, idx[node]] += frac * p_sol
            total += frac * p_sol
        for node, frac in op.ir_fractions:
            env[:, idx[node]] += frac * p_ir
            total += frac * p_ir
        surfaces.append(SurfaceFlux(op.name, sol, alb, ir, total, (1.0 - op.solar_escape) * p_dir))
    for link in model.cavity_links:
        a_open = link.node_a in opening_names
        b_open = link.node_b in opening_names
        if a_open and b_open:
            continue
        if not (a_open or b_open):
            rad.append(link)
            continue
        op_name = link.node_a if a_open else link.node_b
        other = link.node_b if a_open else link.node_a
        op = next(o for o in model.openings if o.name == op_name)
        split = _split_links(
            link.name,
            other,
            link.area_factor_m2,
            shares_of(op.normal_body),
            plane_node,
            neighbor_node,
        )
        rad.extend(split)
        opening_links[op_name].extend(s.name for s in split)
    imaging = set(model.imaging_nodes)
    exchange: list[str] = []
    for link in model.cavity_links:
        if link.node_a in opening_names or link.node_b in opening_names:
            continue
        if (link.node_a in imaging) != (link.node_b in imaging):
            exchange.append(link.name)

    period = flux.period_s
    if schedule is None:
        times = flux.t_s.copy()  # np.ndarray[float64, (M,)]
        q = env.copy()  # np.ndarray[float64, (M, N)]
        p_avg = 0.0
    else:
        ecl = eclipse_fraction(orbit.beta_deg, orbit.altitude_m)
        img_half, ecl_half, steps = _power_events(schedule, period, ecl)
        times, probes = _sample_times(flux.t_s, steps, period)
        q = _periodic_interp(flux.t_s, env, times, period)
        p_only = np.zeros_like(q)  # np.ndarray[float64, (M, N)]
        for m, probe in enumerate(probes):
            state = _power_at(schedule, float(probe), period, img_half, ecl_half)
            for node, w in power_by_node(model, state).items():
                p_only[m, idx[node]] += w
        q = q + p_only
        p_avg = float(np.sum(steady_loads(LoadSchedule(t_s=times, q_w=p_only, period_s=period))))
    sched = LoadSchedule(t_s=times, q_w=q, period_s=period)
    net = Network(nodes=tuple(nodes), conductors=tuple(conductors), rad_links=tuple(rad))
    _check_unique(net)
    return CaseModel(
        name=f"{boundary.name}_beta{orbit.beta_deg:g}_{orbit.env.name}",
        network=net,
        schedule=sched,
        steady_loads_w=steady_loads(sched),
        flux_t_s=flux.t_s,
        env_loads_w=env,
        sunlit=flux.sunlit.astype(np.float64),
        surfaces=tuple(surfaces),
        ext_links=MappingProxyType(ext_links),
        opening_links=MappingProxyType({k: tuple(v) for k, v in opening_links.items()}),
        cavity_exchange_links=tuple(exchange),
        mount_conductor=mount_name,
        imaging_nodes=model.imaging_nodes,
        period_s=period,
        payload_nodes=tuple(n.name for n in model.nodes),
        plane_node=plane_node,
        mount_label=mount_label(boundary),
        internal_power_w=p_avg,
        phase=boundary.phase,
    )


# ---------------------------------------------------------------------------------------
# Solving.
# ---------------------------------------------------------------------------------------
def solve_case_steady_branches(case: CaseModel) -> tuple[SteadyResult, ...]:
    """Return every converged, self-consistent steady state of a case.

    Inputs: case (CaseModel).
    Outputs: tuple[SteadyResult, ...]; for a network without switches, the one solution
    (empty if it did not converge); with switches, the branches of
    ``tcs.solve.solve_steady_branches`` in its order.
    """
    if n_switches(case.network) == 0:
        res = solve_steady(case.network, case.steady_loads_w)
        return (res,) if res.converged else ()
    return solve_steady_branches(case.network, case.steady_loads_w)


def solve_case_steady(case: CaseModel) -> SteadyResult:
    """Return one self-consistent steady state of a case.

    Inputs: case (CaseModel).
    Outputs: SteadyResult, converged and self-consistent.
    Notes: when two or more branches exist (a switch inside its hysteresis band), the
    branch whose switch states equal the switches' ``initial_on`` states is returned
    (the hardware starts there and a steady state does not leave it: for the heat pipe
    and the lens switch that is the off / open branch); otherwise the first branch.
    ``solve_case_steady_branches`` gives all of them. Raises RuntimeError if no
    consistent steady state exists (use a transient).
    """
    branches = solve_case_steady_branches(case)
    if not branches:
        raise RuntimeError(f"{case.name}: no converged, self-consistent steady state")
    initial = initial_switch_states(case.network)
    for br in branches:
        if br.switch_on == initial:
            return br
    return branches[0]


@dataclass(slots=True, frozen=True)
class AttitudeExtremes:
    """Coldest and warmest of the 24 axis-aligned attitudes of one configuration.

    Inputs:
        coldest_index (int), warmest_index (int): positions in
            ``tcs.env.axis_aligned_rotations()``.
        coldest_r, warmest_r (FloatArray (3, 3)): the rotations.
        coldest_lens_c (float): lowest steady lens temperature of the coldest attitude.
        warmest_max_c (float): highest steady payload temperature of the warmest attitude.
        coldest_mean_c, warmest_mean_c (float): mean payload temperature of the two.
    """

    coldest_index: int
    coldest_r: FloatArray  # np.ndarray[float64, (3, 3)]
    coldest_lens_c: float
    coldest_mean_c: float
    warmest_index: int
    warmest_r: FloatArray  # np.ndarray[float64, (3, 3)]
    warmest_max_c: float
    warmest_mean_c: float


def axis_aligned_extremes(
    model: PayloadModel,
    cfg: DesignConfig,
    corner: Corner,
    template: BoundaryCase,
    orbit: OrbitCase,
    schedule: OperatingSchedule | None,
    n_steps: int,
) -> AttitudeExtremes:
    """Find the coldest and warmest axis-aligned attitude by steady temperature.

    Inputs: model, cfg, corner (as for ``build_case``); template (BoundaryCase), whose
        attitude is replaced by each of the 24 rotations (body-fixed fractions such as
        tray neighbors move with it); orbit (OrbitCase); schedule
        (OperatingSchedule | None); n_steps (int).
    Outputs: AttitudeExtremes.
    Notes: coldest = lowest orbit-average steady temperature of any lens node (the
    cold-critical items); warmest = highest orbit-average steady temperature of any
    payload node. Each attitude uses ``solve_case_steady``.
    """
    rots = axis_aligned_rotations()
    lens_min: list[float] = []
    node_max: list[float] = []
    means: list[float] = []
    for k in range(rots.shape[0]):
        bnd = replace(template, r_body_to_lvlh=rots[k], name=f"{template.name}_aa{k}")
        case = build_case(model, cfg, corner, bnd, orbit, schedule, n_steps)
        res = solve_case_steady(case)
        net = case.network
        temps = {nm: k_to_c(float(res.temps_k[net.index(nm)])) for nm in case.payload_nodes}
        lens_min.append(min(temps[n] for n in LENS_NODES))
        node_max.append(max(temps.values()))
        means.append(sum(temps.values()) / len(temps))
    i_cold = int(np.argmin(lens_min))
    i_warm = int(np.argmax(node_max))
    return AttitudeExtremes(
        coldest_index=i_cold,
        coldest_r=rots[i_cold].copy(),
        coldest_lens_c=lens_min[i_cold],
        coldest_mean_c=means[i_cold],
        warmest_index=i_warm,
        warmest_r=rots[i_warm].copy(),
        warmest_max_c=node_max[i_warm],
        warmest_mean_c=means[i_warm],
    )


# ---------------------------------------------------------------------------------------
# Reporting.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class SummaryRow:
    """Temperature summary of one node.

    Inputs:
        node (str).
        min_c, max_c, mean_c (float): over the cycle (time-weighted mean), or the steady
            value for all three.
        margin_survival_k, margin_turn_on_k (float | None): ``T_min - limit``; negative
            means below the limit. None where no limit applies.
        margin_hot_k (float | None): ``limit - T_max``; negative means above the limit.
        guideline_cold_k, guideline_hot_k (float): margins to the GIVEN Aegis guideline
            -46 C / +55 C, same signs.
    Notes: raw margins; no model uncertainty margin is added (GIVEN).
    """

    node: str
    min_c: float
    max_c: float
    mean_c: float
    margin_survival_k: float | None
    margin_turn_on_k: float | None
    margin_hot_k: float | None
    guideline_cold_k: float
    guideline_hot_k: float


@dataclass(slots=True, frozen=True)
class FacilityHeat:
    """Heat from the payload into its mount (facility or tray), conduction plus radiation.

    Inputs:
        target (str): "facility", "tray" or "none".
        mount_label (str): see ``mount_label``.
        conducted_mean_w (float): through the mount conductor, time mean.
        total_mean_w, total_max_w, total_min_w (float): conduction plus radiation to the
            mount plane and the neighbors, positive into the mount.
        allowance_w (float): ``FACILITY_ALLOWANCE_W`` (on-facility), else 0.
        above_allowance (bool): on-facility and ``|conducted_mean_w|`` above the
            allowance. The flag reads the interface conduction (the facility "heat sink"
            path); radiation to the carrier plane is in the totals only.
    """

    target: str
    mount_label: str
    conducted_mean_w: float
    total_mean_w: float
    total_max_w: float
    total_min_w: float
    allowance_w: float
    above_allowance: bool


@dataclass(slots=True, frozen=True)
class CaseSummary:
    """Summary of one solved case.

    Inputs: name (str); rows (tuple[SummaryRow, ...]), payload nodes in network order;
    facility (FacilityHeat).
    """

    name: str
    rows: tuple[SummaryRow, ...]
    facility: FacilityHeat


def _require_consistent(result: SteadyResult | TransientResult) -> None:
    """Raise ValueError for a steady result that is not converged and self-consistent.

    Inputs: result (SteadyResult | TransientResult). Outputs: None.
    """
    if isinstance(result, SteadyResult) and not (result.converged and result.self_consistent):
        raise ValueError(
            "steady result is not converged and self-consistent; use solve_case_steady"
        )


def _temps_table(
    result: SteadyResult | TransientResult,
) -> tuple[FloatArray, FloatArray, list[tuple[bool, ...]]]:
    """Return temperatures as a (T, N) table with the matching times and switch states.

    Inputs: result (SteadyResult | TransientResult).
    Outputs: tuple (times (FloatArray (T,)), temps (FloatArray (T, N)), switch states per
    row); a steady result gives one row at t = 0.
    """
    if isinstance(result, SteadyResult):
        return np.zeros(1), result.temps_k[None, :], [result.switch_on]
    states = [tuple(bool(s) for s in row) for row in result.switch_on]
    return result.t_s, result.temps_k, states


def _time_mean(t: FloatArray, y: FloatArray) -> FloatArray:
    """Return the trapezoid time-average over the rows of a table.

    Inputs: t (FloatArray (T,)); y (FloatArray (T, K)).
    Outputs: FloatArray (K,); the single row when T = 1.
    """
    if t.size < 2:
        row: FloatArray = y[0].copy()
        return row
    dt = np.diff(t)  # np.ndarray[float64, (T - 1,)]
    area = np.sum(0.5 * (y[1:] + y[:-1]) * dt[:, None], axis=0)  # (K,)
    mean: FloatArray = area / float(t[-1] - t[0])
    return mean


def _flow_into(
    net: Network, temps: FloatArray, switch_on: Sequence[bool], target: str, sources: set[str]
) -> tuple[float, float]:
    """Return the net heat from a set of nodes into one target node.

    Inputs: net (Network); temps (FloatArray (N,)); switch_on (Sequence[bool]); target
        (str); sources (set[str]).
    Outputs: tuple (conducted W, total W) over links between the sources and the target.
    """
    q_c = conductor_flows(net, temps, switch_on)  # np.ndarray[float64, (L,)]
    q_r = radiation_flows(net, temps)  # np.ndarray[float64, (R,)]
    cond = 0.0
    for c, q in zip(net.conductors, q_c, strict=True):
        if c.node_b == target and c.node_a in sources:
            cond += float(q)
        elif c.node_a == target and c.node_b in sources:
            cond -= float(q)
    rad = 0.0
    for link, q in zip(net.rad_links, q_r, strict=True):
        if link.node_b == target and link.node_a in sources:
            rad += float(q)
        elif link.node_a == target and link.node_b in sources:
            rad -= float(q)
    return cond, cond + rad


def facility_heat(case: CaseModel, result: SteadyResult | TransientResult) -> FacilityHeat:
    """Return the heat from the payload into its mount for a solved case.

    Inputs: case (CaseModel); result (SteadyResult | TransientResult).
    Outputs: FacilityHeat (time means and extremes over a transient).
    """
    if case.plane_node is None and case.mount_conductor is None:
        return FacilityHeat("none", case.mount_label, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    target = FACILITY_NODE if case.phase is Phase.ON_FACILITY else TRAY_NODE
    t, temps, states = _temps_table(result)
    sources = set(case.payload_nodes)
    flows = np.array(
        [_flow_into(case.network, temps[i], states[i], target, sources) for i in range(t.size)]
    )  # np.ndarray[float64, (T, 2)]
    mean = _time_mean(t, flows)
    on = case.phase is Phase.ON_FACILITY
    allowance = FACILITY_ALLOWANCE_W if on else 0.0
    return FacilityHeat(
        target=target,
        mount_label=case.mount_label,
        conducted_mean_w=float(mean[0]),
        total_mean_w=float(mean[1]),
        total_max_w=float(np.max(flows[:, 1])),
        total_min_w=float(np.min(flows[:, 1])),
        allowance_w=allowance,
        above_allowance=on and abs(float(mean[0])) > allowance,
    )


def summarize(case: CaseModel, result: SteadyResult | TransientResult) -> CaseSummary:
    """Summarize every payload node of a solved case and the heat into the mount.

    Inputs: case (CaseModel); result (SteadyResult | TransientResult).
    Outputs: CaseSummary; rows in network order (boundary and tray nodes skipped).
    Notes: raises ValueError for a steady result that is not converged and
    self-consistent.
    """
    _require_consistent(result)
    t, temps, _ = _temps_table(result)
    mean = _time_mean(t, temps)
    payload = set(case.payload_nodes)
    rows: list[SummaryRow] = []
    for i, node in enumerate(case.network.nodes):
        if node.name not in payload:
            continue
        t_min = float(np.min(temps[:, i]))
        t_max = float(np.max(temps[:, i]))
        lim = LIMITS.get(node.name)
        surv = None if lim is None or lim.cold_survival_k is None else t_min - lim.cold_survival_k
        turn = None if lim is None or lim.min_turn_on_k is None else t_min - lim.min_turn_on_k
        hot = None if lim is None or lim.hot_operating_k is None else lim.hot_operating_k - t_max
        rows.append(
            SummaryRow(
                node.name,
                k_to_c(t_min),
                k_to_c(t_max),
                k_to_c(float(mean[i])),
                surv,
                turn,
                hot,
                k_to_c(t_min) - GUIDELINE_MIN_C,
                GUIDELINE_MAX_C - k_to_c(t_max),
            )
        )
    return CaseSummary(case.name, tuple(rows), facility_heat(case, result))


def heat_flows(case: CaseModel, temps_k: FloatArray, switch_on: Sequence[bool]) -> dict[str, float]:
    """Return the named heat flows of a case at one temperature state.

    Inputs: case (CaseModel); temps_k (FloatArray (N,)); switch_on (Sequence[bool]).
    Outputs: dict[str, float], W:
        ``cond:<name>`` every conductor, positive from node a to node b (the mount
            conductor is positive from the plate into the facility or tray);
        ``ext:<face>`` net radiation from each exterior or tray face to space, sink,
            mount plane and neighbors;
        ``open:<opening>`` net radiation from the cavity out through each opening;
        ``cavity:imaging_to_structure`` net cavity radiation from the imaging nodes to the
            structure;
        ``imaging:to_openings`` net radiation from the imaging nodes out of the openings;
        ``mount`` conduction from the plate into the facility or tray (0 if adiabatic);
        ``facility_total`` heat from the payload into the facility node, conduction plus
            radiation (0 off-facility); ``tray_total`` the same for the tray node.
    Notes: with a tray, ``mount`` and ``tray_total`` are internal flows; do not add them
    to ``ext`` and ``open`` for an energy balance.
    """
    net = case.network
    temps = np.asarray(temps_k, dtype=np.float64)  # np.ndarray[float64, (N,)]
    q_c = conductor_flows(net, temps, switch_on)  # np.ndarray[float64, (L,)]
    q_r = radiation_flows(net, temps)  # np.ndarray[float64, (R,)]
    out: dict[str, float] = {
        f"cond:{c.name}": float(q) for c, q in zip(net.conductors, q_c, strict=True)
    }
    by_name = {link.name: float(q) for link, q in zip(net.rad_links, q_r, strict=True)}
    for face, links in case.ext_links.items():
        out[f"ext:{face}"] = sum(by_name[nm] for nm in links)
    imaging = set(case.imaging_nodes)
    to_open = 0.0
    for op, links in case.opening_links.items():
        out[f"open:{op}"] = sum(by_name[nm] for nm in links)
        to_open += sum(
            by_name[link.name]
            for link in net.rad_links
            if link.name in links and link.node_a in imaging
        )
    out["imaging:to_openings"] = to_open
    exch = 0.0
    for link in net.rad_links:
        if link.name in case.cavity_exchange_links:
            q = by_name[link.name]
            exch += q if link.node_a in imaging else -q
    out["cavity:imaging_to_structure"] = exch
    out["mount"] = out.get(f"cond:{case.mount_conductor}", 0.0) if case.mount_conductor else 0.0
    sources = set(case.payload_nodes)
    on = case.phase is Phase.ON_FACILITY
    out["facility_total"] = (
        _flow_into(net, temps, switch_on, FACILITY_NODE, sources)[1] if on else 0.0
    )
    has_tray = case.plane_node == TRAY_NODE
    out["tray_total"] = (
        _flow_into(net, temps, switch_on, TRAY_NODE, sources)[1] if has_tray else 0.0
    )
    return out


@dataclass(slots=True, frozen=True)
class EnergyBalance:
    """Energy balance of a solved case (time-averaged for a transient).

    Inputs:
        load_w (float): environmental absorbed plus internal power into diffusion nodes.
        rejected_w (float): net heat into boundary nodes (space, sink, facility).
        stored_w (float): rate of change of stored heat (0 for a steady state).
        imbalance_w (float): ``load - rejected - stored``.
        relative (float): ``|imbalance| / max(load, rejected, 1e-12)``.
    """

    load_w: float
    rejected_w: float
    stored_w: float
    imbalance_w: float
    relative: float


def _boundary_inflow(net: Network, temps: FloatArray, switch_on: Sequence[bool]) -> float:
    """Return the net heat flow into all boundary nodes at one state.

    Inputs: net (Network); temps (FloatArray (N,)); switch_on (Sequence[bool]).
    Outputs: float, W.
    """
    bnd = {n.name for n in net.nodes if n.boundary}
    q_c = conductor_flows(net, temps, switch_on)
    q_r = radiation_flows(net, temps)
    total = 0.0
    for c, q in zip(net.conductors, q_c, strict=True):
        total += (float(q) if c.node_b in bnd else 0.0) - (float(q) if c.node_a in bnd else 0.0)
    for link, q in zip(net.rad_links, q_r, strict=True):
        total += (float(q) if link.node_b in bnd else 0.0) - (
            float(q) if link.node_a in bnd else 0.0
        )
    return total


def energy_check(case: CaseModel, result: SteadyResult | TransientResult) -> EnergyBalance:
    """Check the energy balance of a solved case.

    Inputs: case (CaseModel); result (SteadyResult, solved with
        ``case.steady_loads_w``, or TransientResult over one or more periods).
    Outputs: EnergyBalance.
    Notes: for a transient, loads and boundary flows are time-averaged with the
    trapezoid rule over the output grid and the stored term is
    ``sum C (T_end - T_start) / duration``. Raises ValueError for a steady result that
    is not converged and self-consistent.
    """
    _require_consistent(result)
    net = case.network
    free = np.array([not n.boundary for n in net.nodes])  # np.ndarray[bool, (N,)]
    if isinstance(result, SteadyResult):
        load = float(np.sum(case.steady_loads_w[free]))
        rej = _boundary_inflow(net, result.temps_k, result.switch_on)
        stored = 0.0
    else:
        t = result.t_s
        loads = loads_at_times(case.schedule, t)  # np.ndarray[float64, (T, N)]
        load_t = np.sum(loads[:, free], axis=1)  # np.ndarray[float64, (T,)]
        rej_t = np.array(
            [
                _boundary_inflow(
                    net, result.temps_k[i], tuple(bool(s) for s in result.switch_on[i])
                )
                for i in range(t.size)
            ]
        )  # np.ndarray[float64, (T,)]
        load = float(_time_mean(t, load_t[:, None])[0])
        rej = float(_time_mean(t, rej_t[:, None])[0])
        cap = np.array([n.capacitance_j_per_k for n in net.nodes])  # np.ndarray[float64, (N,)]
        d_t = result.temps_k[-1] - result.temps_k[0]  # np.ndarray[float64, (N,)]
        stored = float(np.sum(cap[free] * d_t[free])) / float(t[-1] - t[0])
    imb = load - rej - stored
    return EnergyBalance(load, rej, stored, imb, abs(imb) / max(abs(load), abs(rej), 1e-12))
