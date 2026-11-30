"""Decision study layer: named designs, named cases, screening, matrix, maps, survey, transients.

Every public study function is pure apart from the optional process pool it is given: it
builds cases with ``tcs.payload`` and ``tcs.boundaries``, solves them with ``tcs.solve`` and
returns lists of row data classes. ``run_study.py`` is the only place that writes files.

Non-obvious points:
- Named cases. B-HOT: on-facility owner baseline, hot environment (``ENV_HOT``), AGED
  finishes, facility node 30 C, station hardware +50 C, starboard 75 percent blocked,
  imaging pose, the design's hot (imaging) schedule. C-COLD: on-facility owner baseline,
  cold environment, NEW finishes, facility node 0 C, hardware -50 C, imaging pose (the
  aperture is open on-facility), the design's cold schedule (cameras and motor off, Jetson
  on; 10 W in the baseline). A-OFF: off-facility, stowed, unpowered, NEW finishes,
  adiabatic mount (no tray) unless a study says otherwise, station structure at -40 C with
  no blockage; cold environment for the cold side, hot environment for the warm side.
  ON-UNPOWERED: on-facility boundary, stowed, unpowered (installed, not yet switched on).
  The research-alternative boundary appears only as a screening sensitivity.
- Operating schedule: the swept variable is the imaging time in minutes per orbit,
  centred on orbit noon and clipped to the sunlit arc by ``tcs.boundaries`` (imaging
  never runs in eclipse). The baseline is ``BASELINE_IMAGING_MIN``, half the orbit
  period (46.4 min of 92.8 min at 410 km); ``UTILIZATION_DEFINITION`` states this and is
  copied into the result README and summary. ``math.inf`` means the whole sunlit arc.
- Limits. Hot side (B-HOT, A-OFF warm, ON-UNPOWERED hot): the GIVEN hot operating limit,
  margin ``limit - T_max``. Cold side: cold survival and minimum turn-on, margin
  ``T_min - limit``. Positive margin means inside the limit. No margin is applied (GIVEN).
  Lens temperatures are always reported as temperatures so any later limit can be applied.
- Powered cases in the matrix and the maps are cyclic transients (``solve_cyclic``);
  screening, worst-point searches and the off-facility survey use the steady state of the
  orbit-average loads. Every result row carries ``converged``; failures are kept as rows
  with NaN temperatures, never dropped.
- Worst-point searches scan the grid and return a grid member: B-HOT the beta with the
  smallest hot margin, C-COLD the beta with the smallest cold survival margin, A-OFF the
  attitude and beta with the coldest lens (cold) or the smallest hot margin (warm).
- ``Settings.quick`` selects a tiny version of every study for tests; it never goes below
  180 flux samples per orbit.
- Parallel loops take an optional ``concurrent.futures.Executor``; with None they run in
  the calling process. Every task function is module level so that it pickles under the
  Windows spawn start method.
"""

import enum
import math
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace

import numpy as np

from .boundaries import (
    RESEARCH_BLOCKED,
    BoundaryCase,
    CaseModel,
    CaseSummary,
    OperatingSchedule,
    TrayConfig,
    build_case,
    default_tray,
    facility_heat,
    heat_flows,
    off_facility,
    on_facility_baseline,
    on_facility_research_alternative,
    solve_case_steady,
    summarize,
)
from .env import (
    DEFAULT_ALTITUDE_M,
    ENV_COLD,
    ENV_HOT,
    ENV_SETS,
    attitude_matrix,
    axis_aligned_rotations,
    eclipse_fraction,
    orbit_period_s,
    random_rotations,
)
from .finishes import FINISHES, fixed_finish_name, get_finish
from .payload import (
    LENS_NODES,
    LIMITS,
    N_STATOR,
    N_SWIR_CAM,
    N_VIS_CAM,
    PLATE_EXPOSED_MAX_M2,
    DesignConfig,
    PadContact,
    Pose,
    build_payload,
    compute_cavity_view_factors,
    prime_cavity_view_factors,
)
from .solve import solve_cyclic, solve_transient
from .types import (
    CORNER_COLD,
    CORNER_HOT,
    CORNER_NOMINAL,
    Attitude,
    Corner,
    FinishState,
    FloatArray,
    Level,
    OrbitCase,
    SteadyResult,
    TransientResult,
    ViewFactors,
    c_to_k,
    k_to_c,
)

BETA_GRID: tuple[float, ...] = (
    -75.0,
    -65.0,
    -60.0,
    -45.0,
    -30.0,
    -15.0,
    0.0,
    15.0,
    30.0,
    45.0,
    60.0,
    65.0,
    75.0,
)  # GIVEN study grid; 70 deg is never used (INPUTS 8A.2)
OFF_BETAS: tuple[float, ...] = (-75.0, -45.0, 0.0, 45.0, 75.0)  # off-facility beta subset
HISTORY_BETAS: tuple[float, ...] = (-75.0, -60.0, 0.0, 60.0, 75.0)
ALL_CORNERS: tuple[Corner, ...] = (CORNER_COLD, CORNER_NOMINAL, CORNER_HOT)
PERIOD_S: float = orbit_period_s(DEFAULT_ALTITUDE_M)  # DERIVED 5566 s
PERIOD_MIN: float = PERIOD_S / 60.0  # DERIVED 92.8 min
UTILIZATION_BASELINE: float = 0.5  # GIVEN owner plan "about 50 percent" (meaning OPEN)
BASELINE_IMAGING_MIN: float = UTILIZATION_BASELINE * PERIOD_MIN  # DERIVED 46.4 min
IMAGING_MIN_QUARTER: float = 0.25 * PERIOD_MIN  # DERIVED 23.2 min
IMAGING_MIN_SWEEP: tuple[float, ...] = (
    0.0,
    15.0,
    IMAGING_MIN_QUARTER,
    30.0,
    BASELINE_IMAGING_MIN,
    60.0,
    math.inf,
)  # imaging minutes per orbit of the screening and map (i)
UTILIZATION_DEFINITION: str = (
    "Utilization is carried as imaging minutes per orbit, centred on orbit noon and "
    "clipped to the sunlit arc (no imaging in eclipse). The baseline '50 percent "
    "utilization' is read as half the orbit period: 46.4 min of the 92.8 min orbit at "
    "410 km (tcs.studies.BASELINE_IMAGING_MIN). The owner has not confirmed this "
    "reading; change tcs.studies.UTILIZATION_BASELINE (one place) to change it. inf "
    "means imaging over the whole sunlit arc."
)
COOLDOWN_START_C: float = 20.0  # ASSUMED payload temperature when it leaves the airlock
COOLDOWN_THRESHOLDS_C: tuple[float, ...] = (-20.0, -30.0, -40.0, -50.0)
SURVEY_COLD_THRESHOLDS_C: tuple[float, ...] = (-20.0, -30.0, -40.0, -50.0, -60.0)
SURVEY_HOT_THRESHOLD_C: float = 60.0  # GIVEN lens hot operating limit
POWER_ON_JETSON_W: float = 25.0  # GIVEN Jetson heater level
POWER_ON_LENS_C: float = -20.0  # GIVEN lens and motor turn-on
POWER_ON_MOTOR_C: float = -20.0  # GIVEN
POWER_ON_VIS_CAMERA_C: float = -5.0  # GIVEN visible camera turn-on
COLD_TAIL_FRACTION: float = 0.10  # share of the ensemble called the cold tail
HISTORY_POINTS: int = 186  # largest number of samples kept per orbit history
SEED_RANDOM_ATTITUDES: int = 20261125

CASE_B_HOT = "B-HOT"
CASE_C_COLD = "C-COLD"
CASE_A_OFF = "A-OFF"
CASE_A_OFF_WARM = "A-OFF-WARM"
CASE_ON_UNPOWERED_COLD = "ON-UNPOWERED-COLD"
CASE_ON_UNPOWERED_HOT = "ON-UNPOWERED-HOT"

LIMIT_HOT = "hot_operating"
LIMIT_SURVIVAL = "cold_survival"
LIMIT_TURN_ON = "min_turn_on"
LIMIT_NONE = "none"

FINISH_FIELDS: tuple[str, ...] = (
    "port_kickplate_finish",
    "starboard_kickplate_finish",
    "backstop_finish",
    "edge_finish",
    "cover_finish",
    "plate_finish",
    "cavity_finish",
    "assembly_finish",
    "jetson_outer_finish",
    "motor_outer_finish",
)
KICKPLATE_FINISHES: tuple[str, ...] = (
    "az93",
    "silver_teflon_10mil",
    "silver_teflon_5mil",
    "clear_anodize",
    "black_anodize",
)

FACE_LABELS: tuple[str, ...] = (
    "+x_cover",
    "-x_backstop",
    "+y_starboard",
    "-y_port",
    "+z_aperture",
    "-z_plate",
)


class Side(enum.Enum):
    """Which limits a case is judged against."""

    HOT = "HOT"
    COLD = "COLD"


@dataclass(slots=True, frozen=True)
class Settings:
    """Numerical settings and grid sizes of one study run.

    Inputs:
        n_steps (int): environmental flux samples per orbit (never below 180).
        dt_s (float): largest cyclic integration step, s.
        tol_k (float): cyclic repeat tolerance on the estimated distance to the periodic
            state, K.
        max_orbits (int): cyclic orbit limit for powered cases.
        max_orbits_unpowered (int): cyclic orbit limit for unpowered cases (slow nodes).
        transient_dt_s (float): largest step of the long transients, s.
        cooldown_h (float): length of the off-facility cooldown transients, h.
        power_on_h (float): length of the first power-on transients, h.
        betas (tuple[float, ...]): on-facility beta grid, deg.
        off_betas (tuple[float, ...]): off-facility beta subset, deg.
        history_betas (tuple[float, ...]): betas of the orbit histories, deg.
        corners (tuple[Corner, ...]): uncertainty corners of the matrix.
        n_random (int): random attitudes of the off-facility survey.
        quick (bool): True for the tiny test version of every study.
    """

    n_steps: int = 360
    dt_s: float = 30.0
    tol_k: float = 0.02
    max_orbits: int = 150
    max_orbits_unpowered: int = 400
    transient_dt_s: float = 60.0
    cooldown_h: float = 72.0
    power_on_h: float = 24.0
    betas: tuple[float, ...] = BETA_GRID
    off_betas: tuple[float, ...] = OFF_BETAS
    history_betas: tuple[float, ...] = HISTORY_BETAS
    corners: tuple[Corner, ...] = ALL_CORNERS
    n_random: int = 200
    quick: bool = False


def full_settings() -> Settings:
    """Return the settings of the full study run.

    Outputs: Settings (360 samples per orbit, 30 s steps, 0.02 K cyclic tolerance).
    """
    return Settings()


def quick_settings() -> Settings:
    """Return the settings of the tiny test run.

    Outputs: Settings with 180 samples per orbit, coarse steps, three betas, the nominal
    corner only, four random attitudes and short transients.
    """
    return Settings(
        n_steps=180,
        dt_s=60.0,
        tol_k=0.1,
        max_orbits=40,
        max_orbits_unpowered=60,
        transient_dt_s=120.0,
        cooldown_h=6.0,
        power_on_h=6.0,
        betas=(-75.0, 0.0, 75.0),
        off_betas=(-75.0, 75.0),
        history_betas=(0.0,),
        corners=(CORNER_NOMINAL,),
        n_random=4,
        quick=True,
    )


def hot_schedule(imaging_min: float = BASELINE_IMAGING_MIN) -> OperatingSchedule:
    """Return the imaging schedule of the hot case.

    Inputs: imaging_min (float), imaging minutes per orbit, centred on orbit noon
    (``math.inf`` for the whole sunlit arc).
    Outputs: OperatingSchedule: GIVEN powers (Jetson 25 W imaging, 10 W otherwise, cameras
    5 W each and motor 10 W while imaging), motor 0 W while holding (GIVEN).
    """
    return OperatingSchedule(imaging_min_per_orbit=imaging_min)


def cold_schedule(
    jetson_w: float = 10.0, jetson_eclipse_w: float | None = None
) -> OperatingSchedule:
    """Return the idle schedule of the cold case.

    Inputs: jetson_w (float), Jetson power in sunlight (GIVEN about 10 W other tasks);
    jetson_eclipse_w (float | None), Jetson power in eclipse, None means ``jetson_w``.
    Outputs: OperatingSchedule with no imaging (cameras and motor off).
    """
    ecl = jetson_w if jetson_eclipse_w is None else jetson_eclipse_w
    return OperatingSchedule(
        imaging_min_per_orbit=0.0, jetson_idle_sun_w=jetson_w, jetson_eclipse_w=ecl
    )


@dataclass(slots=True, frozen=True)
class NamedDesign:
    """One entry of the design registry.

    Inputs:
        name (str): registry key, used in every table.
        description (str): what the design changes against the baseline.
        cfg (DesignConfig): payload design; pose and finish state are set per case.
        hot_schedule (OperatingSchedule): schedule of B-HOT.
        cold_schedule (OperatingSchedule): schedule of C-COLD.
        mount_g_w_per_k (float): plate-to-facility conductance on-facility.
    """

    name: str
    description: str
    cfg: DesignConfig
    hot_schedule: OperatingSchedule
    cold_schedule: OperatingSchedule
    mount_g_w_per_k: float


BASELINE_MOUNT_G_W_PER_K: float = 0.05  # ASSUMED isolated mount (tcs.boundaries default)

BASELINE = NamedDesign(
    name="BASELINE",
    description=(
        "AZ-93 on both kickplates, backstop and edges; default finishes elsewhere; camera "
        "strap 0.2 W/K rating; no exposed plate; isolated mount 0.05 W/K; 50 percent "
        "utilization (46.4 imaging min per orbit); Jetson 10 W idle"
    ),
    cfg=DesignConfig(),
    hot_schedule=hot_schedule(BASELINE_IMAGING_MIN),
    cold_schedule=cold_schedule(),
    mount_g_w_per_k=BASELINE_MOUNT_G_W_PER_K,
)


def _variant(name: str, description: str, cfg: DesignConfig) -> NamedDesign:
    """Return a design that differs from the baseline only in its configuration.

    Inputs: name, description (str); cfg (DesignConfig). Outputs: NamedDesign.
    """
    return replace(BASELINE, name=name, description=description, cfg=cfg)


def _best_cfg() -> DesignConfig:
    """Return the configuration of the best passive combination.

    Outputs: DesignConfig: silver Teflon 10 mil on both kickplates and on the Jetson outer
    face, polished aluminum cavity (low emittance), 0.04 m^2 exposed plate in AZ-93,
    camera strap 0.5 W/K end to end.
    Notes: chosen from the S1 screening and a cyclic check of candidate combinations:
    each part lowers the B-HOT visible camera without a large loss in C-COLD; the heat
    pipe was left out because the screening shows no effect on any limited node.
    """
    return replace(
        DesignConfig(),
        port_kickplate_finish="silver_teflon_10mil",
        starboard_kickplate_finish="silver_teflon_10mil",
        jetson_outer_finish="silver_teflon_10mil",
        cavity_finish="polished_al",
        plate_exposed_area_m2=0.04,
        camera_strap_g_w_per_k=0.5,
    )


def _search_cfg(
    port: str,
    stbd: str,
    jetson: str,
    cavity: str,
    cover: str,
    plate_m2: float,
    strap: float | None,
) -> DesignConfig:
    """Return the configuration of an S6 search winner.

    Inputs: port, stbd (str), kickplate finishes; jetson (str), finish over the Jetson;
    cavity, cover (str), finishes; plate_m2 (float), exposed plate area; strap
    (float | None), camera strap end to end, W/K, None for the as-built rated strap.
    Outputs: DesignConfig with the black assembly, no heat pipe and baseline values
    elsewhere (the levers every winner of the search shares).
    """
    return replace(
        DesignConfig(),
        port_kickplate_finish=port,
        starboard_kickplate_finish=stbd,
        jetson_outer_finish=jetson,
        cavity_finish=cavity,
        assembly_finish="black_anodize",
        cover_finish=cover,
        plate_exposed_area_m2=plate_m2,
        camera_strap_g_w_per_k=strap,
        heat_pipe=False,
    )


def design_registry() -> tuple[NamedDesign, ...]:
    """Return every named design of the decision matrix, baseline first.

    Outputs: tuple[NamedDesign, ...].
    Notes: each lever appears alone against the baseline; ``BEST`` combines the passive
    levers that the screening found helpful in the hot case without a large loss in the
    cold cases (see ``_best_cfg``) and uses the Jetson as a 25 W eclipse heater in C-COLD;
    ``BEST_IMG23`` is the same at 23.2 imaging minutes per orbit (a quarter period).
    ``BEST_HOT``, ``BEST_MIN_PLATE``, ``BEST_BALANCED``, ``BEST_STRAP_ASBUILT``,
    ``BEST_COATINGS_ONLY`` and ``BEST_STRAP_0P5`` are the winners of the S6 design search
    (``tcs.design_search``) with the baseline schedules and isolated mount.
    """
    base = BASELINE.cfg
    return (
        BASELINE,
        _variant(
            "ST10",
            "silver Teflon 10 mil on both kickplates",
            replace(
                base,
                port_kickplate_finish="silver_teflon_10mil",
                starboard_kickplate_finish="silver_teflon_10mil",
            ),
        ),
        _variant(
            "ST5",
            "silver Teflon 5 mil on both kickplates",
            replace(
                base,
                port_kickplate_finish="silver_teflon_5mil",
                starboard_kickplate_finish="silver_teflon_5mil",
            ),
        ),
        _variant(
            "CLEAR_ANODIZE",
            "clear sulfuric anodize on both kickplates (wide band)",
            replace(
                base,
                port_kickplate_finish="clear_anodize",
                starboard_kickplate_finish="clear_anodize",
            ),
        ),
        _variant(
            "BLACK_ANODIZE_REF",
            "black anodize on both kickplates (reference)",
            replace(
                base,
                port_kickplate_finish="black_anodize",
                starboard_kickplate_finish="black_anodize",
            ),
        ),
        _variant(
            "MIXED_PORT_ST10",
            "silver Teflon 10 mil on the port (Jetson) kickplate, AZ-93 on starboard",
            replace(base, port_kickplate_finish="silver_teflon_10mil"),
        ),
        _variant(
            "PLATE_0P04",
            "0.04 m^2 exposed plate (AZ-93)",
            replace(base, plate_exposed_area_m2=0.04),
        ),
        _variant(
            "PLATE_FULL",
            "whole carrier plate exposed, about 0.078 m^2 (AZ-93)",
            replace(base, plate_exposed_area_m2=PLATE_EXPOSED_MAX_M2),
        ),
        _variant(
            "STRAP_0P5",
            "camera strap 0.5 W/K end to end",
            replace(base, camera_strap_g_w_per_k=0.5),
        ),
        _variant(
            "HEAT_PIPE",
            "copper-water heat pipe in place of the Jetson strap",
            replace(base, heat_pipe=True),
        ),
        _variant(
            "LOW_E_CAVITY",
            "polished aluminum on the cavity inner faces (low emittance, versus black)",
            replace(base, cavity_finish="polished_al"),
        ),
        _variant(
            "LOW_E_ASSEMBLY",
            "chromate conversion coat on the imaging assembly (low emittance, versus black)",
            replace(base, assembly_finish="chromate"),
        ),
        _variant(
            "JETSON_FACE_ST10",
            "silver Teflon 10 mil on the Jetson outer face (instead of black anodize)",
            replace(base, jetson_outer_finish="silver_teflon_10mil"),
        ),
        _variant(
            "LOW_E_NONRADIATOR",
            "polished aluminum on the cover and the plate edges (low emittance)",
            replace(base, cover_finish="polished_al", edge_finish="polished_al"),
        ),
        replace(
            BASELINE,
            name="IMG23",
            description="23.2 imaging minutes per orbit (a quarter of the period)",
            hot_schedule=hot_schedule(IMAGING_MIN_QUARTER),
        ),
        replace(
            BASELINE,
            name="MOUNT_1W",
            description="plate-to-facility 1 W/K (needs a facility allowance)",
            mount_g_w_per_k=1.0,
        ),
        replace(
            BASELINE,
            name="JETSON_HEATER",
            description="Jetson at 25 W in eclipse in the cold case",
            cold_schedule=cold_schedule(10.0, 25.0),
        ),
        NamedDesign(
            name="BEST",
            description=(
                "silver Teflon 10 mil kickplates and Jetson face, polished aluminum cavity, "
                "0.04 m^2 exposed plate, 0.5 W/K camera strap, Jetson 25 W eclipse heater, "
                "46.4 imaging minutes per orbit"
            ),
            cfg=_best_cfg(),
            hot_schedule=hot_schedule(BASELINE_IMAGING_MIN),
            cold_schedule=cold_schedule(10.0, 25.0),
            mount_g_w_per_k=BASELINE_MOUNT_G_W_PER_K,
        ),
        NamedDesign(
            name="BEST_IMG23",
            description="BEST at 23.2 imaging minutes per orbit",
            cfg=_best_cfg(),
            hot_schedule=hot_schedule(IMAGING_MIN_QUARTER),
            cold_schedule=cold_schedule(10.0, 25.0),
            mount_g_w_per_k=BASELINE_MOUNT_G_W_PER_K,
        ),
        _variant(
            "BEST_HOT",
            "S6 search winner, largest hot margin (all-AZ-93 twin preferred, 0.03 K given "
            "up): AZ-93 kickplates and Jetson face, black cavity and assembly, AZ-93 cover, "
            "0.078 m^2 plate, 0.8 W/K camera strap, no heat pipe",
            _search_cfg("az93", "az93", "az93", "black_anodize", "az93", 0.078, 0.8),
        ),
        _variant(
            "BEST_MIN_PLATE",
            "S6 search winner, least plate area that closes the hot case: AZ-93 kickplates "
            "and Jetson face, polished aluminum cavity, black assembly, AZ-93 cover, "
            "0.04 m^2 plate, 0.8 W/K camera strap, no heat pipe",
            _search_cfg("az93", "az93", "az93", "polished_al", "az93", 0.04, 0.8),
        ),
        _variant(
            "BEST_BALANCED",
            "S6 search winner, best balance of hot, cold and off-facility warm margins: "
            "silver Teflon 10 mil kickplates and Jetson face, black cavity and assembly, "
            "AZ-93 cover, 0.06 m^2 plate, 0.8 W/K camera strap, no heat pipe",
            _search_cfg(
                "silver_teflon_10mil",
                "silver_teflon_10mil",
                "silver_teflon_10mil",
                "black_anodize",
                "az93",
                0.06,
                0.8,
            ),
        ),
        _variant(
            "BEST_STRAP_ASBUILT",
            "S6 search winner with the as-built camera strap (0.2 W/K rating), any plate "
            "area (all-AZ-93 twin preferred, 0.03 K given up): AZ-93 kickplates and Jetson "
            "face, black cavity and assembly, AZ-93 cover, 0.078 m^2 plate, no heat pipe",
            _search_cfg("az93", "az93", "az93", "black_anodize", "az93", 0.078, None),
        ),
        _variant(
            "BEST_COATINGS_ONLY",
            "S6 search winner with the as-built strap and no exposed plate (finishes only): "
            "AZ-93 kickplates and Jetson face, polished aluminum cavity, black assembly, "
            "AZ-93 cover, no heat pipe",
            _search_cfg("az93", "az93", "az93", "polished_al", "az93", 0.0, None),
        ),
        _variant(
            "BEST_STRAP_0P5",
            "S6 search winner with the 0.5 W/K camera strap (all-AZ-93 twin preferred, "
            "0.04 K given up): AZ-93 kickplates and Jetson face, black cavity and assembly, "
            "AZ-93 cover, 0.078 m^2 plate, no heat pipe",
            _search_cfg("az93", "az93", "az93", "black_anodize", "az93", 0.078, 0.5),
        ),
    )


def design_by_name(name: str) -> NamedDesign:
    """Return a registry design by name.

    Inputs: name (str). Outputs: NamedDesign. Raises KeyError if unknown.
    """
    for d in design_registry():
        if d.name == name:
            return d
    raise KeyError(f"unknown design {name!r}")


# ---------------------------------------------------------------------------------------
# View-factor priming for process pools.
# ---------------------------------------------------------------------------------------
VfEntry = tuple[Pose, bool, ViewFactors]


def view_factor_keys(s: Settings) -> list[tuple[Pose, bool]]:
    """Return every cavity geometry the studies use.

    Inputs: s (Settings). Outputs: list of (pose, lens cover fitted): both poses with the
    cover, plus both poses without it (a screening step) in a full run.
    """
    covers = (True,) if s.quick else (True, False)
    return [(pose, c) for c in covers for pose in (Pose.OPERATING, Pose.STOWED)]


def view_factor_entry(key: tuple[Pose, bool]) -> VfEntry:
    """Compute the cavity view factors of one geometry.

    Inputs: key (tuple[Pose, bool]). Outputs: tuple (pose, cover fitted, ViewFactors).
    """
    return key[0], key[1], compute_cavity_view_factors(key[0], key[1])


def prime_view_factors(entries: tuple[VfEntry, ...]) -> None:
    """Seed this process with precomputed cavity view factors (pool initializer).

    Inputs: entries (tuple[VfEntry, ...]). Outputs: None.
    """
    for pose, cover, vf in entries:
        prime_cavity_view_factors(pose, cover, vf)


# ---------------------------------------------------------------------------------------
# Cases.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class CaseSpec:
    """One fully resolved case, ready to build and solve.

    Inputs:
        case (str): case label (B-HOT, C-COLD, A-OFF, ...).
        design (str): design or finish-set label.
        cfg (DesignConfig): design with pose and finish state already set.
        corner (Corner): uncertainty corner.
        boundary (BoundaryCase): surroundings.
        orbit (OrbitCase): beta, altitude, environment.
        schedule (OperatingSchedule | None): None for unpowered.
        attitude (str): attitude label.
        side (Side): which limits apply.
    """

    case: str
    design: str
    cfg: DesignConfig
    corner: Corner
    boundary: BoundaryCase
    orbit: OrbitCase
    schedule: OperatingSchedule | None
    attitude: str
    side: Side


def b_hot_spec(
    d: NamedDesign, corner: Corner, beta_deg: float, attitude: Attitude = Attitude.XVV_POS
) -> CaseSpec:
    """Return the B-HOT case of a design.

    Inputs: d (NamedDesign); corner (Corner); beta_deg (float); attitude (Attitude).
    Outputs: CaseSpec (see the module notes for the definition).
    """
    cfg = replace(d.cfg, finish_state=FinishState.AGED, pose=Pose.OPERATING)
    bnd = on_facility_baseline(True, attitude=attitude, mount_g_w_per_k=d.mount_g_w_per_k)
    orbit = OrbitCase(beta_deg, DEFAULT_ALTITUDE_M, ENV_HOT)
    return CaseSpec(
        CASE_B_HOT, d.name, cfg, corner, bnd, orbit, d.hot_schedule, attitude.value, Side.HOT
    )


def c_cold_spec(
    d: NamedDesign, corner: Corner, beta_deg: float, attitude: Attitude = Attitude.XVV_POS
) -> CaseSpec:
    """Return the C-COLD case of a design.

    Inputs: d (NamedDesign); corner (Corner); beta_deg (float); attitude (Attitude).
    Outputs: CaseSpec (see the module notes for the definition).
    """
    cfg = replace(d.cfg, finish_state=FinishState.NEW, pose=Pose.OPERATING)
    bnd = on_facility_baseline(False, attitude=attitude, mount_g_w_per_k=d.mount_g_w_per_k)
    orbit = OrbitCase(beta_deg, DEFAULT_ALTITUDE_M, ENV_COLD)
    return CaseSpec(
        CASE_C_COLD, d.name, cfg, corner, bnd, orbit, d.cold_schedule, attitude.value, Side.COLD
    )


def a_off_spec(
    name: str,
    cfg: DesignConfig,
    corner: Corner,
    beta_deg: float,
    r_body_to_lvlh: FloatArray,
    attitude: str,
    warm: bool,
    tray: TrayConfig | None = None,
) -> CaseSpec:
    """Return an A-OFF (off-facility, stowed, unpowered) case.

    Inputs: name (str), design label; cfg (DesignConfig); corner (Corner); beta_deg
    (float); r_body_to_lvlh (FloatArray (3, 3)); attitude (str), label; warm (bool), True
    for the hot environment and hot limits; tray (TrayConfig | None), None for the
    adiabatic mount.
    Outputs: CaseSpec.
    """
    c = replace(cfg, finish_state=FinishState.NEW, pose=Pose.STOWED)
    bnd = off_facility(r_body_to_lvlh, tray, name=f"off_{attitude}")
    env = ENV_HOT if warm else ENV_COLD
    return CaseSpec(
        CASE_A_OFF_WARM if warm else CASE_A_OFF,
        name,
        c,
        corner,
        bnd,
        OrbitCase(beta_deg, DEFAULT_ALTITUDE_M, env),
        None,
        attitude,
        Side.HOT if warm else Side.COLD,
    )


def on_unpowered_spec(
    name: str, cfg: DesignConfig, corner: Corner, beta_deg: float, hot: bool
) -> CaseSpec:
    """Return the installed-but-unpowered on-facility case.

    Inputs: name (str); cfg (DesignConfig); corner (Corner); beta_deg (float); hot (bool),
    True for the hot environment, 30 C facility and hot limits.
    Outputs: CaseSpec (stowed, NEW finishes, isolated mount, +XVV).
    """
    c = replace(cfg, finish_state=FinishState.NEW, pose=Pose.STOWED)
    bnd = on_facility_baseline(hot, mount_g_w_per_k=BASELINE_MOUNT_G_W_PER_K)
    env = ENV_HOT if hot else ENV_COLD
    return CaseSpec(
        CASE_ON_UNPOWERED_HOT if hot else CASE_ON_UNPOWERED_COLD,
        name,
        c,
        corner,
        bnd,
        OrbitCase(beta_deg, DEFAULT_ALTITUDE_M, env),
        None,
        Attitude.XVV_POS.value,
        Side.HOT if hot else Side.COLD,
    )


def build_spec(spec: CaseSpec, n_steps: int) -> CaseModel:
    """Build the solvable case of a specification.

    Inputs: spec (CaseSpec); n_steps (int), flux samples per orbit.
    Outputs: CaseModel.
    """
    model = build_payload(spec.cfg, spec.corner)
    return build_case(
        model, spec.cfg, spec.corner, spec.boundary, spec.orbit, spec.schedule, n_steps
    )


@dataclass(slots=True, frozen=True)
class Solved:
    """A solved case.

    Inputs:
        case (CaseModel): the built case.
        result (SteadyResult | TransientResult | None): None if the solver failed.
        summary (CaseSummary | None): None if the solver failed.
        converged (bool): steady: a consistent state was found; cyclic: periodic to the
            tolerance.
        solver (str): "steady" or "cyclic".
    """

    case: CaseModel
    result: SteadyResult | TransientResult | None
    summary: CaseSummary | None
    converged: bool
    solver: str


def solve_spec(spec: CaseSpec, cyclic: bool, s: Settings) -> Solved:
    """Build and solve one case.

    Inputs: spec (CaseSpec); cyclic (bool), True for a cyclic transient, False for the
    steady state of the orbit-average loads; s (Settings).
    Outputs: Solved. A solver failure gives ``converged=False`` and no summary.
    Notes: unpowered cyclic cases use ``s.max_orbits_unpowered``.
    """
    case = build_spec(spec, s.n_steps)
    if cyclic:
        orbits = s.max_orbits if spec.schedule is not None else s.max_orbits_unpowered
        try:
            res_c = solve_cyclic(case.network, case.schedule, s.dt_s, s.tol_k, orbits)
        except RuntimeError:
            return Solved(case, None, None, False, "cyclic")
        return Solved(case, res_c, summarize(case, res_c), res_c.converged, "cyclic")
    try:
        res_s = solve_case_steady(case)
    except RuntimeError:
        return Solved(case, None, None, False, "steady")
    return Solved(case, res_s, summarize(case, res_s), True, "steady")


# ---------------------------------------------------------------------------------------
# Result rows.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class ResultRow:
    """One tidy result row: one node and one limit kind of one solved case.

    Inputs:
        study (str): study label (S1, S2, S3i ... S3vi, S4-on-unpowered).
        case (str): case label.
        design (str): design or finish-set label.
        corner (str): corner name (or the moved corner field in screening).
        env (str): environment set name.
        beta_deg (float): beta angle.
        attitude (str): attitude label.
        variable, value (str): swept variable and its value ("" if none).
        variable2, value2 (str): second swept variable of a map ("" if none).
        node (str): payload node.
        t_min_c, t_max_c, t_mean_c (float): over the cycle, or the steady value.
        limit_kind (str): hot_operating, cold_survival, min_turn_on or none.
        limit_c (float): the limit, NaN for none.
        margin_c (float): raw margin, positive inside the limit, NaN for none.
        delta_c (float): screening only: change of the judged temperature (T_max on the
            hot side, T_min on the cold side) from the screening baseline; NaN otherwise.
        q_facility_conducted_w (float): mean conduction from the plate into the mount
            (facility on-facility, tray off-facility; 0 when adiabatic).
        q_facility_total_w (float): the same plus radiation to the mount plane and
            neighbors.
        solver (str): steady or cyclic.
        converged (bool): False for a failed or non-periodic solve (temperatures NaN if
            failed).
    """

    study: str
    case: str
    design: str
    corner: str
    env: str
    beta_deg: float
    attitude: str
    variable: str
    value: str
    variable2: str
    value2: str
    node: str
    t_min_c: float
    t_max_c: float
    t_mean_c: float
    limit_kind: str
    limit_c: float
    margin_c: float
    delta_c: float
    q_facility_conducted_w: float
    q_facility_total_w: float
    solver: str
    converged: bool


@dataclass(slots=True, frozen=True)
class LabeledSpec:
    """A case with the swept-variable labels of its row.

    Inputs: spec (CaseSpec); variable, value, variable2, value2 (str).
    """

    spec: CaseSpec
    variable: str
    value: str
    variable2: str = ""
    value2: str = ""


def limit_items(node: str, side: Side, primary_only: bool) -> list[tuple[str, float]]:
    """Return the limits that apply to a node on one side.

    Inputs: node (str); side (Side); primary_only (bool), True for one limit per node.
    Outputs: list of (limit kind, limit deg C); empty if no limit applies.
    Notes: hot side: hot operating. Cold side: cold survival and minimum turn-on; with
    ``primary_only`` survival if it exists, else turn-on.
    """
    lim = LIMITS.get(node)
    if lim is None:
        return []
    if side is Side.HOT:
        return [] if lim.hot_operating_k is None else [(LIMIT_HOT, k_to_c(lim.hot_operating_k))]
    out: list[tuple[str, float]] = []
    if lim.cold_survival_k is not None:
        out.append((LIMIT_SURVIVAL, k_to_c(lim.cold_survival_k)))
    if lim.min_turn_on_k is not None and not (primary_only and out):
        out.append((LIMIT_TURN_ON, k_to_c(lim.min_turn_on_k)))
    return out


def rows_from_solved(
    item: LabeledSpec, solved: Solved, study: str, all_nodes: bool, primary_only: bool
) -> list[ResultRow]:
    """Turn a solved case into tidy rows.

    Inputs: item (LabeledSpec); solved (Solved); study (str); all_nodes (bool), True for
    every payload node (nodes without a limit get one ``none`` row), False for limited
    nodes only; primary_only (bool), one limit per node (see ``limit_items``).
    Outputs: list[ResultRow].
    """
    spec = item.spec
    temps: dict[str, tuple[float, float, float]] = {}
    q_cond = math.nan
    q_tot = math.nan
    if solved.summary is not None:
        temps = {r.node: (r.min_c, r.max_c, r.mean_c) for r in solved.summary.rows}
        q_cond = solved.summary.facility.conducted_mean_w
        q_tot = solved.summary.facility.total_mean_w
    nodes = (
        solved.case.payload_nodes
        if all_nodes
        else tuple(n for n in solved.case.payload_nodes if n in LIMITS)
    )
    out: list[ResultRow] = []
    nan3 = (math.nan, math.nan, math.nan)
    for node in nodes:
        t_min, t_max, t_mean = temps.get(node, nan3)
        items = limit_items(node, spec.side, primary_only)
        if not items:
            if not all_nodes:
                continue
            items = [(LIMIT_NONE, math.nan)]
        for kind, lim_c in items:
            if kind == LIMIT_HOT:
                margin = lim_c - t_max
            elif kind == LIMIT_NONE:
                margin = math.nan
            else:
                margin = t_min - lim_c
            out.append(
                ResultRow(
                    study=study,
                    case=spec.case,
                    design=spec.design,
                    corner=spec.corner.name,
                    env=spec.orbit.env.name,
                    beta_deg=spec.orbit.beta_deg,
                    attitude=spec.attitude,
                    variable=item.variable,
                    value=item.value,
                    variable2=item.variable2,
                    value2=item.value2,
                    node=node,
                    t_min_c=t_min,
                    t_max_c=t_max,
                    t_mean_c=t_mean,
                    limit_kind=kind,
                    limit_c=lim_c,
                    margin_c=margin,
                    delta_c=math.nan,
                    q_facility_conducted_w=q_cond,
                    q_facility_total_w=q_tot,
                    solver=solved.solver,
                    converged=solved.converged,
                )
            )
    return out


@dataclass(slots=True, frozen=True)
class SpecTask:
    """A batch of cases solved in one worker.

    Inputs: items (tuple[LabeledSpec, ...]); cyclic (bool); settings (Settings); study
    (str); all_nodes (bool); primary_only (bool) (see ``rows_from_solved``).
    """

    items: tuple[LabeledSpec, ...]
    cyclic: bool
    settings: Settings
    study: str
    all_nodes: bool
    primary_only: bool


def run_spec_task(task: SpecTask) -> list[ResultRow]:
    """Solve every case of a task and return the rows.

    Inputs: task (SpecTask). Outputs: list[ResultRow].
    """
    out: list[ResultRow] = []
    for item in task.items:
        solved = solve_spec(item.spec, task.cyclic, task.settings)
        out.extend(rows_from_solved(item, solved, task.study, task.all_nodes, task.primary_only))
    return out


def pmap[T, R](executor: Executor | None, fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
    """Map a module-level function over items, in a pool if one is given.

    Inputs: executor (Executor | None); fn (Callable[[T], R]); items (Sequence[T]).
    Outputs: list[R] in item order.
    """
    if executor is None:
        return [fn(x) for x in items]
    return list(executor.map(fn, items))


def _chunks[T](items: Sequence[T], size: int) -> list[tuple[T, ...]]:
    """Split a sequence into tuples of at most ``size`` items.

    Inputs: items (Sequence[T]); size (int), >= 1. Outputs: list[tuple[T, ...]].
    """
    return [tuple(items[i : i + size]) for i in range(0, len(items), size)]


def run_specs(
    executor: Executor | None,
    items: Sequence[LabeledSpec],
    cyclic: bool,
    s: Settings,
    study: str,
    all_nodes: bool,
    primary_only: bool,
    chunk: int,
) -> list[ResultRow]:
    """Solve many labeled cases, batched into tasks.

    Inputs: executor (Executor | None); items (Sequence[LabeledSpec]); cyclic (bool);
    s (Settings); study (str); all_nodes, primary_only (bool); chunk (int), cases per task.
    Outputs: list[ResultRow] in item order.
    """
    tasks = [SpecTask(c, cyclic, s, study, all_nodes, primary_only) for c in _chunks(items, chunk)]
    out: list[ResultRow] = []
    for rows in pmap(executor, run_spec_task, tasks):
        out.extend(rows)
    return out


def worst_margin(rows: Sequence[ResultRow]) -> ResultRow | None:
    """Return the row with the smallest margin.

    Inputs: rows (Sequence[ResultRow]).
    Outputs: ResultRow | None (None if no row has a finite margin).
    """
    finite = [r for r in rows if math.isfinite(r.margin_c)]
    if not finite:
        return None
    return min(finite, key=lambda r: r.margin_c)


# ---------------------------------------------------------------------------------------
# Worst-point searches.
# ---------------------------------------------------------------------------------------
def worst_beta(
    d: NamedDesign, case: str, corner: Corner, s: Settings, executor: Executor | None = None
) -> float:
    """Find the worst beta of an on-facility case by steady scanning of the grid.

    Inputs: d (NamedDesign); case (str), CASE_B_HOT or CASE_C_COLD; corner (Corner);
    s (Settings), uses ``s.betas``; executor (Executor | None).
    Outputs: float, a member of ``s.betas``: the smallest hot margin for B-HOT, the
    smallest cold survival margin for C-COLD (first on a tie).
    """
    items = [LabeledSpec(_on_spec(d, case, corner, b), "beta", f"{b:g}") for b in s.betas]
    rows = run_specs(executor, items, False, s, "scan", False, True, len(items))
    best = s.betas[0]
    best_m = math.inf
    for b in s.betas:
        w = worst_margin([r for r in rows if r.beta_deg == b])
        m = math.inf if w is None else w.margin_c
        if m < best_m:
            best, best_m = b, m
    return best


def worst_beta_unpowered(cfg: DesignConfig, corner: Corner, s: Settings) -> float:
    """Find the beta of the coldest lens of the installed-but-unpowered case.

    Inputs: cfg (DesignConfig); corner (Corner); s (Settings).
    Outputs: float, a member of ``s.betas``.
    """
    best = s.betas[0]
    best_t = math.inf
    for b in s.betas:
        sol = solve_spec(on_unpowered_spec("x", cfg, corner, b, False), False, s)
        t = _lens_min(sol)
        if t < best_t:
            best, best_t = b, t
    return best


def _on_spec(d: NamedDesign, case: str, corner: Corner, beta: float) -> CaseSpec:
    """Return the B-HOT or C-COLD case of a design.

    Inputs: d (NamedDesign); case (str); corner (Corner); beta (float).
    Outputs: CaseSpec. Raises ValueError for another case label.
    """
    if case == CASE_B_HOT:
        return b_hot_spec(d, corner, beta)
    if case == CASE_C_COLD:
        return c_cold_spec(d, corner, beta)
    raise ValueError(f"not an on-facility powered case: {case}")


def _lens_min(sol: Solved) -> float:
    """Return the lowest lens temperature of a solved case (NaN if it failed).

    Inputs: sol (Solved). Outputs: float, deg C.
    """
    if sol.summary is None:
        return math.nan
    return min(r.min_c for r in sol.summary.rows if r.node in LENS_NODES)


def survey_attitudes(s: Settings) -> list[tuple[str, str, FloatArray]]:
    """Return the attitudes of the off-facility survey.

    Inputs: s (Settings).
    Outputs: list of (label, kind, rotation (3, 3)): the 24 axis-aligned rotations
    ("aa00" .. "aa23", kind "axis") then ``s.n_random`` random ones ("rnd000" ..,
    kind "random", seed ``SEED_RANDOM_ATTITUDES``).
    """
    out: list[tuple[str, str, FloatArray]] = []
    aa = axis_aligned_rotations()
    for k in range(aa.shape[0]):
        out.append((f"aa{k:02d}", "axis", aa[k]))
    rnd = random_rotations(s.n_random, SEED_RANDOM_ATTITUDES)
    for k in range(rnd.shape[0]):
        out.append((f"rnd{k:03d}", "random", rnd[k]))
    return out


def face_toward(r_body_to_lvlh: FloatArray, dir_lvlh: FloatArray) -> str:
    """Return the body face whose outward normal is closest to an LVLH direction.

    Inputs: r_body_to_lvlh (FloatArray (3, 3)); dir_lvlh (FloatArray (3,)).
    Outputs: str, a ``FACE_LABELS`` entry.
    """
    d_body = np.asarray(r_body_to_lvlh, dtype=np.float64).T @ dir_lvlh  # (3,)
    axis = int(np.argmax(np.abs(d_body)))
    return FACE_LABELS[2 * axis + (0 if d_body[axis] > 0.0 else 1)]


# ---------------------------------------------------------------------------------------
# Off-facility survey rows.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class OffRunRow:
    """One steady off-facility run of the survey.

    Inputs:
        finish_set (str): finish-set (or design) label.
        tray (str): "adiabatic" or "tray".
        env (str): environment set.
        corner (str): corner name.
        beta_deg (float).
        attitude (str): attitude label; attitude_kind (str): axis or random.
        face_nadir, face_zenith (str): body face toward the Earth and toward deep space.
        face_sun_normal (str): body face toward the orbit-normal side the Sun is on
            ("none" at beta 0, where the Sun sweeps the orbit plane).
        face_ram (str): body face toward the velocity vector.
        t_lens_min_c, t_lens_max_c (float): coldest and warmest lens node.
        t_vis_camera_c, t_swir_camera_c, t_motor_c (float).
        t_min_any_c, t_max_any_c (float): over every payload node.
        hot_margin_min_c (float): smallest hot operating margin over the limited nodes.
        cold_margin_min_c (float): smallest cold survival margin over the limited nodes.
        converged (bool).
    """

    finish_set: str
    tray: str
    env: str
    corner: str
    beta_deg: float
    attitude: str
    attitude_kind: str
    face_nadir: str
    face_zenith: str
    face_sun_normal: str
    face_ram: str
    t_lens_min_c: float
    t_lens_max_c: float
    t_vis_camera_c: float
    t_swir_camera_c: float
    t_motor_c: float
    t_min_any_c: float
    t_max_any_c: float
    hot_margin_min_c: float
    cold_margin_min_c: float
    converged: bool


@dataclass(slots=True, frozen=True)
class SurveyTask:
    """A batch of off-facility steady runs.

    Inputs:
        sets (tuple[tuple[str, DesignConfig], ...]): finish sets.
        attitudes (tuple[tuple[str, str, FloatArray], ...]): (label, kind, rotation).
        betas (tuple[float, ...]).
        env_corners (tuple[tuple[bool, Corner], ...]): (warm, corner) pairs.
        trays (tuple[bool, ...]): False for adiabatic, True for the default tray.
        settings (Settings).
    """

    sets: tuple[tuple[str, DesignConfig], ...]
    attitudes: tuple[tuple[str, str, FloatArray], ...]
    betas: tuple[float, ...]
    env_corners: tuple[tuple[bool, Corner], ...]
    trays: tuple[bool, ...]
    settings: Settings


def off_row(spec: CaseSpec, sol: Solved, tray: bool, kind: str) -> OffRunRow:
    """Summarize one solved off-facility case as a survey row.

    Inputs: spec (CaseSpec); sol (Solved); tray (bool); kind (str), attitude kind.
    Outputs: OffRunRow (NaN temperatures if the solve failed).
    """
    r = spec.boundary.r_body_to_lvlh
    beta = spec.orbit.beta_deg
    sun_n = (
        "none" if beta == 0.0 else face_toward(r, np.array([0.0, -math.copysign(1.0, beta), 0.0]))
    )
    t: dict[str, float] = {}
    hot_m = math.nan
    cold_m = math.nan
    if sol.summary is not None:
        t = {row.node: row.min_c for row in sol.summary.rows}
        hot_m = min(row.margin_hot_k for row in sol.summary.rows if row.margin_hot_k is not None)
        cold_m = min(
            row.margin_survival_k for row in sol.summary.rows if row.margin_survival_k is not None
        )
    lens = [t.get(n, math.nan) for n in LENS_NODES]
    vals = list(t.values()) or [math.nan]
    return OffRunRow(
        finish_set=spec.design,
        tray="tray" if tray else "adiabatic",
        env=spec.orbit.env.name,
        corner=spec.corner.name,
        beta_deg=beta,
        attitude=spec.attitude,
        attitude_kind=kind,
        face_nadir=face_toward(r, np.array([0.0, 0.0, 1.0])),
        face_zenith=face_toward(r, np.array([0.0, 0.0, -1.0])),
        face_sun_normal=sun_n,
        face_ram=face_toward(r, np.array([1.0, 0.0, 0.0])),
        t_lens_min_c=min(lens),
        t_lens_max_c=max(lens),
        t_vis_camera_c=t.get(N_VIS_CAM, math.nan),
        t_swir_camera_c=t.get(N_SWIR_CAM, math.nan),
        t_motor_c=t.get(N_STATOR, math.nan),
        t_min_any_c=min(vals),
        t_max_any_c=max(vals),
        hot_margin_min_c=hot_m,
        cold_margin_min_c=cold_m,
        converged=sol.converged,
    )


def run_survey_task(task: SurveyTask) -> list[OffRunRow]:
    """Run every steady off-facility case of a survey task.

    Inputs: task (SurveyTask). Outputs: list[OffRunRow].
    Notes: the loop order keeps attitude, environment, beta and tray outermost so that the
    environmental flux cache is hit for every finish set and corner.
    """
    out: list[OffRunRow] = []
    tray_cfg = default_tray()
    for label, kind, r in task.attitudes:
        for warm, corner in task.env_corners:
            for beta in task.betas:
                for tray in task.trays:
                    for name, cfg in task.sets:
                        spec = a_off_spec(
                            name, cfg, corner, beta, r, label, warm, tray_cfg if tray else None
                        )
                        sol = solve_spec(spec, False, task.settings)
                        out.append(off_row(spec, sol, tray, kind))
    return out


def off_finish_sets() -> tuple[tuple[str, DesignConfig], ...]:
    """Return the finish sets of the off-facility survey.

    Outputs: tuple of (label, DesignConfig): BASELINE (AZ-93 kickplates), ST10, ST5 and
    CLEAR_ANODIZE kickplates, WARM_BIASED (black anodize on the cover, the plate edges and
    the exposed plate, i.e. on every non-radiator exterior face that is not already
    black), LOW_E_NONRADIATOR (polished aluminum on the cover and the plate edges).
    """
    base = DesignConfig()
    return (
        ("BASELINE", base),
        (
            "ST10",
            replace(
                base,
                port_kickplate_finish="silver_teflon_10mil",
                starboard_kickplate_finish="silver_teflon_10mil",
            ),
        ),
        (
            "ST5",
            replace(
                base,
                port_kickplate_finish="silver_teflon_5mil",
                starboard_kickplate_finish="silver_teflon_5mil",
            ),
        ),
        (
            "CLEAR_ANODIZE",
            replace(
                base,
                port_kickplate_finish="clear_anodize",
                starboard_kickplate_finish="clear_anodize",
            ),
        ),
        (
            "WARM_BIASED",
            replace(
                base,
                cover_finish="black_anodize",
                edge_finish="black_anodize",
                plate_finish="black_anodize",
            ),
        ),
        ("LOW_E_NONRADIATOR", replace(base, cover_finish="polished_al", edge_finish="polished_al")),
    )


def attitude_survey(
    sets: Sequence[tuple[str, DesignConfig]],
    attitudes: Sequence[tuple[str, str, FloatArray]],
    betas: Sequence[float],
    env_corners: Sequence[tuple[bool, Corner]],
    trays: Sequence[bool],
    s: Settings,
    executor: Executor | None,
) -> list[OffRunRow]:
    """Run the steady off-facility survey over sets, attitudes, betas and environments.

    Inputs: sets; attitudes, (label, kind, rotation); betas; env_corners, (warm, corner);
    trays, False adiabatic / True default tray; s (Settings); executor.
    Outputs: list[OffRunRow].
    """
    size = max(1, math.ceil(len(attitudes) / 48))
    tasks = [
        SurveyTask(tuple(sets), c, tuple(betas), tuple(env_corners), tuple(trays), s)
        for c in _chunks(list(attitudes), size)
    ]
    out: list[OffRunRow] = []
    for rows in pmap(executor, run_survey_task, tasks):
        out.extend(rows)
    return out


@dataclass(slots=True, frozen=True)
class OffExtremes:
    """Coldest and warm-extreme off-facility points of one finish set.

    Inputs: cold (OffRunRow), the run with the coldest lens; warm (OffRunRow), the run
    with the smallest hot margin; median (OffRunRow), the attitude whose coldest-beta lens
    temperature is the median over the attitudes (at that beta).
    """

    cold: OffRunRow
    warm: OffRunRow
    median: OffRunRow


def off_extremes(rows: Sequence[OffRunRow], finish_set: str, tray: str, corner: str) -> OffExtremes:
    """Pick the coldest, warmest and median attitude runs of a finish set.

    Inputs: rows (Sequence[OffRunRow]); finish_set, tray, corner (str) to select.
    Outputs: OffExtremes. Cold side from the cold environment, warm side from the hot
    environment. Raises ValueError if no matching converged row exists.
    """
    sel = [
        r
        for r in rows
        if r.finish_set == finish_set and r.tray == tray and r.corner == corner and r.converged
    ]
    cold_rows = [r for r in sel if r.env == ENV_COLD.name]
    warm_rows = [r for r in sel if r.env == ENV_HOT.name]
    if not cold_rows or not warm_rows:
        raise ValueError(f"no converged survey rows for {finish_set} {tray} {corner}")
    cold = min(cold_rows, key=lambda r: r.t_lens_min_c)
    warm = min(warm_rows, key=lambda r: r.hot_margin_min_c)
    per_att: dict[str, OffRunRow] = {}
    for r in cold_rows:
        cur = per_att.get(r.attitude)
        if cur is None or r.t_lens_min_c < cur.t_lens_min_c:
            per_att[r.attitude] = r
    ordered = sorted(per_att.values(), key=lambda r: r.t_lens_min_c)
    return OffExtremes(cold, warm, ordered[len(ordered) // 2])


def rotation_of(label: str, s: Settings) -> FloatArray:
    """Return the rotation of a survey attitude label.

    Inputs: label (str), "aaNN" or "rndNNN"; s (Settings). Outputs: FloatArray (3, 3).
    """
    for lab, _, r in survey_attitudes(s):
        if lab == label:
            return r
    raise KeyError(f"unknown attitude {label!r}")


# ---------------------------------------------------------------------------------------
# S1 screening.
# ---------------------------------------------------------------------------------------
def with_finish_field(cfg: DesignConfig, field_name: str, finish: str) -> DesignConfig:
    """Return a copy of a design with one finish field changed.

    Inputs: cfg (DesignConfig); field_name (str), one of ``FINISH_FIELDS``; finish (str).
    Outputs: DesignConfig. Raises ValueError for an unknown field.
    """
    if field_name == "port_kickplate_finish":
        return replace(cfg, port_kickplate_finish=finish)
    if field_name == "starboard_kickplate_finish":
        return replace(cfg, starboard_kickplate_finish=finish)
    if field_name == "backstop_finish":
        return replace(cfg, backstop_finish=finish)
    if field_name == "edge_finish":
        return replace(cfg, edge_finish=finish)
    if field_name == "cover_finish":
        return replace(cfg, cover_finish=finish)
    if field_name == "plate_finish":
        return replace(cfg, plate_finish=finish)
    if field_name == "cavity_finish":
        return replace(cfg, cavity_finish=finish)
    if field_name == "assembly_finish":
        return replace(cfg, assembly_finish=finish)
    if field_name == "jetson_outer_finish":
        return replace(cfg, jetson_outer_finish=finish)
    if field_name == "motor_outer_finish":
        return replace(cfg, motor_outer_finish=finish)
    raise ValueError(f"unknown finish field {field_name!r}")


def _corner_moved(field_name: str, level: Level) -> Corner:
    """Return the nominal corner with one field moved.

    Inputs: field_name (str): absorptance, emittance, joints or links; level (Level).
    Outputs: Corner named ``<field>_<level>``.
    """
    name = f"{field_name}_{level.value}"
    c = CORNER_NOMINAL
    if field_name == "absorptance":
        return replace(c, name=name, absorptance=level)
    if field_name == "emittance":
        return replace(c, name=name, emittance=level)
    if field_name == "joints":
        return replace(c, name=name, joints=level)
    return replace(c, name=name, links=level)


def _screen_items(base: CaseSpec, s: Settings) -> list[LabeledSpec]:
    """Return the one-at-a-time screening steps about one baseline case.

    Inputs: base (CaseSpec), the baseline at its worst point; s (Settings).
    Outputs: list[LabeledSpec], the baseline first (variable "baseline").
    Notes: see ``screening`` for the variable list. Steps that do not apply to the phase
    (facility values off-facility, power off-facility, tray on-facility) are left out.
    """
    out = [LabeledSpec(base, "baseline", "")]
    on = base.case in (CASE_B_HOT, CASE_C_COLD)
    hot = base.side is Side.HOT
    cfg = base.cfg
    finishes = tuple(FINISHES) if not s.quick else ("az93", "silver_teflon_10mil", "black_anodize")
    fields = FINISH_FIELDS if not s.quick else ("port_kickplate_finish", "assembly_finish")

    def add(var: str, val: str, spec: CaseSpec) -> None:
        """Append one step."""
        out.append(LabeledSpec(spec, var, val))

    for fld in fields:
        for fin in finishes:
            add(fld, fin, replace(base, cfg=with_finish_field(cfg, fld, fin)))
    for state in FinishState:
        add("finish_state", state.value, replace(base, cfg=replace(cfg, finish_state=state)))
    for g in (0.08, 0.16, 0.3, 0.5, 1.0):
        add(
            "camera_strap_g_w_per_k",
            f"{g:g}",
            replace(base, cfg=replace(cfg, camera_strap_g_w_per_k=g)),
        )
    if not s.quick:
        for g in (0.07, 0.133, 0.3, 0.5, 1.0):
            add(
                "jetson_strap_g_w_per_k",
                f"{g:g}",
                replace(base, cfg=replace(cfg, jetson_strap_g_w_per_k=g)),
            )
    for a in (0.0, 0.01, 0.02, 0.04, PLATE_EXPOSED_MAX_M2):
        add(
            "plate_exposed_area_m2",
            f"{a:.4g}",
            replace(base, cfg=replace(cfg, plate_exposed_area_m2=a)),
        )
    for pc in PadContact:
        add("pad_contact", pc.value, replace(base, cfg=replace(cfg, pad_contact=pc)))
    if not s.quick:
        for cov in (True, False):
            add("lens_cover", str(cov), replace(base, cfg=replace(cfg, lens_cover=cov)))
        if not on:
            add("pose", Pose.OPERATING.value, replace(base, cfg=replace(cfg, pose=Pose.OPERATING)))
    for flag in (False, True):
        add("heat_pipe", str(flag), replace(base, cfg=replace(cfg, heat_pipe=flag)))
        add("lens_strap_switch", str(flag), replace(base, cfg=replace(cfg, lens_strap_switch=flag)))
    for fld in ("absorptance", "emittance", "joints", "links"):
        for lvl in (Level.LOW, Level.HIGH):
            add("corner_" + fld, lvl.value, replace(base, corner=_corner_moved(fld, lvl)))
    env_keys = ["HOT", "NOMINAL", "COLD"]
    if not s.quick:
        env_keys += [k for k in ENV_SETS if "_90min_" in k]
    for key in env_keys:
        add("env_set", key, replace(base, orbit=replace(base.orbit, env=ENV_SETS[key])))
    bnd = base.boundary
    for t in (-60.0, -50.0, -40.0, -10.0, 15.0, 30.0, 50.0):
        add(
            "hardware_sink_c",
            f"{t:g}",
            replace(base, boundary=replace(bnd, hardware_sink_k=c_to_k(t))),
        )
    if on:
        _screen_on_facility(base, add)
    else:
        _screen_off_facility(base, add)
    if base.schedule is not None:
        _screen_power(base, hot, add)
    return out


def _screen_on_facility(base: CaseSpec, add: Callable[[str, str, CaseSpec], None]) -> None:
    """Append the on-facility boundary screening steps.

    Inputs: base (CaseSpec); add (Callable), appends one step.
    Outputs: None.
    Notes: starboard blockage, research blockage sets alone, the whole research boundary,
    mount conductance, facility temperature and the attitude variants.
    """
    bnd = base.boundary
    hot = base.side is Side.HOT
    for sb in (0.0, 0.25, 0.5, 0.75, 1.0):
        blocked = (
            bnd.blocked[0],
            bnd.blocked[1],
            sb,
            bnd.blocked[3],
            bnd.blocked[4],
            bnd.blocked[5],
        )
        add("starboard_blocked", f"{sb:g}", replace(base, boundary=replace(bnd, blocked=blocked)))
    for lvl in Level:
        add(
            "blockage_set_research",
            lvl.value,
            replace(base, boundary=replace(bnd, blocked=RESEARCH_BLOCKED[lvl])),
        )
    lvl_r = Level.HIGH if hot else Level.LOW
    g = bnd.mount_g_w_per_k if bnd.mount_g_w_per_k is not None else BASELINE_MOUNT_G_W_PER_K
    research = on_facility_research_alternative(lvl_r, mount_g_w_per_k=g)
    add("boundary_research", lvl_r.value, replace(base, boundary=research))
    for g_m in (0.0, 0.05, 0.3, 1.0, 5.0):
        add(
            "mount_g_w_per_k", f"{g_m:g}", replace(base, boundary=replace(bnd, mount_g_w_per_k=g_m))
        )
    for t in (-20.0, 0.0, 15.0, 30.0, 45.0):
        add("facility_c", f"{t:g}", replace(base, boundary=replace(bnd, mount_temp_k=c_to_k(t))))
    for att in (Attitude.XVV_NEG, Attitude.YVV_POS, Attitude.YVV_NEG):
        add(
            "attitude",
            att.value,
            replace(
                base, boundary=replace(bnd, r_body_to_lvlh=attitude_matrix(att)), attitude=att.value
            ),
        )


def _screen_off_facility(base: CaseSpec, add: Callable[[str, str, CaseSpec], None]) -> None:
    """Append the off-facility boundary screening steps.

    Inputs: base (CaseSpec); add (Callable). Outputs: None.
    Notes: station blockage, the default tray, tray conductance and tray finish.
    """
    bnd = base.boundary
    for sb in (0.0, 0.1, 0.25, 0.5):
        add("station_blocked", f"{sb:g}", replace(base, boundary=replace(bnd, blocked=(sb,) * 6)))
    tray = default_tray()
    r = bnd.r_body_to_lvlh
    add("tray", "default", replace(base, boundary=off_facility(r, tray, name=bnd.name)))
    for g in (0.1, 0.3, 1.0, 5.0):
        t = replace(tray, g_plate_w_per_k=g)
        add("tray_g_w_per_k", f"{g:g}", replace(base, boundary=off_facility(r, t, name=bnd.name)))
    for fin in ("clear_anodize", "az93", "black_anodize", "polished_al"):
        t = replace(tray, finish=fin)
        add("tray_finish", fin, replace(base, boundary=off_facility(r, t, name=bnd.name)))


def _screen_power(base: CaseSpec, hot: bool, add: Callable[[str, str, CaseSpec], None]) -> None:
    """Append the operating-schedule screening steps.

    Inputs: base (CaseSpec) with a schedule; hot (bool); add (Callable). Outputs: None.
    Notes: hot: imaging minutes per orbit, Jetson imaging, idle and eclipse power; cold:
    Jetson idle
    (sun and eclipse together) and Jetson eclipse power. Steady screening uses the
    orbit-average power of each schedule.
    """
    sched = base.schedule
    assert sched is not None
    if hot:
        for m in IMAGING_MIN_SWEEP:
            sc = replace(sched, imaging_min_per_orbit=m)
            add("imaging_min_per_orbit", _fmt(m), replace(base, schedule=sc))
        for w in (15.0, 25.0):
            add(
                "jetson_imaging_w",
                f"{w:g}",
                replace(base, schedule=replace(sched, jetson_imaging_w=w)),
            )
        for w in (6.0, 10.0, 25.0):
            add(
                "jetson_idle_sun_w",
                f"{w:g}",
                replace(base, schedule=replace(sched, jetson_idle_sun_w=w)),
            )
    for w in (6.0, 10.0, 25.0):
        add(
            "jetson_eclipse_w", f"{w:g}", replace(base, schedule=replace(sched, jetson_eclipse_w=w))
        )
    if not hot:
        for w in (0.0, 6.0, 10.0, 25.0):
            sc = replace(sched, jetson_idle_sun_w=w, jetson_eclipse_w=w)
            add("jetson_idle_w", f"{w:g}", replace(base, schedule=sc))


def coldest_off_point(
    cfg: DesignConfig, name: str, corner: Corner, s: Settings, executor: Executor | None, warm: bool
) -> OffRunRow:
    """Find the coldest (or warm-extreme) axis-aligned off-facility attitude and beta.

    Inputs: cfg (DesignConfig); name (str); corner (Corner); s (Settings), uses
    ``s.off_betas``; executor; warm (bool), False for the coldest lens in the cold
    environment, True for the smallest hot margin in the hot environment.
    Outputs: OffRunRow of the selected point (adiabatic mount).
    """
    atts = survey_attitudes(replace(s, n_random=0))
    rows = attitude_survey([(name, cfg)], atts, s.off_betas, [(warm, corner)], [False], s, executor)
    ok = [r for r in rows if r.converged]
    if warm:
        return min(ok, key=lambda r: r.hot_margin_min_c)
    return min(ok, key=lambda r: r.t_lens_min_c)


def screening_base_specs(s: Settings, executor: Executor | None) -> list[CaseSpec]:
    """Return the three screening baselines at their worst points.

    Inputs: s (Settings); executor.
    Outputs: list of CaseSpec: B-HOT at its worst beta, C-COLD at its worst beta, A-OFF at
    its coldest axis-aligned attitude and beta, all nominal corner.
    """
    d = BASELINE
    b_hot = b_hot_spec(d, CORNER_NOMINAL, worst_beta(d, CASE_B_HOT, CORNER_NOMINAL, s, executor))
    c_cold = c_cold_spec(d, CORNER_NOMINAL, worst_beta(d, CASE_C_COLD, CORNER_NOMINAL, s, executor))
    pt = coldest_off_point(d.cfg, d.name, CORNER_NOMINAL, s, executor, False)
    a_off = a_off_spec(
        d.name, d.cfg, CORNER_NOMINAL, pt.beta_deg, rotation_of(pt.attitude, s), pt.attitude, False
    )
    return [b_hot, c_cold, a_off]


def screening(s: Settings, executor: Executor | None = None) -> list[ResultRow]:
    """S1: steady one-at-a-time screening about the baseline.

    Inputs: s (Settings); executor (Executor | None).
    Outputs: list[ResultRow] (study "S1"), limited nodes, one limit per node, with
    ``delta_c`` filled against the case baseline.
    Notes: variables: every finish field over every finish (finish table keys), finish
    state, camera and Jetson strap ratings, exposed plate area, pad contact, cover
    fraction, heat pipe, lens strap switch, each corner field moved alone, the
    environment sets (HOT, NOMINAL, COLD and the six paired 90 min sets), hardware sink
    temperature; on-facility: starboard blockage, the research blockage sets, the whole
    research-alternative boundary, mount conductance, facility temperature, the attitude
    variants and the schedule (imaging minutes and Jetson powers); off-facility: station
    blockage, the default tray, tray conductance and tray finish, and the imaging pose.
    """
    items: list[LabeledSpec] = []
    for base in screening_base_specs(s, executor):
        items.extend(_screen_items(base, s))
    rows = run_specs(executor, items, False, s, "S1", False, True, 12)
    return fill_screening_deltas(rows)


def fill_screening_deltas(rows: list[ResultRow]) -> list[ResultRow]:
    """Fill ``delta_c`` of screening rows against the baseline row of the same case.

    Inputs: rows (list[ResultRow]). Outputs: the same list, modified in place.
    Notes: the judged temperature is ``T_max`` for a hot limit, ``T_min`` for a cold one.
    """
    base: dict[tuple[str, str, str], ResultRow] = {
        (r.case, r.node, r.limit_kind): r for r in rows if r.variable == "baseline"
    }
    for r in rows:
        b = base.get((r.case, r.node, r.limit_kind))
        if b is None:
            continue
        if r.limit_kind == LIMIT_HOT:
            r.delta_c = r.t_max_c - b.t_max_c
        else:
            r.delta_c = r.t_min_c - b.t_min_c
    return rows


@dataclass(slots=True)
class RankRow:
    """Sensitivity ranking of one screening variable in one case.

    Inputs:
        case (str); rank (int), 1 = largest effect; variable (str).
        max_abs_delta_c (float): largest |delta| over steps and limited nodes.
        node (str), value (str): where it occurs; delta_c (float): its signed value.
        max_increase_c, max_decrease_c (float): largest positive and negative delta.
        n_steps (int): steps of this variable; n_failed (int): steps that did not solve.
    """

    case: str
    rank: int
    variable: str
    max_abs_delta_c: float
    node: str
    value: str
    delta_c: float
    max_increase_c: float
    max_decrease_c: float
    n_steps: int
    n_failed: int


def screening_ranking(rows: Sequence[ResultRow]) -> list[RankRow]:
    """Rank the screening variables of each case by their largest effect.

    Inputs: rows (Sequence[ResultRow]), from ``screening``.
    Outputs: list[RankRow], per case sorted by ``max_abs_delta_c`` descending.
    """
    out: list[RankRow] = []
    cases = sorted({r.case for r in rows})
    for case in cases:
        per_var: dict[str, list[ResultRow]] = {}
        for r in rows:
            if r.case == case and r.variable != "baseline":
                per_var.setdefault(r.variable, []).append(r)
        ranked: list[RankRow] = []
        for var, rs in per_var.items():
            ok = [r for r in rs if math.isfinite(r.delta_c)]
            values = {r.value for r in rs}
            failed = {r.value for r in rs if not r.converged}
            if not ok:
                ranked.append(
                    RankRow(
                        case,
                        0,
                        var,
                        math.nan,
                        "",
                        "",
                        math.nan,
                        math.nan,
                        math.nan,
                        len(values),
                        len(failed),
                    )
                )
                continue
            top = max(ok, key=lambda r: abs(r.delta_c))
            ranked.append(
                RankRow(
                    case,
                    0,
                    var,
                    abs(top.delta_c),
                    top.node,
                    top.value,
                    top.delta_c,
                    max(r.delta_c for r in ok),
                    min(r.delta_c for r in ok),
                    len(values),
                    len(failed),
                )
            )
        ranked.sort(
            key=lambda r: -r.max_abs_delta_c if math.isfinite(r.max_abs_delta_c) else math.inf
        )
        for i, rr in enumerate(ranked):
            rr.rank = i + 1
        out.extend(ranked)
    return out


# ---------------------------------------------------------------------------------------
# S2 decision matrix.
# ---------------------------------------------------------------------------------------
def decision_matrix(
    designs: Sequence[NamedDesign], s: Settings, executor: Executor | None = None
) -> list[ResultRow]:
    """S2: cyclic B-HOT and C-COLD over the beta grid and corners, plus A-OFF extremes.

    Inputs: designs (Sequence[NamedDesign]); s (Settings); executor.
    Outputs: list[ResultRow] (study "S2"), every payload node.
    Notes: A-OFF: for each design the coldest (cold environment) and warm-extreme (hot
    environment) axis-aligned attitude and beta from a steady nominal-corner scan of the
    24 axis-aligned attitudes over ``s.off_betas`` (adiabatic mount); then those two
    points are solved steady at every corner (unpowered, the orbit swing is small; see S4).
    """
    items: list[LabeledSpec] = []
    for d in designs:
        for case in (CASE_B_HOT, CASE_C_COLD):
            for corner in s.corners:
                for b in s.betas:
                    items.append(LabeledSpec(_on_spec(d, case, corner, b), "", ""))
    rows = run_specs(executor, items, True, s, "S2", True, False, len(s.betas))
    off_items: list[LabeledSpec] = []
    atts = survey_attitudes(replace(s, n_random=0))
    for d in designs:
        scan = attitude_survey(
            [(d.name, d.cfg)],
            atts,
            s.off_betas,
            [(False, CORNER_NOMINAL), (True, CORNER_NOMINAL)],
            [False],
            s,
            executor,
        )
        ext = off_extremes(scan, d.name, "adiabatic", CORNER_NOMINAL.name)
        for pt, warm in ((ext.cold, False), (ext.warm, True)):
            r = rotation_of(pt.attitude, s)
            for corner in s.corners:
                spec = a_off_spec(d.name, d.cfg, corner, pt.beta_deg, r, pt.attitude, warm)
                off_items.append(LabeledSpec(spec, "", ""))
    rows.extend(run_specs(executor, off_items, False, s, "S2", True, False, 6))
    return rows


@dataclass(slots=True)
class DesignSummaryRow:
    """Worst result of one design, case and corner of the matrix.

    Inputs:
        design, case, corner (str).
        worst_margin_c (float): smallest raw margin over nodes, limits and betas.
        governing_node, governing_limit (str); governing_beta_deg (float);
        governing_attitude (str); governing_temp_c (float): the judged temperature.
        lens_min_c, lens_max_c (float): over lens nodes and betas.
        q_facility_conducted_w, q_facility_total_w (float): at the governing beta.
        q_facility_conducted_max_w (float): largest mean conducted heat over the betas.
        n_runs (int), n_nonconverged (int).
    """

    design: str
    case: str
    corner: str
    worst_margin_c: float
    governing_node: str
    governing_limit: str
    governing_beta_deg: float
    governing_attitude: str
    governing_temp_c: float
    lens_min_c: float
    lens_max_c: float
    q_facility_conducted_w: float
    q_facility_total_w: float
    q_facility_conducted_max_w: float
    n_runs: int
    n_nonconverged: int


def design_summary(rows: Sequence[ResultRow]) -> list[DesignSummaryRow]:
    """Summarize matrix rows per design, case and corner.

    Inputs: rows (Sequence[ResultRow]), from ``decision_matrix``.
    Outputs: list[DesignSummaryRow] in first-seen order.
    """
    groups: dict[tuple[str, str, str], list[ResultRow]] = {}
    for r in rows:
        groups.setdefault((r.design, r.case, r.corner), []).append(r)
    out: list[DesignSummaryRow] = []
    for (design, case, corner), rs in groups.items():
        w = worst_margin(rs)
        lens = [r for r in rs if r.node in LENS_NODES]
        runs = {(r.beta_deg, r.attitude) for r in rs}
        bad = {(r.beta_deg, r.attitude) for r in rs if not r.converged}
        q_c = [r.q_facility_conducted_w for r in rs if math.isfinite(r.q_facility_conducted_w)]
        out.append(
            DesignSummaryRow(
                design=design,
                case=case,
                corner=corner,
                worst_margin_c=math.nan if w is None else w.margin_c,
                governing_node="" if w is None else w.node,
                governing_limit="" if w is None else w.limit_kind,
                governing_beta_deg=math.nan if w is None else w.beta_deg,
                governing_attitude="" if w is None else w.attitude,
                governing_temp_c=math.nan
                if w is None
                else (w.t_max_c if w.limit_kind == LIMIT_HOT else w.t_min_c),
                lens_min_c=_nanmin([r.t_min_c for r in lens]),
                lens_max_c=_nanmax([r.t_max_c for r in lens]),
                q_facility_conducted_w=math.nan if w is None else w.q_facility_conducted_w,
                q_facility_total_w=math.nan if w is None else w.q_facility_total_w,
                q_facility_conducted_max_w=max(q_c) if q_c else math.nan,
                n_runs=len(runs),
                n_nonconverged=len(bad),
            )
        )
    return out


def _nanmin(values: Sequence[float]) -> float:
    """Return the minimum of the finite values, NaN if none.

    Inputs: values (Sequence[float]). Outputs: float.
    """
    ok = [v for v in values if math.isfinite(v)]
    return min(ok) if ok else math.nan


def _nanmax(values: Sequence[float]) -> float:
    """Return the maximum of the finite values, NaN if none.

    Inputs: values (Sequence[float]). Outputs: float.
    """
    ok = [v for v in values if math.isfinite(v)]
    return max(ok) if ok else math.nan


# ---------------------------------------------------------------------------------------
# S3 design maps.
# ---------------------------------------------------------------------------------------
def _diagonal(nx: int, ny: int) -> list[tuple[int, int]]:
    """Return grid index pairs along the diagonal of an nx by ny grid.

    Inputs: nx, ny (int). Outputs: list of (i, j), ``min(nx, ny)`` pairs from corner to
    corner.
    """
    n = min(nx, ny)
    if n == 1:
        return [(0, 0)]
    return [(round(k * (nx - 1) / (n - 1)), round(k * (ny - 1) / (n - 1))) for k in range(n)]


MAP_ASSEMBLY_ABSORPTANCE: float = 0.70  # baseline black anodize, held fixed in map iv


def _grid_items(
    xs: Sequence[float],
    ys: Sequence[float],
    make: Callable[[float, float, Corner], CaseSpec],
    x_name: str,
    y_name: str,
    s: Settings,
) -> list[LabeledSpec]:
    """Return the labeled cases of a two-dimensional map.

    Inputs: xs, ys (Sequence[float]); make (Callable), builds the case of one point and
    corner; x_name, y_name (str); s (Settings).
    Outputs: list[LabeledSpec]: every point at the nominal corner, plus the diagonal at
    the cold and hot corners (when the run uses more than one corner).
    """
    out: list[LabeledSpec] = []
    for x in xs:
        for y in ys:
            out.append(LabeledSpec(make(x, y, CORNER_NOMINAL), x_name, _fmt(x), y_name, _fmt(y)))
    if len(s.corners) > 1:
        for i, j in _diagonal(len(xs), len(ys)):
            for corner in (CORNER_COLD, CORNER_HOT):
                x, y = xs[i], ys[j]
                out.append(LabeledSpec(make(x, y, corner), x_name, _fmt(x), y_name, _fmt(y)))
    return out


def _fmt(v: float) -> str:
    """Format a number for a value column.

    Inputs: v (float). Outputs: str ("inf" for infinity).
    """
    return "inf" if math.isinf(v) else f"{v:.4g}"


@dataclass(slots=True, frozen=True)
class MapBetas:
    """Governing betas used by the maps.

    Inputs: hot (float), B-HOT worst beta of the baseline; cold (float), C-COLD worst beta
    of the baseline; hot_by_finish (tuple[tuple[str, float], ...]), B-HOT worst beta of
    each kickplate finish.
    """

    hot: float
    cold: float
    hot_by_finish: tuple[tuple[str, float], ...]


def map_betas(s: Settings, executor: Executor | None) -> MapBetas:
    """Find the governing betas of the maps by steady scans at the nominal corner.

    Inputs: s (Settings); executor. Outputs: MapBetas.
    """
    by_fin: list[tuple[str, float]] = []
    for fin in KICKPLATE_FINISHES if not s.quick else ("az93",):
        d = replace(
            BASELINE,
            cfg=replace(BASELINE.cfg, port_kickplate_finish=fin, starboard_kickplate_finish=fin),
        )
        by_fin.append((fin, worst_beta(d, CASE_B_HOT, CORNER_NOMINAL, s, executor)))
    hot = dict(by_fin)["az93"]
    cold = worst_beta(BASELINE, CASE_C_COLD, CORNER_NOMINAL, s, executor)
    return MapBetas(hot, cold, tuple(by_fin))


def design_maps(s: Settings, executor: Executor | None = None) -> list[ResultRow]:
    """S3: two-dimensional design maps at the governing beta and nominal corner.

    Inputs: s (Settings); executor.
    Outputs: list[ResultRow], studies S3i .. S3vi, limited nodes (all limit kinds).
    Notes:
        i: B-HOT, camera strap end-to-end conductance against imaging minutes per orbit.
        ii: B-HOT, exposed plate area against imaging minutes, per kickplate finish (variable
            ``kickplate_finish`` is recorded in the design column), each finish at its own
            worst beta.
        iii: kickplate absorptance against emittance (both kickplates, ``fixed`` finish,
            the same value new and aged and at every corner), B-HOT and C-COLD.
        iv: imaging assembly emittance against cavity emittance at a fixed absorptance
            of 0.70 (the baseline black anodize), B-HOT and C-COLD.
        v: plate-to-facility conductance against facility temperature, B-HOT and C-COLD.
        vi: off-facility, plate-to-tray conductance against tray finish (steady,
            unpowered), at the baseline coldest and warm-extreme axis-aligned point found
            with the default tray; one adiabatic reference point per side.
        Powered maps are cyclic; the cold and hot corners run along the grid diagonal.
    """
    mb = map_betas(s, executor)
    q = s.quick
    rows: list[ResultRow] = []
    d0 = BASELINE

    def strap_util(g: float, u: float, c: Corner) -> CaseSpec:
        """Return the S3i case of one point."""
        d = replace(d0, cfg=replace(d0.cfg, camera_strap_g_w_per_k=g), hot_schedule=hot_schedule(u))
        return b_hot_spec(d, c, mb.hot)

    straps = (0.08, 0.16, 0.3, 0.5, 1.0, 2.0) if not q else (0.16, 1.0)
    utils = IMAGING_MIN_SWEEP if not q else (IMAGING_MIN_QUARTER, BASELINE_IMAGING_MIN)
    items = _grid_items(
        straps, utils, strap_util, "camera_strap_g_w_per_k", "imaging_min_per_orbit", s
    )
    rows.extend(run_specs(executor, items, True, s, "S3i", False, False, 4))

    areas = (0.0, 0.01, 0.02, 0.04, 0.06, PLATE_EXPOSED_MAX_M2) if not q else (0.0, 0.04)
    utils2 = (
        (15.0, IMAGING_MIN_QUARTER, 30.0, BASELINE_IMAGING_MIN, 60.0, math.inf)
        if not q
        else (BASELINE_IMAGING_MIN,)
    )
    for fin, beta_f in mb.hot_by_finish:
        df = replace(
            d0,
            name=fin,
            cfg=replace(d0.cfg, port_kickplate_finish=fin, starboard_kickplate_finish=fin),
        )

        def area_util(
            a: float, u: float, c: Corner, df: NamedDesign = df, b: float = beta_f
        ) -> CaseSpec:
            """Return the S3ii case of one point."""
            d = replace(
                df, cfg=replace(df.cfg, plate_exposed_area_m2=a), hot_schedule=hot_schedule(u)
            )
            return b_hot_spec(d, c, b)

        items = _grid_items(
            areas, utils2, area_util, "plate_exposed_area_m2", "imaging_min_per_orbit", s
        )
        rows.extend(run_specs(executor, items, True, s, "S3ii", False, False, 4))

    a_vals = [float(a) for a in np.linspace(0.05, 0.85, 9)] if not q else [0.1, 0.7]
    e_vals = [float(e) for e in np.linspace(0.55, 0.95, 9)] if not q else [0.6, 0.9]
    asm_e = (0.05, 0.1, 0.3, 0.5, 0.7, 0.9) if not q else (0.1, 0.9)
    mount_g = (0.0, 0.05, 0.3, 1.0, 5.0) if not q else (0.05, 1.0)
    fac_t = (-20.0, 0.0, 15.0, 30.0, 45.0) if not q else (0.0, 30.0)
    for case_name, beta in ((CASE_B_HOT, mb.hot), (CASE_C_COLD, mb.cold)):

        def kick_ae(
            a: float, e: float, c: Corner, cn: str = case_name, b: float = beta
        ) -> CaseSpec:
            """Return the S3iii case of one point."""
            return _on_spec(replace(d0, cfg=_kick_fixed(d0.cfg, a, e)), cn, c, b)

        def asm_cav(
            ea: float, ec: float, c: Corner, cn: str = case_name, b: float = beta
        ) -> CaseSpec:
            """Return the S3iv case of one point."""
            cfg = replace(
                d0.cfg,
                assembly_finish=fixed_finish_name(MAP_ASSEMBLY_ABSORPTANCE, ea),
                cavity_finish=fixed_finish_name(MAP_ASSEMBLY_ABSORPTANCE, ec),
            )
            return _on_spec(replace(d0, cfg=cfg), cn, c, b)

        def mount_fac(
            g: float, t: float, c: Corner, cn: str = case_name, b: float = beta
        ) -> CaseSpec:
            """Return the S3v case of one point."""
            return _with_facility(_on_spec(d0, cn, c, b), g, t)

        for study, xs, ys, make, xn, yn in (
            ("S3iii", a_vals, e_vals, kick_ae, "kickplate_absorptance", "kickplate_emittance"),
            ("S3iv", asm_e, asm_e, asm_cav, "assembly_emittance", "cavity_emittance"),
            ("S3v", mount_g, fac_t, mount_fac, "mount_g_w_per_k", "facility_c"),
        ):
            items = _grid_items(xs, ys, make, xn, yn, s)
            rows.extend(run_specs(executor, items, True, s, study, False, False, 4))

    rows.extend(_tray_map(s, executor))
    return rows


def _kick_fixed(cfg: DesignConfig, a: float, e: float) -> DesignConfig:
    """Return a design with a fixed absorptance and emittance on both kickplates.

    Inputs: cfg (DesignConfig); a, e (float). Outputs: DesignConfig.
    """
    name = fixed_finish_name(a, e)
    return replace(cfg, port_kickplate_finish=name, starboard_kickplate_finish=name)


def _with_facility(spec: CaseSpec, g: float, t_c: float) -> CaseSpec:
    """Return an on-facility case with a new mount conductance and facility temperature.

    Inputs: spec (CaseSpec); g (float), W/K; t_c (float), deg C. Outputs: CaseSpec.
    """
    return replace(
        spec, boundary=replace(spec.boundary, mount_g_w_per_k=g, mount_temp_k=c_to_k(t_c))
    )


def _tray_map(s: Settings, executor: Executor | None) -> list[ResultRow]:
    """Return the S3vi off-facility tray map rows.

    Inputs: s (Settings); executor. Outputs: list[ResultRow] (study S3vi).
    """
    q = s.quick
    d0 = BASELINE
    atts = survey_attitudes(replace(s, n_random=0))
    scan = attitude_survey(
        [(d0.name, d0.cfg)],
        atts,
        s.off_betas,
        [(False, CORNER_NOMINAL), (True, CORNER_NOMINAL)],
        [True],
        s,
        executor,
    )
    ext = off_extremes(scan, d0.name, "tray", CORNER_NOMINAL.name)
    g_vals = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0) if not q else (0.1, 1.0)
    fins = (
        ("clear_anodize", "az93", "black_anodize", "polished_al", "chromate", "vda_tape")
        if not q
        else ("clear_anodize", "black_anodize")
    )
    items: list[LabeledSpec] = []
    tray0 = default_tray()
    for pt, warm in ((ext.cold, False), (ext.warm, True)):
        r = rotation_of(pt.attitude, s)
        base = a_off_spec(d0.name, d0.cfg, CORNER_NOMINAL, pt.beta_deg, r, pt.attitude, warm)
        items.append(LabeledSpec(base, "tray", "none", "", ""))
        for g in g_vals:
            for fin in fins:
                tray = replace(tray0, g_plate_w_per_k=g, finish=fin)
                spec = a_off_spec(
                    d0.name, d0.cfg, CORNER_NOMINAL, pt.beta_deg, r, pt.attitude, warm, tray
                )
                items.append(LabeledSpec(spec, "tray_g_w_per_k", _fmt(g), "tray_finish", fin))
    return run_specs(executor, items, False, s, "S3vi", False, False, 8)


@dataclass(slots=True)
class FinishPointRow:
    """Absorptance and emittance of a named finish, for plotting on the S3iii map.

    Inputs: finish (str); state (str), NEW or AGED; level (str), LOW / NOM / HIGH of the
    absorptance band (emittance at the opposite level for LOW and HIGH, i.e. the cold and
    hot corners); absorptance, emittance (float).
    """

    finish: str
    state: str
    level: str
    absorptance: float
    emittance: float


def finish_points() -> list[FinishPointRow]:
    """Return the named kickplate finishes as points for the absorptance-emittance map.

    Outputs: list[FinishPointRow]: each kickplate candidate, NEW and AGED, at the cold
    corner (low a, high e), nominal and hot corner (high a, low e).
    """
    out: list[FinishPointRow] = []
    for fin in KICKPLATE_FINISHES:
        f = get_finish(fin)
        for state in FinishState:
            band = f.absorptance_new if state is FinishState.NEW else f.absorptance_aged
            for lvl, a, e in (
                ("COLD", band.lo, f.emittance.hi),
                ("NOMINAL", band.nom, f.emittance.nom),
                ("HOT", band.hi, f.emittance.lo),
            ):
                out.append(FinishPointRow(fin, state.value, lvl, a, e))
    return out


# ---------------------------------------------------------------------------------------
# S4 off-facility survey.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class DistRow:
    """One statistic of an off-facility temperature distribution.

    Inputs:
        finish_set, tray, corner (str).
        side (str): "cold" (coldest lens, cold environment) or "hot" (warmest lens, hot
            environment).
        ensemble (str): "attitude_beta" (every attitude and beta, equal weight) or
            "attitude_worst_beta" (per attitude the worst beta).
        statistic (str): min, q05 .. q95 (5 percent steps), median, max, mean, n, or
            ``frac_above_<T>`` (cold side, lens above T deg C) / ``frac_below_<T>`` (hot side).
        value (float).
    """

    finish_set: str
    tray: str
    corner: str
    side: str
    ensemble: str
    statistic: str
    value: float


@dataclass(slots=True)
class TailRow:
    """Face orientation counts of the cold tail of one finish set.

    Inputs: finish_set, tray, corner (str); direction (str): nadir (Earth), zenith (deep
    space) or sun_normal (orbit-normal side the Sun is on); face (str); count (int);
    fraction (float) of the tail; tail_n (int); tail_threshold_c (float), the coldest
    ``COLD_TAIL_FRACTION`` boundary of the attitude-worst-beta lens temperature.
    """

    finish_set: str
    tray: str
    corner: str
    direction: str
    face: str
    count: int
    fraction: float
    tail_n: int
    tail_threshold_c: float


@dataclass(slots=True)
class SwingRow:
    """Cyclic check of the steady off-facility assumption at one point.

    Inputs:
        finish_set, tray, point (str): point is coldest, median or warmest.
        env (str); beta_deg (float); attitude (str).
        steady_lens_c (float): steady lens minimum.
        cyclic_lens_min_c, cyclic_lens_max_c, cyclic_lens_mean_c (float): over the cycle.
        swing_k (float): largest orbit swing of any lens node.
        payload_swing_k (float): largest orbit swing of any payload node.
        converged (bool); orbits (int).
    """

    finish_set: str
    tray: str
    point: str
    env: str
    beta_deg: float
    attitude: str
    steady_lens_c: float
    cyclic_lens_min_c: float
    cyclic_lens_max_c: float
    cyclic_lens_mean_c: float
    swing_k: float
    payload_swing_k: float
    converged: bool
    orbits: int


@dataclass(slots=True)
class SurveyResult:
    """Everything the off-facility survey produces.

    Inputs: runs (list[OffRunRow]); distribution (list[DistRow]); tail (list[TailRow]);
    swing (list[SwingRow]); on_unpowered (list[ResultRow]).
    """

    runs: list[OffRunRow]
    distribution: list[DistRow]
    tail: list[TailRow]
    swing: list[SwingRow]
    on_unpowered: list[ResultRow]


def _quantiles(values: Sequence[float]) -> list[tuple[str, float]]:
    """Return the summary statistics of a sample.

    Inputs: values (Sequence[float]), finite. Outputs: list of (statistic, value).
    """
    arr = np.asarray(values, dtype=np.float64)  # np.ndarray[float64, (n,)]
    out: list[tuple[str, float]] = [("n", float(arr.size))]
    if arr.size == 0:
        return out
    out.append(("min", float(np.min(arr))))
    for p in range(5, 100, 5):
        out.append((f"q{p:02d}", float(np.percentile(arr, p))))
    out.append(("median", float(np.median(arr))))
    out.append(("max", float(np.max(arr))))
    out.append(("mean", float(np.mean(arr))))
    return out


def survey_distribution(runs: Sequence[OffRunRow]) -> list[DistRow]:
    """Build the cumulative distribution tables of the survey.

    Inputs: runs (Sequence[OffRunRow]).
    Outputs: list[DistRow]. Cold side: coldest lens in the cold environment and the
    fraction above -20, -30, -40, -50, -60 C. Hot side: warmest lens in the hot
    environment and the fraction below 60 C.
    """
    out: list[DistRow] = []
    keys = sorted({(r.finish_set, r.tray, r.corner) for r in runs})
    for fs, tray, corner in keys:
        for side, env in (("cold", ENV_COLD.name), ("hot", ENV_HOT.name)):
            sel = [
                r
                for r in runs
                if r.finish_set == fs
                and r.tray == tray
                and r.corner == corner
                and r.env == env
                and r.converged
            ]
            if not sel:
                continue
            cold = side == "cold"
            vals = [r.t_lens_min_c if cold else r.t_lens_max_c for r in sel]
            per_att: dict[str, float] = {}
            for r in sel:
                v = r.t_lens_min_c if cold else r.t_lens_max_c
                cur = per_att.get(r.attitude)
                if cur is None or (v < cur if cold else v > cur):
                    per_att[r.attitude] = v
            for ens, sample in (
                ("attitude_beta", vals),
                ("attitude_worst_beta", list(per_att.values())),
            ):
                for stat, val in _quantiles(sample):
                    out.append(DistRow(fs, tray, corner, side, ens, stat, val))
                arr = np.asarray(sample, dtype=np.float64)  # np.ndarray[float64, (n,)]
                if cold:
                    for th in SURVEY_COLD_THRESHOLDS_C:
                        out.append(
                            DistRow(
                                fs,
                                tray,
                                corner,
                                side,
                                ens,
                                f"frac_above_{th:g}",
                                float(np.mean(arr > th)),
                            )
                        )
                else:
                    th = SURVEY_HOT_THRESHOLD_C
                    out.append(
                        DistRow(
                            fs,
                            tray,
                            corner,
                            side,
                            ens,
                            f"frac_below_{th:g}",
                            float(np.mean(arr < th)),
                        )
                    )
    return out


def survey_cold_tail(runs: Sequence[OffRunRow]) -> list[TailRow]:
    """Describe which faces point at the Earth, deep space and the Sun in the cold tail.

    Inputs: runs (Sequence[OffRunRow]).
    Outputs: list[TailRow] per finish set, tray and corner: the coldest
    ``COLD_TAIL_FRACTION`` of attitudes (attitude-worst-beta ensemble, cold environment).
    """
    out: list[TailRow] = []
    keys = sorted({(r.finish_set, r.tray, r.corner) for r in runs})
    for fs, tray, corner in keys:
        per_att: dict[str, OffRunRow] = {}
        for r in runs:
            if (
                (r.finish_set, r.tray, r.corner) != (fs, tray, corner)
                or r.env != ENV_COLD.name
                or not r.converged
            ):
                continue
            cur = per_att.get(r.attitude)
            if cur is None or r.t_lens_min_c < cur.t_lens_min_c:
                per_att[r.attitude] = r
        if not per_att:
            continue
        ordered = sorted(per_att.values(), key=lambda r: r.t_lens_min_c)
        n_tail = max(1, round(COLD_TAIL_FRACTION * len(ordered)))
        tail = ordered[:n_tail]
        threshold = tail[-1].t_lens_min_c
        for direction in ("nadir", "zenith", "sun_normal"):
            counts: dict[str, int] = {}
            for r in tail:
                face = (
                    r.face_nadir
                    if direction == "nadir"
                    else r.face_zenith
                    if direction == "zenith"
                    else r.face_sun_normal
                )
                counts[face] = counts.get(face, 0) + 1
            for face, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
                out.append(
                    TailRow(fs, tray, corner, direction, face, cnt, cnt / n_tail, n_tail, threshold)
                )
    return out


@dataclass(slots=True, frozen=True)
class SwingTask:
    """One cyclic check of an off-facility steady point.

    Inputs: spec (CaseSpec); point (str); tray (bool); steady_lens_c (float); settings.
    """

    spec: CaseSpec
    point: str
    tray: bool
    steady_lens_c: float
    settings: Settings


def run_swing_task(task: SwingTask) -> SwingRow:
    """Run one cyclic off-facility check.

    Inputs: task (SwingTask). Outputs: SwingRow.
    """
    sol = solve_spec(task.spec, True, task.settings)
    res = sol.result
    nan = math.nan
    lens_min = lens_max = lens_mean = swing = pswing = nan
    orbits = 0
    if isinstance(res, TransientResult) and sol.summary is not None:
        rows = sol.summary.rows
        lens = [r for r in rows if r.node in LENS_NODES]
        lens_min = min(r.min_c for r in lens)
        lens_max = max(r.max_c for r in lens)
        lens_mean = min(r.mean_c for r in lens)
        swing = max(r.max_c - r.min_c for r in lens)
        pswing = max(r.max_c - r.min_c for r in rows)
        orbits = res.orbits_run
    sp = task.spec
    return SwingRow(
        finish_set=sp.design,
        tray="tray" if task.tray else "adiabatic",
        point=task.point,
        env=sp.orbit.env.name,
        beta_deg=sp.orbit.beta_deg,
        attitude=sp.attitude,
        steady_lens_c=task.steady_lens_c,
        cyclic_lens_min_c=lens_min,
        cyclic_lens_max_c=lens_max,
        cyclic_lens_mean_c=lens_mean,
        swing_k=swing,
        payload_swing_k=pswing,
        converged=sol.converged,
        orbits=orbits,
    )


def off_facility_survey(s: Settings, executor: Executor | None = None) -> SurveyResult:
    """S4: unpowered off-facility survey over attitudes, betas and environments.

    Inputs: s (Settings); executor.
    Outputs: SurveyResult.
    Notes:
        - Runs: the 24 axis-aligned plus ``s.n_random`` random attitudes, ``s.off_betas``,
          cold environment at the nominal and cold corners, hot environment at the nominal
          and hot corners, adiabatic mount and default tray, every ``off_finish_sets``
          entry; steady state of the orbit-average loads.
        - Swing check: the baseline set, both mounts, coldest, median and warmest points,
          plus the coldest attitude at beta 0 (longest eclipse), solved cyclic.
        - On-facility unpowered sub-phase: every finish set over the beta grid, cold
          boundary with the cold environment (nominal and cold corners) and hot boundary
          with the hot environment (nominal and hot corners), steady, all nodes.
    """
    sets = off_finish_sets() if not s.quick else off_finish_sets()[:2]
    env_corners: list[tuple[bool, Corner]] = [(False, CORNER_NOMINAL), (True, CORNER_NOMINAL)]
    if len(s.corners) > 1:
        env_corners += [(False, CORNER_COLD), (True, CORNER_HOT)]
    runs = attitude_survey(
        sets, survey_attitudes(s), s.off_betas, env_corners, [False, True], s, executor
    )
    dist = survey_distribution(runs)
    tail = survey_cold_tail(runs)

    swing_tasks: list[SwingTask] = []
    base_name, base_cfg = sets[0]
    tray0 = default_tray()
    for tray in (False, True):
        ext = off_extremes(runs, base_name, "tray" if tray else "adiabatic", CORNER_NOMINAL.name)
        points = [
            ("coldest", ext.cold, False),
            ("median", ext.median, False),
            ("warmest", ext.warm, True),
        ]
        if ext.cold.beta_deg != 0.0 and 0.0 in s.off_betas:
            beta0 = next(
                r
                for r in runs
                if r.finish_set == base_name
                and r.tray == ("tray" if tray else "adiabatic")
                and r.corner == CORNER_NOMINAL.name
                and r.env == ENV_COLD.name
                and r.attitude == ext.cold.attitude
                and r.beta_deg == 0.0
            )
            points.append(("coldest_attitude_beta0", beta0, False))
        for label, pt, warm in points:
            spec = a_off_spec(
                base_name,
                base_cfg,
                CORNER_NOMINAL,
                pt.beta_deg,
                rotation_of(pt.attitude, s),
                pt.attitude,
                warm,
                tray0 if tray else None,
            )
            steady = pt.t_lens_min_c if not warm else pt.t_lens_max_c
            swing_tasks.append(SwingTask(spec, label, tray, steady, s))
    swing = pmap(executor, run_swing_task, swing_tasks)

    items: list[LabeledSpec] = []
    for name, cfg in sets:
        for b in s.betas:
            for hot, corners in (
                (False, (CORNER_NOMINAL, CORNER_COLD)),
                (True, (CORNER_NOMINAL, CORNER_HOT)),
            ):
                for corner in corners if len(s.corners) > 1 else (CORNER_NOMINAL,):
                    items.append(LabeledSpec(on_unpowered_spec(name, cfg, corner, b, hot), "", ""))
    on_rows = run_specs(executor, items, False, s, "S4-on-unpowered", True, False, len(s.betas))
    return SurveyResult(runs, dist, tail, swing, on_rows)


# ---------------------------------------------------------------------------------------
# S5 transients.
# ---------------------------------------------------------------------------------------
def first_crossing_h(t_s: FloatArray, y_c: FloatArray, threshold_c: float, falling: bool) -> float:
    """Return the first time a series crosses a threshold, by linear interpolation.

    Inputs: t_s (FloatArray (T,)); y_c (FloatArray (T,)), deg C; threshold_c (float);
    falling (bool), True to find the first value at or below the threshold, False at or
    above.
    Outputs: float, hours; 0.0 if the first value is already past; NaN if never reached.
    """
    past = y_c <= threshold_c if falling else y_c >= threshold_c  # np.ndarray[bool, (T,)]
    idx = np.flatnonzero(past)
    if idx.size == 0:
        return math.nan
    i = int(idx[0])
    if i == 0:
        return 0.0
    y0, y1 = float(y_c[i - 1]), float(y_c[i])
    t0, t1 = float(t_s[i - 1]), float(t_s[i])
    frac = (threshold_c - y0) / (y1 - y0) if y1 != y0 else 1.0
    return (t0 + frac * (t1 - t0)) / 3600.0


@dataclass(slots=True)
class CooldownRow:
    """Cooldown of the lenses from a warm start in one off-facility attitude.

    Inputs:
        finish_set, tray, corner, point (str): point is coldest or median.
        attitude (str); beta_deg (float).
        start_c (float); hours_to_m20, hours_to_m30, hours_to_m40, hours_to_m50 (float):
            hours until the coldest lens node reaches -20 / -30 / -40 / -50 C (NaN if not
            within the run).
        lens_end_c (float): coldest lens at the end of the run; duration_h (float).
        lens_steady_c (float): steady orbit-average lens minimum (the asymptote).
    """

    finish_set: str
    tray: str
    corner: str
    point: str
    attitude: str
    beta_deg: float
    start_c: float
    hours_to_m20: float
    hours_to_m30: float
    hours_to_m40: float
    hours_to_m50: float
    lens_end_c: float
    duration_h: float
    lens_steady_c: float


@dataclass(slots=True, frozen=True)
class CooldownTask:
    """One cooldown transient.

    Inputs: spec (CaseSpec); point (str); tray (bool); lens_steady_c (float); settings.
    """

    spec: CaseSpec
    point: str
    tray: bool
    lens_steady_c: float
    settings: Settings


def _lens_series(res: TransientResult) -> FloatArray:
    """Return the coldest lens temperature at each output time.

    Inputs: res (TransientResult). Outputs: FloatArray (T,), deg C.
    """
    idx = [res.node_names.index(n) for n in LENS_NODES]
    out: FloatArray = np.min(res.temps_k[:, idx], axis=1) - 273.15
    return out


def run_cooldown_task(task: CooldownTask) -> CooldownRow:
    """Integrate one cooldown from ``COOLDOWN_START_C``.

    Inputs: task (CooldownTask). Outputs: CooldownRow.
    Notes: every diffusion node (tray included) starts at the same temperature; the
    environment repeats each orbit; the run is ``settings.cooldown_h`` long.
    """
    s = task.settings
    case = build_spec(task.spec, s.n_steps)
    start = np.full(len(case.network.nodes), c_to_k(COOLDOWN_START_C))  # (N,)
    res = solve_transient(
        case.network, case.schedule, start, s.cooldown_h * 3600.0, s.transient_dt_s
    )
    lens = _lens_series(res)
    hrs = [first_crossing_h(res.t_s, lens, th, True) for th in COOLDOWN_THRESHOLDS_C]
    sp = task.spec
    return CooldownRow(
        finish_set=sp.design,
        tray="tray" if task.tray else "adiabatic",
        corner=sp.corner.name,
        point=task.point,
        attitude=sp.attitude,
        beta_deg=sp.orbit.beta_deg,
        start_c=COOLDOWN_START_C,
        hours_to_m20=hrs[0],
        hours_to_m30=hrs[1],
        hours_to_m40=hrs[2],
        hours_to_m50=hrs[3],
        lens_end_c=float(lens[-1]),
        duration_h=s.cooldown_h,
        lens_steady_c=task.lens_steady_c,
    )


def cooldown_study(
    s: Settings, executor: Executor | None = None, survey_runs: Sequence[OffRunRow] | None = None
) -> list[CooldownRow]:
    """S5a: off-facility cooldown from 20 C at the coldest and the median attitude.

    Inputs: s (Settings); executor; survey_runs (Sequence[OffRunRow] | None), S4 runs to
    pick the attitudes from; None runs the needed part of the survey here.
    Outputs: list[CooldownRow] for the finish sets BASELINE, ST10, CLEAR_ANODIZE,
    WARM_BIASED, LOW_E_NONRADIATOR, both mounts, nominal and cold corners.
    Notes: the attitudes are chosen per finish set, mount and corner from the cold
    environment runs of the survey (coldest lens; median of the per-attitude worst beta).
    """
    wanted = ("BASELINE", "ST10", "CLEAR_ANODIZE", "WARM_BIASED", "LOW_E_NONRADIATOR")
    sets = [x for x in off_finish_sets() if x[0] in wanted]
    if s.quick:
        sets = sets[:1]
    corners = (CORNER_NOMINAL, CORNER_COLD) if len(s.corners) > 1 else (CORNER_NOMINAL,)
    if survey_runs is None:
        env_corners = [(False, c) for c in corners] + [(True, CORNER_NOMINAL)]
        survey_runs = attitude_survey(
            sets, survey_attitudes(s), s.off_betas, env_corners, [False, True], s, executor
        )
    tray0 = default_tray()
    tasks: list[CooldownTask] = []
    for name, cfg in sets:
        for tray in (False, True):
            for corner in corners:
                ext = _cold_points(survey_runs, name, "tray" if tray else "adiabatic", corner.name)
                for label, pt in (("coldest", ext[0]), ("median", ext[1])):
                    spec = a_off_spec(
                        name,
                        cfg,
                        corner,
                        pt.beta_deg,
                        rotation_of(pt.attitude, s),
                        pt.attitude,
                        False,
                        tray0 if tray else None,
                    )
                    tasks.append(CooldownTask(spec, label, tray, pt.t_lens_min_c, s))
    return pmap(executor, run_cooldown_task, tasks)


def _cold_points(
    rows: Sequence[OffRunRow], fs: str, tray: str, corner: str
) -> tuple[OffRunRow, OffRunRow]:
    """Return the coldest and median cold-environment runs of one selection.

    Inputs: rows; fs, tray, corner (str). Outputs: tuple (coldest, median).
    Notes: median is over attitudes of their coldest beta. Raises ValueError if empty.
    """
    sel = [
        r
        for r in rows
        if r.finish_set == fs
        and r.tray == tray
        and r.corner == corner
        and r.env == ENV_COLD.name
        and r.converged
    ]
    if not sel:
        raise ValueError(f"no cold survey rows for {fs} {tray} {corner}")
    per_att: dict[str, OffRunRow] = {}
    for r in sel:
        cur = per_att.get(r.attitude)
        if cur is None or r.t_lens_min_c < cur.t_lens_min_c:
            per_att[r.attitude] = r
    ordered = sorted(per_att.values(), key=lambda r: r.t_lens_min_c)
    return ordered[0], ordered[len(ordered) // 2]


@dataclass(slots=True)
class PowerOnRow:
    """First power-on on-facility from the unpowered cold state.

    Inputs:
        design, corner (str); beta_deg (float).
        jetson_w (float): constant Jetson power after power-on; instruments off, stowed.
        lens_start_c, motor_start_c, vis_camera_start_c (float): unpowered steady state.
        hours_lens_m20, hours_motor_m20, hours_vis_camera_m5 (float): hours until the
            coldest lens and the motor reach -20 C and the visible camera -5 C (0 if
            already there, NaN if not within the run).
        lens_end_c, motor_end_c, vis_camera_end_c (float); duration_h (float).
    """

    design: str
    corner: str
    beta_deg: float
    jetson_w: float
    lens_start_c: float
    motor_start_c: float
    vis_camera_start_c: float
    hours_lens_m20: float
    hours_motor_m20: float
    hours_vis_camera_m5: float
    lens_end_c: float
    motor_end_c: float
    vis_camera_end_c: float
    duration_h: float


@dataclass(slots=True, frozen=True)
class PowerOnTask:
    """One first power-on transient.

    Inputs: design (NamedDesign); corner (Corner); settings (Settings).
    """

    design: NamedDesign
    corner: Corner
    settings: Settings


def run_power_on_task(task: PowerOnTask) -> PowerOnRow:
    """Integrate the first power-on from the unpowered cold on-facility state.

    Inputs: task (PowerOnTask). Outputs: PowerOnRow.
    Notes: start: steady state of the installed-but-unpowered cold case (stowed) at its
    coldest beta. Then the Jetson runs at ``POWER_ON_JETSON_W`` in sun and eclipse with the
    cameras and motor off and the assembly still stowed, for ``settings.power_on_h``.
    """
    s = task.settings
    d = task.design
    beta = worst_beta_unpowered(d.cfg, task.corner, s)
    cold = on_unpowered_spec(d.name, d.cfg, task.corner, beta, False)
    sol = solve_spec(cold, False, s)
    sched = cold_schedule(POWER_ON_JETSON_W, POWER_ON_JETSON_W)
    on_case = build_spec(replace(cold, schedule=sched), s.n_steps)
    if not isinstance(sol.result, SteadyResult):
        start = np.full(len(on_case.network.nodes), c_to_k(-40.0))  # (N,)
    else:
        start = sol.result.temps_k
    res = solve_transient(
        on_case.network, on_case.schedule, start, s.power_on_h * 3600.0, s.transient_dt_s
    )
    lens = _lens_series(res)
    motor = res.temps_k[:, res.node_names.index(N_STATOR)] - 273.15  # (T,)
    vis = res.temps_k[:, res.node_names.index(N_VIS_CAM)] - 273.15  # (T,)
    return PowerOnRow(
        design=d.name,
        corner=task.corner.name,
        beta_deg=beta,
        jetson_w=POWER_ON_JETSON_W,
        lens_start_c=float(lens[0]),
        motor_start_c=float(motor[0]),
        vis_camera_start_c=float(vis[0]),
        hours_lens_m20=first_crossing_h(res.t_s, lens, POWER_ON_LENS_C, False),
        hours_motor_m20=first_crossing_h(res.t_s, motor, POWER_ON_MOTOR_C, False),
        hours_vis_camera_m5=first_crossing_h(res.t_s, vis, POWER_ON_VIS_CAMERA_C, False),
        lens_end_c=float(lens[-1]),
        motor_end_c=float(motor[-1]),
        vis_camera_end_c=float(vis[-1]),
        duration_h=s.power_on_h,
    )


@dataclass(slots=True)
class HistoryRow:
    """One sample of an orbit history (last converged orbit).

    Inputs: case, design (str); beta_deg (float); t_s (float), from orbit noon; node
    (str); temp_c (float); sunlit (int), 1 outside the umbra; imaging (int), 1 while
    imaging; converged (bool).
    """

    case: str
    design: str
    beta_deg: float
    t_s: float
    node: str
    temp_c: float
    sunlit: int
    imaging: int
    converged: bool


@dataclass(slots=True)
class IntervalRow:
    """One imaging or eclipse interval of an orbit history.

    Inputs: case, design (str); beta_deg (float); kind (str), imaging or eclipse;
    t_start_s, t_end_s (float), from orbit noon; an imaging window centred on noon is
    written as two intervals (start of orbit and end of orbit).
    """

    case: str
    design: str
    beta_deg: float
    kind: str
    t_start_s: float
    t_end_s: float


def windows(schedule: OperatingSchedule | None, beta_deg: float) -> tuple[float, float]:
    """Return the imaging half window and the eclipse half width of an orbit.

    Inputs: schedule (OperatingSchedule | None); beta_deg (float).
    Outputs: tuple (imaging half window s, eclipse half width s), as in
    ``tcs.boundaries``: imaging centred on noon and clipped to the sunlit arc.
    """
    ecl_half = 0.5 * eclipse_fraction(beta_deg, DEFAULT_ALTITUDE_M) * PERIOD_S
    if schedule is None:
        return 0.0, ecl_half
    sun_half = 0.5 * PERIOD_S - ecl_half
    img = min(0.5 * 60.0 * schedule.imaging_min_per_orbit, sun_half)
    return img, ecl_half


@dataclass(slots=True, frozen=True)
class HistoryTask:
    """One orbit history.

    Inputs: spec (CaseSpec); settings (Settings).
    """

    spec: CaseSpec
    settings: Settings


def run_history_task(task: HistoryTask) -> tuple[list[HistoryRow], list[IntervalRow]]:
    """Solve one cyclic case and return its downsampled last orbit and its intervals.

    Inputs: task (HistoryTask). Outputs: tuple (history rows, interval rows).
    """
    sp = task.spec
    sol = solve_spec(sp, True, task.settings)
    img, ecl = windows(sp.schedule, sp.orbit.beta_deg)
    beta = sp.orbit.beta_deg
    iv: list[IntervalRow] = []
    if img > 0.0:
        iv.append(IntervalRow(sp.case, sp.design, beta, "imaging", 0.0, img))
        iv.append(IntervalRow(sp.case, sp.design, beta, "imaging", PERIOD_S - img, PERIOD_S))
    if ecl > 0.0:
        iv.append(
            IntervalRow(
                sp.case, sp.design, beta, "eclipse", 0.5 * PERIOD_S - ecl, 0.5 * PERIOD_S + ecl
            )
        )
    hist: list[HistoryRow] = []
    res = sol.result
    if not isinstance(res, TransientResult):
        return hist, iv
    step = max(1, math.ceil(res.t_s.size / HISTORY_POINTS))
    payload = set(sol.case.payload_nodes)
    for i in range(0, res.t_s.size, step):
        t = float(res.t_s[i])
        sunlit = abs(t - 0.5 * PERIOD_S) >= ecl or ecl == 0.0
        imaging = sunlit and img > 0.0 and min(t, PERIOD_S - t) <= img
        for j, name in enumerate(res.node_names):
            if name in payload:
                hist.append(
                    HistoryRow(
                        sp.case,
                        sp.design,
                        beta,
                        t,
                        name,
                        float(res.temps_k[i, j]) - 273.15,
                        int(sunlit),
                        int(imaging),
                        sol.converged,
                    )
                )
    return hist, iv


@dataclass(slots=True)
class FlowRow:
    """Orbit-average of one named heat flow of a solved case.

    Inputs: case, design, corner (str); beta_deg (float); flow (str), a key of
    ``tcs.boundaries.heat_flows``; q_mean_w, q_min_w, q_max_w (float); converged (bool).
    """

    case: str
    design: str
    corner: str
    beta_deg: float
    flow: str
    q_mean_w: float
    q_min_w: float
    q_max_w: float
    converged: bool


def run_flow_task(task: HistoryTask) -> list[FlowRow]:
    """Solve one cyclic case and return the orbit-average heat-flow breakdown.

    Inputs: task (HistoryTask). Outputs: list[FlowRow] (trapezoid time mean), plus the
    flows ``power:internal`` and ``env:absorbed`` (orbit-average loads).
    """
    sp = task.spec
    sol = solve_spec(sp, True, task.settings)
    res = sol.result
    if not isinstance(res, TransientResult):
        return [
            FlowRow(
                sp.case,
                sp.design,
                sp.corner.name,
                sp.orbit.beta_deg,
                "failed",
                math.nan,
                math.nan,
                math.nan,
                False,
            )
        ]
    case = sol.case
    samples = [
        heat_flows(case, res.temps_k[i], tuple(bool(x) for x in res.switch_on[i]))
        for i in range(res.t_s.size)
    ]
    names = list(samples[0])
    t = res.t_s
    out: list[FlowRow] = []
    for nm in names:
        y = np.array([smp[nm] for smp in samples])  # np.ndarray[float64, (T,)]
        mean = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)) / (t[-1] - t[0]))
        out.append(
            FlowRow(
                sp.case,
                sp.design,
                sp.corner.name,
                sp.orbit.beta_deg,
                nm,
                mean,
                float(np.min(y)),
                float(np.max(y)),
                sol.converged,
            )
        )
    env_mean = float(np.mean(np.sum(case.env_loads_w, axis=1)))
    out.append(
        FlowRow(
            sp.case,
            sp.design,
            sp.corner.name,
            sp.orbit.beta_deg,
            "power:internal",
            case.internal_power_w,
            case.internal_power_w,
            case.internal_power_w,
            sol.converged,
        )
    )
    out.append(
        FlowRow(
            sp.case,
            sp.design,
            sp.corner.name,
            sp.orbit.beta_deg,
            "env:absorbed",
            env_mean,
            env_mean,
            env_mean,
            sol.converged,
        )
    )
    fh = facility_heat(case, res)
    out.append(
        FlowRow(
            sp.case,
            sp.design,
            sp.corner.name,
            sp.orbit.beta_deg,
            "facility:conducted_mean",
            fh.conducted_mean_w,
            fh.conducted_mean_w,
            fh.conducted_mean_w,
            sol.converged,
        )
    )
    return out


@dataclass(slots=True)
class TransientResultSet:
    """Everything the transient study produces.

    Inputs: cooldown (list[CooldownRow]); power_on (list[PowerOnRow]); history
    (list[HistoryRow]); intervals (list[IntervalRow]); flows (list[FlowRow]).
    """

    cooldown: list[CooldownRow]
    power_on: list[PowerOnRow]
    history: list[HistoryRow]
    intervals: list[IntervalRow]
    flows: list[FlowRow]


def transients(
    s: Settings, executor: Executor | None = None, survey_runs: Sequence[OffRunRow] | None = None
) -> TransientResultSet:
    """S5: cooldown, first power-on, orbit histories and heat-flow breakdowns.

    Inputs: s (Settings); executor; survey_runs (Sequence[OffRunRow] | None), see
    ``cooldown_study``.
    Outputs: TransientResultSet.
    Notes: (b) power-on and (c) histories for BASELINE and BEST; (c) at ``s.history_betas``
    in B-HOT and C-COLD at the nominal corner; (d) heat flows of the baseline B-HOT and
    C-COLD at their worst beta (steady scan), nominal corner.
    """
    cool = cooldown_study(s, executor, survey_runs)
    designs = (BASELINE, design_by_name("BEST"))
    corners = (CORNER_NOMINAL, CORNER_COLD) if len(s.corners) > 1 else (CORNER_NOMINAL,)
    pon = pmap(
        executor, run_power_on_task, [PowerOnTask(d, c, s) for d in designs for c in corners]
    )
    h_tasks = [
        HistoryTask(_on_spec(d, case, CORNER_NOMINAL, b), s)
        for d in designs
        for case in (CASE_B_HOT, CASE_C_COLD)
        for b in s.history_betas
    ]
    hist: list[HistoryRow] = []
    iv: list[IntervalRow] = []
    for h, i in pmap(executor, run_history_task, h_tasks):
        hist.extend(h)
        iv.extend(i)
    f_tasks = [
        HistoryTask(
            _on_spec(
                BASELINE,
                case,
                CORNER_NOMINAL,
                worst_beta(BASELINE, case, CORNER_NOMINAL, s, executor),
            ),
            s,
        )
        for case in (CASE_B_HOT, CASE_C_COLD)
    ]
    flows: list[FlowRow] = []
    for f in pmap(executor, run_flow_task, f_tasks):
        flows.extend(f)
    return TransientResultSet(cool, pon, hist, iv, flows)


# ---------------------------------------------------------------------------------------
# Registry table and summary.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class DesignRow:
    """One registry entry as a table row.

    Inputs: design, description (str); port_kickplate_finish ... motor_outer_finish (str);
    camera_strap_g_w_per_k, jetson_strap_g_w_per_k (float, NaN for the rated default);
    plate_exposed_area_m2 (float); heat_pipe, lens_strap_switch, lens_cover (bool);
    pad_contact (str); mount_g_w_per_k (float); utilization (float, imaging
    minutes over the period; 1 = whole sunlit arc); imaging_min_per_orbit (float); jetson_imaging_w,
    jetson_idle_sun_w, jetson_eclipse_hot_w (float), hot schedule; jetson_cold_sun_w,
    jetson_cold_eclipse_w (float), cold schedule.
    """

    design: str
    description: str
    port_kickplate_finish: str
    starboard_kickplate_finish: str
    backstop_finish: str
    edge_finish: str
    cover_finish: str
    plate_finish: str
    cavity_finish: str
    assembly_finish: str
    jetson_outer_finish: str
    motor_outer_finish: str
    camera_strap_g_w_per_k: float
    jetson_strap_g_w_per_k: float
    plate_exposed_area_m2: float
    heat_pipe: bool
    lens_strap_switch: bool
    lens_cover: bool
    pad_contact: str
    mount_g_w_per_k: float
    utilization: float
    imaging_min_per_orbit: float
    jetson_imaging_w: float
    jetson_idle_sun_w: float
    jetson_eclipse_hot_w: float
    jetson_cold_sun_w: float
    jetson_cold_eclipse_w: float


def utilization_of(schedule: OperatingSchedule) -> float:
    """Return the utilization of a schedule.

    Inputs: schedule (OperatingSchedule). Outputs: float, imaging minutes over the
    period (1.0 for the whole sunlit arc).
    """
    if math.isinf(schedule.imaging_min_per_orbit):
        return 1.0
    return schedule.imaging_min_per_orbit / PERIOD_MIN


def design_rows(designs: Sequence[NamedDesign]) -> list[DesignRow]:
    """Return the registry as table rows.

    Inputs: designs (Sequence[NamedDesign]). Outputs: list[DesignRow].
    """
    out: list[DesignRow] = []
    for d in designs:
        c = d.cfg
        h = d.hot_schedule
        k = d.cold_schedule
        out.append(
            DesignRow(
                d.name,
                d.description,
                c.port_kickplate_finish,
                c.starboard_kickplate_finish,
                c.backstop_finish,
                c.edge_finish,
                c.cover_finish,
                c.plate_finish,
                c.cavity_finish,
                c.assembly_finish,
                c.jetson_outer_finish,
                c.motor_outer_finish,
                math.nan if c.camera_strap_g_w_per_k is None else c.camera_strap_g_w_per_k,
                math.nan if c.jetson_strap_g_w_per_k is None else c.jetson_strap_g_w_per_k,
                c.plate_exposed_area_m2,
                c.heat_pipe,
                c.lens_strap_switch,
                c.lens_cover,
                c.pad_contact.value,
                d.mount_g_w_per_k,
                utilization_of(h),
                h.imaging_min_per_orbit,
                h.jetson_imaging_w,
                h.jetson_idle_sun_w,
                h.jetson_eclipse_w,
                k.jetson_idle_sun_w,
                k.jetson_eclipse_w,
            )
        )
    return out


def _r(v: float) -> float | None:
    """Round a float for the JSON summary; NaN becomes None.

    Inputs: v (float). Outputs: float | None.
    """
    return None if not math.isfinite(v) else round(v, 2)


def summary_matrix(summ: Sequence[DesignSummaryRow]) -> dict[str, dict[str, dict[str, object]]]:
    """Return the headline matrix numbers per design and case.

    Inputs: summ (Sequence[DesignSummaryRow]).
    Outputs: nested dict design -> case -> {nominal worst margin, node, limit, beta,
    temperature, corner range of the worst margin, heat into the facility, lens range}.
    """
    out: dict[str, dict[str, dict[str, object]]] = {}
    for r in summ:
        if r.corner != CORNER_NOMINAL.name:
            continue
        peers = [p for p in summ if p.design == r.design and p.case == r.case]
        margins = [p.worst_margin_c for p in peers if math.isfinite(p.worst_margin_c)]
        out.setdefault(r.design, {})[r.case] = {
            "worst_margin_c": _r(r.worst_margin_c),
            "governing_node": r.governing_node,
            "governing_limit": r.governing_limit,
            "governing_beta_deg": _r(r.governing_beta_deg),
            "governing_attitude": r.governing_attitude,
            "governing_temp_c": _r(r.governing_temp_c),
            "corner_margin_range_c": [_r(min(margins)), _r(max(margins))] if margins else None,
            "corner_governing_nodes": {p.corner: p.governing_node for p in peers},
            "q_facility_conducted_w": _r(r.q_facility_conducted_w),
            "q_facility_total_w": _r(r.q_facility_total_w),
            "q_facility_conducted_max_w": _r(r.q_facility_conducted_max_w),
            "lens_min_c": _r(r.lens_min_c),
            "lens_max_c": _r(r.lens_max_c),
            "n_nonconverged_all_corners": sum(p.n_nonconverged for p in peers),
        }
    return out


def summary_survey(dist: Sequence[DistRow]) -> dict[str, dict[str, object]]:
    """Return the headline off-facility numbers per finish set, mount and corner.

    Inputs: dist (Sequence[DistRow]).
    Outputs: dict "<set>|<tray>|<corner>" -> {cold: {min, median, max, fractions},
    hot: {...}} for the attitude-worst-beta ensemble.
    """
    out: dict[str, dict[str, object]] = {}
    want = {"min", "median", "max", "n"}
    for r in dist:
        if r.ensemble != "attitude_worst_beta":
            continue
        if r.statistic in want or r.statistic.startswith("frac_"):
            key = f"{r.finish_set}|{r.tray}|{r.corner}"
            side = out.setdefault(key, {}).setdefault(r.side, {})
            assert isinstance(side, dict)
            side[r.statistic] = (
                round(r.value, 3) if r.statistic.startswith("frac_") else _r(r.value)
            )
    return out


def summary_ranking(rank: Sequence[RankRow], top: int) -> dict[str, list[dict[str, object]]]:
    """Return the top sensitivities per case.

    Inputs: rank (Sequence[RankRow]); top (int). Outputs: dict case -> list of entries.
    """
    out: dict[str, list[dict[str, object]]] = {}
    for r in rank:
        if r.rank <= top:
            out.setdefault(r.case, []).append(
                {
                    "rank": r.rank,
                    "variable": r.variable,
                    "max_abs_delta_c": _r(r.max_abs_delta_c),
                    "node": r.node,
                    "value": r.value,
                    "delta_c": _r(r.delta_c),
                }
            )
    return out


def nonconverged(rows: Sequence[ResultRow]) -> list[str]:
    """List the distinct cases of rows that did not converge.

    Inputs: rows (Sequence[ResultRow]). Outputs: list[str], sorted identifiers.
    """
    ids = {
        f"{r.study}|{r.case}|{r.design}|{r.corner}|beta{r.beta_deg:g}|{r.attitude}|{r.variable}={r.value}|{r.variable2}={r.value2}"
        for r in rows
        if not r.converged
    }
    return sorted(ids)
