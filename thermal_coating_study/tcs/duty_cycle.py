"""S7 duty-cycle transients: imaging patterns, sustainable duty cycle, cold power, start-up.

Duty cycle (INPUTS 2.2, GIVEN): the fraction of time the instrument runs at full power
(imaging: Jetson 25 W, cameras 5 W each, motor 10 W, EPS loss); the rest of the time the
payload is idle (Jetson at the schedule's idle or eclipse power, cameras and motor off).
It is a design parameter swept from 0 to 1. Pure apart from the optional process pool.

Non-obvious points:
- Patterns (``Pattern``). ONE: one window of ``duty * P`` per orbit centred on orbit
  noon. TWO, FOUR: the same imaging time split into 2 or 4 equal windows centred in 2 or
  4 equal parts of the sunlit arc. ALT2: full imaging every second orbit, i.e. one window
  of ``2 duty P`` centred on noon of the first orbit of a two-orbit period and nothing in
  the second. The load schedule and the cyclic solution use the true pattern period
  (``P`` or ``2 P``).
- Imaging never runs in eclipse (GIVEN). A duty cycle fits when every window fits inside
  its share of the sunlit arc ``S = P (1 - f_ecl)``: ``duty <= S / P`` (ONE, TWO, FOUR)
  or ``duty <= S / (2 P)`` (ALT2). Duty sweeps solve only fitting duty cycles plus the
  largest fitting value; a requested duty that does not fit is clipped (``duty_actual``)
  and flagged ``fits = False`` (only the plotting histories use clipped runs).
- The schedule is built here (``duty_case``) from the environment-only case of
  ``tcs.boundaries.build_case`` and ``tcs.payload.power_by_node``: power steps are two
  samples ``2 POWER_STEP_HALF_WIDTH_S`` apart, as in ``tcs.boundaries``.
- Largest sustainable duty cycle (``sustainable_duty``): per design, corner, beta and
  pattern, the largest duty cycle at which every limited node stays inside its hot
  operating limit, found by linear interpolation of the worst hot margin between the
  solved duty cycles (10 percent steps, refined to 2.5 percent around the first
  crossing), capped at the largest fitting duty. ``limited_by`` says which bound acts.
- Cold case: C-COLD boundary, cold environment, new finishes; the instrument off is the
  cyclic state at duty 0 (the limit of many orbits). The smallest Jetson power keeping a
  node above a temperature is interpolated on the orbit minimum against a constant
  Jetson power (sun and eclipse equal). Warm-up time: from eclipse exit until the
  visible camera reaches its -5 C turn-on in the last cyclic orbit.
- Start-up: from the idle cyclic state the 50 percent ONE pattern is switched on and a
  plain transient runs ``startup_orbits``; an orbit counts as settled when every later
  orbit maximum of every limited node is within ``SETTLE_TOL_K`` of the cyclic maximum.
"""

import enum
import math
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace

import numpy as np

from .boundaries import (
    POWER_STEP_HALF_WIDTH_S,
    CaseModel,
    OperatingSchedule,
    build_case,
    facility_heat,
    summarize,
)
from .env import DEFAULT_ALTITUDE_M, eclipse_fraction
from .network import steady_loads
from .payload import LENS_NODES, LIMITS, N_STATOR, N_VIS_CAM, build_payload, power_by_node
from .solve import solve_cyclic, solve_transient
from .studies import (
    BETA_GRID,
    CASE_B_HOT,
    CASE_C_COLD,
    PERIOD_S,
    POWER_ON_JETSON_W,
    POWER_ON_LENS_C,
    POWER_ON_MOTOR_C,
    POWER_ON_VIS_CAMERA_C,
    CaseSpec,
    NamedDesign,
    PowerOnRow,
    Settings,
    Side,
    attitude_survey,
    b_hot_spec,
    build_spec,
    c_cold_spec,
    cold_schedule,
    design_registry,
    first_crossing_h,
    full_settings,
    limit_items,
    on_unpowered_spec,
    pmap,
    quick_settings,
    solve_spec,
    survey_attitudes,
    worst_beta_unpowered,
)
from .types import (
    CORNER_COLD,
    CORNER_HOT,
    CORNER_NOMINAL,
    Corner,
    FloatArray,
    LoadSchedule,
    TransientResult,
    c_to_k,
    k_to_c,
)

LENS_SURVIVAL_C: float = -20.0  # GIVEN lens survival
SETTLE_TOL_K: float = 0.1  # start-up: orbit maximum within this of the cyclic maximum
WINNER_NAMES: tuple[str, ...] = (
    "BEST_HOT",
    "BEST_MIN_PLATE",
    "BEST_BALANCED",
    "BEST_STRAP_ASBUILT",
    "BEST_COATINGS_ONLY",
    "BEST_STRAP_0P5",
)
STUDY_HOT = "S7-hot"
STUDY_COLD = "S7-cold"
STUDY_HISTORY = "S7-history"


class Pattern(enum.Enum):
    """Imaging pattern over one pattern period (see the module notes)."""

    ONE = "ONE"
    TWO = "TWO"
    FOUR = "FOUR"
    ALT2 = "ALT2"


@dataclass(slots=True, frozen=True)
class DutySettings:
    """Grids of the duty-cycle study.

    Inputs:
        base (Settings): numerics (``tcs.studies``).
        duty_grid (tuple[float, ...]): coarse duty cycles.
        refine_step (float): refined step around a crossing.
        hot_betas (tuple[float, ...]): hot-case betas besides the governing one.
        corners (tuple[Corner, ...]).
        patterns (tuple[Pattern, ...]): patterns compared at the governing beta.
        cold_betas (tuple[float, ...]): cold-case betas; the governing cold beta is the
            one with the smallest cyclic lens survival margin at the 10 W idle schedule.
        cold_duties (tuple[float, ...]): duty cycles of the cold case (Jetson 10 W idle).
        jetson_levels_w (tuple[float, ...]): constant Jetson powers at duty 0.
        eclipse_levels_w (tuple[float, ...]): eclipse Jetson powers with 10 W in sunlight.
        history_duties (tuple[float, ...]): duty cycles of the saved histories.
        history_betas (tuple[float, ...]): hot betas of the histories (plus governing).
        cold_history_duties (tuple[float, ...]).
        startup_orbits (int): orbits of the start-up transient.
        env_betas (tuple[float, ...]); env_orbits_per_beta (int): environment change.
        designs (tuple[str, ...]): registry names to study (missing names are skipped).
    """

    base: Settings
    duty_grid: tuple[float, ...]
    refine_step: float
    hot_betas: tuple[float, ...]
    corners: tuple[Corner, ...]
    patterns: tuple[Pattern, ...]
    cold_betas: tuple[float, ...]
    cold_duties: tuple[float, ...]
    jetson_levels_w: tuple[float, ...]
    eclipse_levels_w: tuple[float, ...]
    history_duties: tuple[float, ...]
    history_betas: tuple[float, ...]
    cold_history_duties: tuple[float, ...]
    startup_orbits: int
    env_betas: tuple[float, ...]
    env_orbits_per_beta: int
    designs: tuple[str, ...]


def full_duty_settings() -> DutySettings:
    """Return the settings of the full duty-cycle study.

    Outputs: DutySettings.
    """
    return DutySettings(
        base=full_settings(),
        duty_grid=tuple(round(0.1 * k, 10) for k in range(11)),
        refine_step=0.025,
        hot_betas=(0.0, 30.0, -30.0, 60.0, -60.0, 75.0, -75.0),
        corners=(CORNER_COLD, CORNER_NOMINAL, CORNER_HOT),
        patterns=(Pattern.ONE, Pattern.TWO, Pattern.FOUR, Pattern.ALT2),
        cold_betas=(-75.0, -60.0, -45.0, -30.0, 0.0),
        cold_duties=(0.0, 0.1, 0.25, 0.5),
        jetson_levels_w=(0.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0),
        eclipse_levels_w=(15.0, 20.0, 25.0),
        history_duties=(0.25, 0.5, 0.75),
        history_betas=(0.0, 60.0, -60.0, 75.0, -75.0),
        cold_history_duties=(0.0, 0.25, 0.5, 0.75),
        startup_orbits=60,
        env_betas=(0.0, 15.0, 30.0, 45.0, 60.0, 75.0),
        env_orbits_per_beta=10,
        designs=("BASELINE", *WINNER_NAMES),
    )


def quick_duty_settings() -> DutySettings:
    """Return the settings of the tiny test version.

    Outputs: DutySettings (BASELINE only, three duty cycles, one beta, nominal corner).
    """
    return DutySettings(
        base=quick_settings(),
        duty_grid=(0.0, 0.5, 1.0),
        refine_step=0.25,
        hot_betas=(0.0,),
        corners=(CORNER_NOMINAL,),
        patterns=(Pattern.ONE, Pattern.ALT2),
        cold_betas=(-75.0, 0.0),
        cold_duties=(0.0, 0.25),
        jetson_levels_w=(0.0, 10.0, 25.0),
        eclipse_levels_w=(25.0,),
        history_duties=(0.5,),
        history_betas=(0.0,),
        cold_history_duties=(0.0,),
        startup_orbits=3,
        env_betas=(0.0, 75.0),
        env_orbits_per_beta=1,
        designs=("BASELINE",),
    )


# ---------------------------------------------------------------------------------------
# Patterns and schedules.
# ---------------------------------------------------------------------------------------
def eclipse_half_s(beta_deg: float) -> float:
    """Return half the eclipse duration.

    Inputs: beta_deg (float). Outputs: float, s.
    """
    return 0.5 * eclipse_fraction(beta_deg, DEFAULT_ALTITUDE_M) * PERIOD_S


def n_orbits(pattern: Pattern) -> int:
    """Return the number of orbits in one pattern period.

    Inputs: pattern (Pattern). Outputs: int (2 for ALT2, else 1).
    """
    return 2 if pattern is Pattern.ALT2 else 1


def max_fitting_duty(pattern: Pattern, beta_deg: float) -> float:
    """Return the largest duty cycle whose windows fit in the sunlit arc.

    Inputs: pattern (Pattern); beta_deg (float). Outputs: float, 0 to 1.
    """
    sunlit = PERIOD_S - 2.0 * eclipse_half_s(beta_deg)
    return sunlit / (n_orbits(pattern) * PERIOD_S)


@dataclass(slots=True, frozen=True)
class Windows:
    """Imaging windows of one pattern period.

    Inputs: windows (tuple[tuple[float, float], ...]): (start, length) in s, start in
    [0, period); period_s (float); fits (bool); duty_actual (float); max_fit (float).
    """

    windows: tuple[tuple[float, float], ...]
    period_s: float
    fits: bool
    duty_actual: float
    max_fit: float


def imaging_windows(pattern: Pattern, duty: float, beta_deg: float) -> Windows:
    """Return the imaging windows of a pattern at a duty cycle.

    Inputs: pattern (Pattern); duty (float), 0 to 1; beta_deg (float).
    Outputs: Windows; a duty that does not fit is clipped and flagged.
    Notes: windows shorter than four times the power-step half width are dropped.
    """
    p = PERIOD_S
    n_orb = n_orbits(pattern)
    period = n_orb * p
    sunlit = p - 2.0 * eclipse_half_s(beta_deg)
    fit = max_fitting_duty(pattern, beta_deg)
    fits = duty <= fit + 1.0e-9
    n_win = {Pattern.ONE: 1, Pattern.TWO: 2, Pattern.FOUR: 4, Pattern.ALT2: 1}[pattern]
    seg = sunlit / n_win
    length = min(duty * period / n_win, seg)
    if length < 4.0 * POWER_STEP_HALF_WIDTH_S:
        return Windows((), period, fits, 0.0, fit)
    out: list[tuple[float, float]] = []
    for k in range(n_win):
        center = -0.5 * sunlit + (k + 0.5) * seg
        out.append(((center - 0.5 * length) % period, length))
    return Windows(tuple(out), period, fits, n_win * length / period, fit)


def _imaging(t: float, w: Windows) -> bool:
    """Return whether a time lies inside an imaging window.

    Inputs: t (float), s; w (Windows). Outputs: bool.
    """
    return any(((t - st) % w.period_s) < ln for st, ln in w.windows)


def _sunlit(t: float, ecl_half: float) -> bool:
    """Return whether a time is outside the eclipse.

    Inputs: t (float), s from orbit noon; ecl_half (float), s. Outputs: bool.
    """
    return ecl_half == 0.0 or abs((t % PERIOD_S) - 0.5 * PERIOD_S) >= ecl_half


def _steps(w: Windows, ecl_half: float) -> list[float]:
    """Return the sorted, merged load-step times of one pattern period.

    Inputs: w (Windows); ecl_half (float). Outputs: list[float], s in [0, period).
    """
    raw: list[float] = []
    for st, ln in w.windows:
        if ln < w.period_s - 1.0e-6:
            raw.extend([st, (st + ln) % w.period_s])
    if ecl_half > 0.0:
        for k in range(round(w.period_s / PERIOD_S)):
            raw.extend(
                [k * PERIOD_S + 0.5 * PERIOD_S - ecl_half, k * PERIOD_S + 0.5 * PERIOD_S + ecl_half]
            )
    gap = 2.0 * POWER_STEP_HALF_WIDTH_S
    merged: list[float] = []
    for s in sorted(x % w.period_s for x in raw):
        if not merged or s - merged[-1] > gap:
            merged.append(s)
    if len(merged) > 1 and merged[0] + w.period_s - merged[-1] <= gap:
        merged.pop()
    return merged


def duty_case(
    spec: CaseSpec, sched: OperatingSchedule, pattern: Pattern, duty: float, n_steps: int
) -> tuple[CaseModel, Windows]:
    """Build a case with the power of an imaging pattern.

    Inputs: spec (CaseSpec), boundary, orbit, design and corner; sched
    (OperatingSchedule), powers (its ``imaging_min_per_orbit`` is not used); pattern
    (Pattern); duty (float); n_steps (int), flux samples per orbit.
    Outputs: tuple (CaseModel with a periodic schedule of the pattern period, Windows).
    """
    model = build_payload(spec.cfg, spec.corner)
    base = build_case(model, spec.cfg, spec.corner, spec.boundary, spec.orbit, None, n_steps)
    beta = spec.orbit.beta_deg
    w = imaging_windows(pattern, duty, beta)
    ecl = eclipse_half_s(beta)
    p = base.period_s
    n_orb = round(w.period_s / p)
    eps = POWER_STEP_HALF_WIDTH_S
    grid = np.concatenate([base.flux_t_s + k * p for k in range(n_orb)])  # (T n,)
    steps = _steps(w, ecl)
    keep = np.ones(grid.size, dtype=np.bool_)  # np.ndarray[bool, (T n,)]
    for s in steps:
        d = np.abs(grid - s)  # np.ndarray[float64, (T n,)]
        d = np.minimum(d, w.period_s - d)
        keep &= d > 2.0 * eps
    keep[0] = True
    ex_t = [(s + sgn * eps) % w.period_s for s in steps for sgn in (-1.0, 1.0)]
    ex_p = [(s + sgn * 2.0 * eps) % w.period_s for s in steps for sgn in (-1.0, 1.0)]
    times = np.concatenate([grid[keep], np.array(ex_t)])  # np.ndarray[float64, (M,)]
    probes = np.concatenate([grid[keep], np.array(ex_p)])  # np.ndarray[float64, (M,)]
    order = np.argsort(times, kind="stable")
    times, probes = times[order], probes[order]
    uniq = np.append(True, np.diff(times) > 1.0e-6)
    times, probes = times[uniq], probes[uniq]
    tg = np.append(base.flux_t_s, p)  # np.ndarray[float64, (T + 1,)]
    vg = np.vstack([base.env_loads_w, base.env_loads_w[:1]])  # (T + 1, N)
    env = np.empty((times.size, vg.shape[1]))  # np.ndarray[float64, (M, N)]
    for k in range(vg.shape[1]):
        env[:, k] = np.interp(times % p, tg, vg[:, k])
    names = [n.name for n in base.network.nodes]
    idx = {nm: i for i, nm in enumerate(names)}
    cache: dict[tuple[bool, bool], FloatArray] = {}
    p_only = np.zeros_like(env)  # np.ndarray[float64, (M, N)]
    for m, t in enumerate(probes):
        sun = _sunlit(float(t), ecl)
        key = (sun and _imaging(float(t), w), sun)
        row = cache.get(key)
        if row is None:
            row = np.zeros(len(names))  # np.ndarray[float64, (N,)]
            for node, watts in power_by_node(model, sched.power(key[0], key[1])).items():
                row[idx[node]] += watts
            cache[key] = row
        p_only[m] = row
    load = LoadSchedule(t_s=times, q_w=env + p_only, period_s=w.period_s)
    p_avg = float(np.sum(steady_loads(LoadSchedule(t_s=times, q_w=p_only, period_s=w.period_s))))
    case = replace(
        base,
        name=f"{base.name}_{pattern.value}_d{duty:g}",
        schedule=load,
        steady_loads_w=steady_loads(load),
        internal_power_w=p_avg,
        period_s=w.period_s,
    )
    return case, w


# ---------------------------------------------------------------------------------------
# Runs.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class DutySpec:
    """One duty-cycle run.

    Inputs: design (NamedDesign); case (str), CASE_B_HOT or CASE_C_COLD; corner (Corner);
    beta_deg (float); pattern (Pattern); duty (float); jetson_sun_w, jetson_eclipse_w
    (float), idle Jetson powers (cold case; the hot case uses the design schedule);
    study (str); history (bool), keep the full last period.
    """

    design: NamedDesign
    case: str
    corner: Corner
    beta_deg: float
    pattern: Pattern
    duty: float
    jetson_sun_w: float
    jetson_eclipse_w: float
    study: str
    history: bool


@dataclass(slots=True)
class DutyRow:
    """One node and limit of one duty-cycle run.

    Inputs:
        study, case, design, corner (str); beta_deg (float); pattern (str).
        duty (float): requested duty cycle; duty_actual (float): after clipping.
        fits (bool): the requested duty fits the sunlit arc; max_fitting_duty (float).
        jetson_sun_w, jetson_eclipse_w (float): idle Jetson powers.
        node (str); t_min_c, t_max_c, t_mean_c (float) over the pattern period.
        limit_kind (str); limit_c (float); margin_c (float), raw, positive inside.
        time_outside_limit_s (float): time per pattern period above a hot limit or below a
            cold limit.
        period_s (float): pattern period.
        q_facility_conducted_w, q_facility_total_w (float): mean heat into the facility.
        warmup_after_eclipse_s (float): cold case: time from eclipse exit until the
            visible camera reaches -5 C (0 if already there, NaN if never or no eclipse).
        orbits_run (int): pattern periods integrated; converged (bool).
    """

    study: str
    case: str
    design: str
    corner: str
    beta_deg: float
    pattern: str
    duty: float
    duty_actual: float
    fits: bool
    max_fitting_duty: float
    jetson_sun_w: float
    jetson_eclipse_w: float
    node: str
    t_min_c: float
    t_max_c: float
    t_mean_c: float
    limit_kind: str
    limit_c: float
    margin_c: float
    time_outside_limit_s: float
    period_s: float
    q_facility_conducted_w: float
    q_facility_total_w: float
    warmup_after_eclipse_s: float
    orbits_run: int
    converged: bool


@dataclass(slots=True)
class DutyHistoryRow:
    """One sample of a saved last pattern period.

    Inputs: case, design, corner (str); beta_deg (float); pattern (str); duty,
    duty_actual (float); t_s (float), from orbit noon; node (str); temp_c (float);
    sunlit, imaging (int); converged (bool).
    """

    case: str
    design: str
    corner: str
    beta_deg: float
    pattern: str
    duty: float
    duty_actual: float
    t_s: float
    node: str
    temp_c: float
    sunlit: int
    imaging: int
    converged: bool


@dataclass(slots=True)
class DutyIntervalRow:
    """One imaging or eclipse interval of a saved history.

    Inputs: case, design (str); beta_deg (float); pattern (str); duty (float); kind (str),
    imaging or eclipse; t_start_s, t_end_s (float), inside [0, period] (a window that
    wraps over the period end is written as two intervals).
    """

    case: str
    design: str
    beta_deg: float
    pattern: str
    duty: float
    kind: str
    t_start_s: float
    t_end_s: float


@dataclass(slots=True)
class DutyResult:
    """Rows of one duty run.

    Inputs: rows (list[DutyRow]); history (list[DutyHistoryRow]); intervals
    (list[DutyIntervalRow]).
    """

    rows: list[DutyRow]
    history: list[DutyHistoryRow]
    intervals: list[DutyIntervalRow]


def _spec_of(item: DutySpec) -> tuple[CaseSpec, OperatingSchedule]:
    """Return the case and the power schedule of a duty run.

    Inputs: item (DutySpec). Outputs: tuple (CaseSpec, OperatingSchedule).
    """
    if item.case == CASE_B_HOT:
        return b_hot_spec(item.design, item.corner, item.beta_deg), item.design.hot_schedule
    sched = replace(
        item.design.cold_schedule,
        jetson_idle_sun_w=item.jetson_sun_w,
        jetson_eclipse_w=item.jetson_eclipse_w,
    )
    return c_cold_spec(item.design, item.corner, item.beta_deg), sched


def _time_outside(t: FloatArray, y_c: FloatArray, limit_c: float, hot: bool) -> float:
    """Return the time a series spends outside a limit (trapezoid on the indicator).

    Inputs: t (FloatArray (T,)); y_c (FloatArray (T,)), deg C; limit_c (float); hot
    (bool). Outputs: float, s.
    """
    out = (y_c > limit_c) if hot else (y_c < limit_c)  # np.ndarray[bool, (T,)]
    f = out.astype(np.float64)
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(t)))


def _warmup_s(t: FloatArray, vis_c: FloatArray, ecl_half: float) -> float:
    """Return the time from eclipse exit until the visible camera reaches turn-on.

    Inputs: t (FloatArray (T,)), s over one orbit; vis_c (FloatArray (T,)); ecl_half
    (float). Outputs: float, s (0 if already warm at exit, NaN if never or no eclipse).
    """
    if ecl_half <= 0.0:
        return math.nan
    t_exit = 0.5 * PERIOD_S + ecl_half
    rel = (t - t_exit) % PERIOD_S  # np.ndarray[float64, (T,)]
    order = np.argsort(rel)
    rel, vis = rel[order], vis_c[order]
    if vis[0] >= POWER_ON_VIS_CAMERA_C:
        return 0.0
    hit = np.flatnonzero(vis >= POWER_ON_VIS_CAMERA_C)
    if hit.size == 0:
        return math.nan
    i = int(hit[0])
    y0, y1 = float(vis[i - 1]), float(vis[i])
    frac = (POWER_ON_VIS_CAMERA_C - y0) / (y1 - y0) if y1 != y0 else 1.0
    return float(rel[i - 1] + frac * (rel[i] - rel[i - 1]))


def run_duty(item: DutySpec, s: Settings) -> DutyResult:
    """Solve one duty-cycle run (cyclic over the pattern period).

    Inputs: item (DutySpec); s (Settings). Outputs: DutyResult.
    Notes: ``s.max_orbits`` counts orbits; for a two-orbit pattern half as many periods
    are allowed. Hot runs give hot-limit rows; cold runs give survival and turn-on rows.
    """
    spec, sched = _spec_of(item)
    case, w = duty_case(spec, sched, item.pattern, item.duty, s.n_steps)
    periods = max(2, s.max_orbits // n_orbits(item.pattern))
    nan = math.nan
    try:
        res: TransientResult | None = solve_cyclic(
            case.network, case.schedule, s.dt_s, s.tol_k, periods
        )
    except RuntimeError:
        res = None
    side = Side.HOT if item.case == CASE_B_HOT else Side.COLD
    rows: list[DutyRow] = []
    hist: list[DutyHistoryRow] = []
    ivs: list[DutyIntervalRow] = []
    ecl = eclipse_half_s(item.beta_deg)
    converged = res is not None and res.converged
    q_c = q_t = warm = nan
    temps: dict[str, tuple[float, float, float]] = {}
    series: dict[str, FloatArray] = {}
    if res is not None:
        summ = summarize(case, res)
        temps = {r.node: (r.min_c, r.max_c, r.mean_c) for r in summ.rows}
        fh = facility_heat(case, res)
        q_c, q_t = fh.conducted_mean_w, fh.total_mean_w
        for j, nm in enumerate(res.node_names):
            series[nm] = res.temps_k[:, j] - 273.15
        if side is Side.COLD:
            one = res.t_s <= PERIOD_S + 1.0e-9
            warm = _warmup_s(res.t_s[one], series[N_VIS_CAM][one], ecl)
    for node in LIMITS:
        for kind, lim in limit_items(node, side, False):
            t_min, t_max, t_mean = temps.get(node, (nan, nan, nan))
            margin = lim - t_max if side is Side.HOT else t_min - lim
            outside = (
                _time_outside(res.t_s, series[node], lim, side is Side.HOT)
                if res is not None
                else nan
            )
            rows.append(
                DutyRow(
                    item.study,
                    item.case,
                    item.design.name,
                    item.corner.name,
                    item.beta_deg,
                    item.pattern.value,
                    item.duty,
                    w.duty_actual,
                    w.fits,
                    w.max_fit,
                    sched.jetson_idle_sun_w,
                    sched.jetson_eclipse_w,
                    node,
                    t_min,
                    t_max,
                    t_mean,
                    kind,
                    lim,
                    margin,
                    outside,
                    w.period_s,
                    q_c,
                    q_t,
                    warm,
                    0 if res is None else res.orbits_run,
                    converged,
                )  # fmt: skip
            )
    if item.history and res is not None:
        payload = set(case.payload_nodes)
        for i, t in enumerate(res.t_s):
            tt = float(t)
            sun = _sunlit(tt, ecl)
            img = sun and _imaging(tt, w)
            for nm in res.node_names:
                if nm in payload:
                    hist.append(
                        DutyHistoryRow(
                            item.case,
                            item.design.name,
                            item.corner.name,
                            item.beta_deg,
                            item.pattern.value,
                            item.duty,
                            w.duty_actual,
                            tt,
                            nm,
                            float(series[nm][i]),
                            int(sun),
                            int(img),
                            converged,
                        )  # fmt: skip
                    )
        for st, ln in w.windows:
            end = st + ln
            parts = [(st, min(end, w.period_s))] + (
                [(0.0, end - w.period_s)] if end > w.period_s else []
            )
            for a, b in parts:
                ivs.append(
                    DutyIntervalRow(
                        item.case,
                        item.design.name,
                        item.beta_deg,
                        item.pattern.value,
                        item.duty,
                        "imaging",
                        a,
                        b,
                    )
                )
        if ecl > 0.0:
            for k in range(n_orbits(item.pattern)):
                c0 = k * PERIOD_S + 0.5 * PERIOD_S
                ivs.append(
                    DutyIntervalRow(
                        item.case,
                        item.design.name,
                        item.beta_deg,
                        item.pattern.value,
                        item.duty,
                        "eclipse",
                        c0 - ecl,
                        c0 + ecl,
                    )
                )
    return DutyResult(rows, hist, ivs)


@dataclass(slots=True, frozen=True)
class DutyTask:
    """A batch of duty runs.

    Inputs: items (tuple[DutySpec, ...]); settings (Settings).
    """

    items: tuple[DutySpec, ...]
    settings: Settings


def run_duty_task(task: DutyTask) -> list[DutyResult]:
    """Solve every run of a batch.

    Inputs: task (DutyTask). Outputs: list[DutyResult].
    """
    return [run_duty(it, task.settings) for it in task.items]


def run_duties(
    items: Sequence[DutySpec], s: Settings, executor: Executor | None, chunk: int
) -> list[DutyResult]:
    """Solve many duty runs in batches.

    Inputs: items; s (Settings); executor; chunk (int). Outputs: list[DutyResult].
    """
    tasks = [DutyTask(tuple(items[i : i + chunk]), s) for i in range(0, len(items), chunk)]
    out: list[DutyResult] = []
    for part in pmap(executor, run_duty_task, tasks):
        out.extend(part)
    return out


# ---------------------------------------------------------------------------------------
# Derived results.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class SustainRow:
    """Largest sustainable duty cycle of one design, corner, beta and pattern.

    Inputs:
        design, corner (str); beta_deg (float); pattern (str).
        sustainable_duty (float): largest duty with every limited node inside its hot limit.
        limited_by (str): hot_limit (a hot limit is crossed), sunlit_arc (the largest
            fitting duty is still inside the limits), hot_limit_at_idle (outside even at
            duty 0), no_converged_runs.
        governing_node (str), governing_margin_c (float): the most limiting node at the
            sustainable duty and its margin (about 0 K when a hot limit governs).
        second_node (str), second_margin_c (float): the next most limiting node there.
        max_fitting_duty (float); margin_at_zero_c (float); margin_at_max_fit_c (float).
        n_runs (int).
    Notes: node margins at the sustainable duty are linear interpolations of each node's
    margin between the solved duty cycles.
    """

    design: str
    corner: str
    beta_deg: float
    pattern: str
    sustainable_duty: float
    limited_by: str
    governing_node: str
    governing_margin_c: float
    second_node: str
    second_margin_c: float
    max_fitting_duty: float
    margin_at_zero_c: float
    margin_at_max_fit_c: float
    n_runs: int


def _worst_by_duty(rows: Sequence[DutyRow]) -> list[tuple[float, float, str]]:
    """Return (duty, worst margin, node) per solved fitting duty, sorted by duty.

    Inputs: rows (Sequence[DutyRow]), one group. Outputs: list of tuples.
    """
    per: dict[float, tuple[float, str]] = {}
    for r in rows:
        if not (r.fits and r.converged and math.isfinite(r.margin_c)):
            continue
        cur = per.get(r.duty_actual)
        if cur is None or r.margin_c < cur[0]:
            per[r.duty_actual] = (r.margin_c, r.node)
    return sorted((d, m, n) for d, (m, n) in per.items())


def _node_margins_at(rows: Sequence[DutyRow], duty: float) -> list[tuple[float, str]]:
    """Return every node's interpolated hot margin at one duty cycle, smallest first.

    Inputs: rows (Sequence[DutyRow]), one group; duty (float).
    Outputs: list of (margin K, node).
    """
    per: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        if r.fits and r.converged and math.isfinite(r.margin_c):
            per.setdefault(r.node, []).append((r.duty_actual, r.margin_c))
    out: list[tuple[float, str]] = []
    for node, pts in per.items():
        pts.sort()
        xs = np.array([p[0] for p in pts])  # np.ndarray[float64, (K,)]
        ys = np.array([p[1] for p in pts])  # np.ndarray[float64, (K,)]
        out.append((float(np.interp(duty, xs, ys)), node))
    return sorted(out)


def sustainable_duty(rows: Sequence[DutyRow]) -> SustainRow:
    """Derive the largest sustainable duty cycle of one group of hot runs.

    Inputs: rows (Sequence[DutyRow]), one design, corner, beta and pattern.
    Outputs: SustainRow (see the class notes for ``limited_by``).
    """
    r0 = rows[0]
    pts = _worst_by_duty(rows)
    nan = math.nan
    if not pts:
        return SustainRow(
            r0.design, r0.corner, r0.beta_deg, r0.pattern, nan, "no_converged_runs", "", nan,
            "", nan, r0.max_fitting_duty, nan, nan, 0,
        )  # fmt: skip
    m0 = pts[0][1] if pts[0][0] == 0.0 else nan
    m_fit = pts[-1][1]
    duty = pts[-1][0]
    limited = "sunlit_arc"
    if pts[0][1] < 0.0:
        duty, limited = 0.0, "hot_limit_at_idle"
    else:
        for (d0, m_a, _), (d1, m_b, _) in zip(pts, pts[1:], strict=False):
            if m_a >= 0.0 > m_b:
                duty, limited = d0 + (d1 - d0) * m_a / (m_a - m_b), "hot_limit"
                break
    nodes = _node_margins_at(rows, duty)
    g_m, g_n = nodes[0] if nodes else (nan, "")
    s_m, s_n = nodes[1] if len(nodes) > 1 else (nan, "")
    return SustainRow(
        r0.design, r0.corner, r0.beta_deg, r0.pattern, duty, limited, g_n, g_m, s_n, s_m,
        r0.max_fitting_duty, m0, m_fit, len(pts),
    )  # fmt: skip


def _groups(rows: Sequence[DutyRow]) -> dict[tuple[str, str, float, str], list[DutyRow]]:
    """Group hot rows by design, corner, beta and pattern.

    Inputs: rows. Outputs: dict.
    """
    out: dict[tuple[str, str, float, str], list[DutyRow]] = {}
    for r in rows:
        if r.case == CASE_B_HOT and r.study == STUDY_HOT:
            out.setdefault((r.design, r.corner, r.beta_deg, r.pattern), []).append(r)
    return out


@dataclass(slots=True)
class FitRow:
    """Largest duty cycle that fits the sunlit arc at one beta and pattern.

    Inputs: beta_deg (float); pattern (str); eclipse_min (float); sunlit_min (float);
    max_fitting_duty (float); grid_duties_not_fitting (str), the coarse duty cycles that
    do not fit, space separated.
    """

    beta_deg: float
    pattern: str
    eclipse_min: float
    sunlit_min: float
    max_fitting_duty: float
    grid_duties_not_fitting: str


def fit_table(ds: DutySettings) -> list[FitRow]:
    """Return the fit of every coarse duty cycle over the beta grid and patterns.

    Inputs: ds (DutySettings). Outputs: list[FitRow].
    """
    out: list[FitRow] = []
    for b in BETA_GRID:
        for pat in Pattern:
            fit = max_fitting_duty(pat, b)
            bad = " ".join(f"{d:g}" for d in ds.duty_grid if d > fit + 1.0e-9)
            ecl = 2.0 * eclipse_half_s(b) / 60.0
            out.append(FitRow(b, pat.value, ecl, PERIOD_S / 60.0 - ecl, fit, bad))
    return out


@dataclass(slots=True)
class JetsonRow:
    """Smallest constant Jetson power (duty 0) that keeps a node above a temperature.

    Inputs: design, corner (str); beta_deg (float); criterion (str):
    lens_above_-20 or vis_camera_above_-5; min_jetson_w (float): 0 if met unpowered, NaN
    if not met at the largest level; largest_level_w (float); node_min_at_largest_c
    (float).
    """

    design: str
    corner: str
    beta_deg: float
    criterion: str
    min_jetson_w: float
    largest_level_w: float
    node_min_at_largest_c: float


def min_jetson(rows: Sequence[DutyRow]) -> list[JetsonRow]:
    """Derive the smallest constant Jetson power per design, corner and beta.

    Inputs: rows (Sequence[DutyRow]), cold rows. Outputs: list[JetsonRow].
    """
    sel = [
        r
        for r in rows
        if r.case == CASE_C_COLD
        and r.study == STUDY_COLD
        and r.duty == 0.0
        and r.jetson_sun_w == r.jetson_eclipse_w
        and r.converged
    ]
    keys = sorted({(r.design, r.corner, r.beta_deg) for r in sel})
    out: list[JetsonRow] = []
    for design, corner, beta in keys:
        g = [r for r in sel if (r.design, r.corner, r.beta_deg) == (design, corner, beta)]
        for crit, nodes, thr in (
            ("lens_above_-20", LENS_NODES, LENS_SURVIVAL_C),
            ("vis_camera_above_-5", (N_VIS_CAM,), POWER_ON_VIS_CAMERA_C),
        ):
            pts: dict[float, float] = {}
            for r in g:
                if r.node in nodes:
                    pts[r.jetson_sun_w] = min(pts.get(r.jetson_sun_w, math.inf), r.t_min_c)
            xs = sorted(pts)
            if not xs:
                continue
            val = math.nan
            if pts[xs[0]] >= thr:
                val = xs[0]
            else:
                for a, b in zip(xs, xs[1:], strict=False):
                    if pts[a] < thr <= pts[b]:
                        val = a + (b - a) * (thr - pts[a]) / (pts[b] - pts[a])
                        break
            out.append(JetsonRow(design, corner, beta, crit, val, xs[-1], pts[xs[-1]]))
    return out


@dataclass(slots=True)
class StartupRow:
    """One orbit of the start-up transient (idle cyclic state, then 50 percent duty).

    Inputs: design, corner (str); beta_deg (float); orbit (int), 1 = first orbit after
    switch-on; node (str); t_max_c, t_min_c (float) over that orbit; cyclic_t_max_c
    (float), the maximum of the new cyclic state.
    """

    design: str
    corner: str
    beta_deg: float
    orbit: int
    node: str
    t_max_c: float
    t_min_c: float
    cyclic_t_max_c: float


@dataclass(slots=True)
class StartupSummaryRow:
    """Settling of one node after switch-on.

    Inputs: design (str); beta_deg (float); node (str); orbits_to_settle (int), first
    orbit after which every orbit maximum stays within ``SETTLE_TOL_K`` of the cyclic
    maximum (-1 if not within the run); overshoot_k (float), largest orbit maximum less
    the cyclic maximum (positive = overshoot); cyclic_t_max_c (float); idle_t_max_c (float).
    """

    design: str
    beta_deg: float
    node: str
    orbits_to_settle: int
    overshoot_k: float
    cyclic_t_max_c: float
    idle_t_max_c: float


@dataclass(slots=True, frozen=True)
class StartupTask:
    """One start-up transient.

    Inputs: design (NamedDesign); beta_deg (float); orbits (int); settings (Settings).
    """

    design: NamedDesign
    beta_deg: float
    orbits: int
    settings: Settings


def run_startup(task: StartupTask) -> tuple[list[StartupRow], list[StartupSummaryRow]]:
    """Run one start-up transient at the nominal corner.

    Inputs: task (StartupTask). Outputs: tuple (per-orbit rows, summary rows).
    """
    s = task.settings
    spec = b_hot_spec(task.design, CORNER_NOMINAL, task.beta_deg)
    sched = task.design.hot_schedule
    idle, _ = duty_case(spec, sched, Pattern.ONE, 0.0, s.n_steps)
    on, _ = duty_case(spec, sched, Pattern.ONE, 0.5, s.n_steps)
    r_idle = solve_cyclic(idle.network, idle.schedule, s.dt_s, s.tol_k, s.max_orbits)
    r_on = solve_cyclic(on.network, on.schedule, s.dt_s, s.tol_k, s.max_orbits)
    tr = solve_transient(
        on.network, on.schedule, r_idle.temps_k[-1], task.orbits * PERIOD_S, s.dt_s
    )
    hot_nodes = [n for n in LIMITS if LIMITS[n].hot_operating_k is not None]
    rows: list[StartupRow] = []
    summ: list[StartupSummaryRow] = []
    names = list(tr.node_names)
    for node in hot_nodes:
        j = names.index(node)
        cyc_max = k_to_c(float(np.max(r_on.temps_k[:, j])))
        idle_max = k_to_c(float(np.max(r_idle.temps_k[:, j])))
        maxes: list[float] = []
        for k in range(task.orbits):
            sel = (tr.t_s >= k * PERIOD_S - 1.0e-6) & (tr.t_s <= (k + 1) * PERIOD_S + 1.0e-6)
            y = tr.temps_k[sel, j] - 273.15
            maxes.append(float(np.max(y)))
            rows.append(
                StartupRow(
                    task.design.name,
                    CORNER_NOMINAL.name,
                    task.beta_deg,
                    k + 1,
                    node,
                    float(np.max(y)),
                    float(np.min(y)),
                    cyc_max,
                )
            )
        settle = -1
        for k in range(task.orbits):
            if all(abs(m - cyc_max) <= SETTLE_TOL_K for m in maxes[k:]):
                settle = k + 1
                break
        summ.append(
            StartupSummaryRow(
                task.design.name,
                task.beta_deg,
                node,
                settle,
                max(maxes) - cyc_max,
                cyc_max,
                idle_max,
            )
        )
    return rows, summ


@dataclass(slots=True)
class EnvChangeRow:
    """One sample of the beta-step history.

    Inputs: design (str); duty (float); t_s (float), from the start; orbit (int);
    beta_deg (float); node (str); temp_c (float); sunlit, imaging (int).
    """

    design: str
    duty: float
    t_s: float
    orbit: int
    beta_deg: float
    node: str
    temp_c: float
    sunlit: int
    imaging: int


@dataclass(slots=True, frozen=True)
class EnvTask:
    """The beta-step history.

    Inputs: design (NamedDesign); duty (float); betas (tuple[float, ...]); orbits_per_beta
    (int); settings (Settings).
    """

    design: NamedDesign
    duty: float
    betas: tuple[float, ...]
    orbits_per_beta: int
    settings: Settings


def run_env_change(task: EnvTask) -> list[EnvChangeRow]:
    """Hold a design at one duty cycle while beta steps through a sequence.

    Inputs: task (EnvTask). Outputs: list[EnvChangeRow], limited nodes, about 60 samples
    per orbit.
    Notes: nominal corner, B-HOT boundary, ONE pattern. Starts from the cyclic state at
    the first beta; each beta holds ``orbits_per_beta`` orbits (the load jumps between the
    last sample of one beta and the first of the next).
    """
    s = task.settings
    cases = []
    for b in task.betas:
        spec = b_hot_spec(task.design, CORNER_NOMINAL, b)
        cases.append(duty_case(spec, task.design.hot_schedule, Pattern.ONE, task.duty, s.n_steps))
    first = cases[0][0]
    start = solve_cyclic(first.network, first.schedule, s.dt_s, s.tol_k, s.max_orbits).temps_k[-1]
    t_parts: list[FloatArray] = []
    q_parts: list[FloatArray] = []
    k_orb = task.orbits_per_beta
    for j, (case, _) in enumerate(cases):
        for i in range(k_orb):
            off = (j * k_orb + i) * PERIOD_S
            t_parts.append(case.schedule.t_s + off)
            q_parts.append(case.schedule.q_w)
    total = len(cases) * k_orb * PERIOD_S
    load = LoadSchedule(t_s=np.concatenate(t_parts), q_w=np.vstack(q_parts), period_s=None)
    res = solve_transient(first.network, load, start, total, s.dt_s)
    hot_nodes = [n for n in LIMITS if LIMITS[n].hot_operating_k is not None]
    step = max(1, math.ceil(res.t_s.size / (60 * len(cases) * k_orb)))
    out: list[EnvChangeRow] = []
    for i in range(0, res.t_s.size, step):
        t = float(res.t_s[i])
        orb = min(int(t // PERIOD_S), len(cases) * k_orb - 1)
        j = orb // k_orb
        beta = task.betas[j]
        w = cases[j][1]
        ecl = eclipse_half_s(beta)
        sun = _sunlit(t, ecl)
        img = sun and _imaging(t % PERIOD_S, w)
        for node in hot_nodes:
            jn = res.node_names.index(node)
            out.append(
                EnvChangeRow(
                    task.design.name,
                    task.duty,
                    t,
                    orb + 1,
                    beta,
                    node,
                    float(res.temps_k[i, jn]) - 273.15,
                    int(sun),
                    int(img),
                )
            )
    return out


# ---------------------------------------------------------------------------------------
# Cold report and named-design risks.
# ---------------------------------------------------------------------------------------
ECLIPSE_HEATER_W: float = 25.0  # GIVEN Jetson heater level in eclipse


@dataclass(slots=True)
class ColdReportRow:
    """Cold-case summary of one design and corner over the cold betas.

    Inputs:
        design, corner (str).
        worst_beta_deg (float): beta of the smallest cyclic lens survival margin at the
            design's idle schedule (instrument off, Jetson 10 W).
        lens_margin_idle_c (float): that margin, K; vis_camera_min_idle_c (float) there.
        eclipse_mode_betas_reached (str): betas (with an eclipse) at which 10 W in sun and
            25 W in eclipse bring the visible camera to -5 C within the orbit, space
            separated; eclipse_mode_betas_not_reached (str): the other eclipse betas.
        eclipse_mode_works_all (bool): reached at every cold beta that has an eclipse.
        warmup_min_s, warmup_max_s (float): warm-up after eclipse exit in that mode.
        min_jetson_lens_w (float), min_jetson_lens_beta_deg (float): largest over the cold
            betas of the smallest constant Jetson power for lens survival.
        min_jetson_camera_w (float), min_jetson_camera_beta_deg (float): the same for the
            visible camera above -5 C (NaN if not reached at 25 W at some beta).
    """

    design: str
    corner: str
    worst_beta_deg: float
    lens_margin_idle_c: float
    vis_camera_min_idle_c: float
    eclipse_mode_betas_reached: str
    eclipse_mode_betas_not_reached: str
    eclipse_mode_works_all: bool
    warmup_min_s: float
    warmup_max_s: float
    min_jetson_lens_w: float
    min_jetson_lens_beta_deg: float
    min_jetson_camera_w: float
    min_jetson_camera_beta_deg: float


def cold_report(
    designs: Sequence[NamedDesign], rows: Sequence[DutyRow], jet: Sequence[JetsonRow]
) -> list[ColdReportRow]:
    """Summarize the cold sweeps per design and corner.

    Inputs: designs; rows (cold DutyRow rows); jet (JetsonRow rows).
    Outputs: list[ColdReportRow].
    """
    out: list[ColdReportRow] = []
    nan = math.nan
    for d in designs:
        idle = d.cold_schedule
        corners = sorted({r.corner for r in rows if r.design == d.name})
        for c in corners:
            sel = [r for r in rows if r.design == d.name and r.corner == c and r.converged]
            base = [
                r
                for r in sel
                if r.duty == 0.0
                and r.jetson_sun_w == idle.jetson_idle_sun_w
                and r.jetson_eclipse_w == idle.jetson_eclipse_w
            ]
            lens = [r for r in base if r.node in LENS_NODES and r.limit_kind == "cold_survival"]
            if not lens:
                continue
            w = min(lens, key=lambda r: r.margin_c)
            cam = next(
                (r.t_min_c for r in base if r.node == N_VIS_CAM and r.beta_deg == w.beta_deg),
                nan,
            )
            mode = [
                r
                for r in sel
                if r.duty == 0.0
                and r.jetson_sun_w == idle.jetson_idle_sun_w
                and r.jetson_eclipse_w == ECLIPSE_HEATER_W
                and r.node == N_VIS_CAM
                and r.limit_kind == "min_turn_on"
                and eclipse_half_s(r.beta_deg) > 0.0
            ]
            hit = sorted({r.beta_deg for r in mode if math.isfinite(r.warmup_after_eclipse_s)})
            miss = sorted({r.beta_deg for r in mode} - set(hit))
            warm = [
                r.warmup_after_eclipse_s for r in mode if math.isfinite(r.warmup_after_eclipse_s)
            ]
            jl = [j for j in jet if j.design == d.name and j.corner == c]
            lens_j = [j for j in jl if j.criterion == "lens_above_-20"]
            cam_j = [j for j in jl if j.criterion == "vis_camera_above_-5"]

            def worst_j(js: list[JetsonRow]) -> tuple[float, float]:
                """Return the largest needed power and its beta (NaN dominates)."""
                if not js:
                    return nan, nan
                bad = [j for j in js if not math.isfinite(j.min_jetson_w)]
                if bad:
                    return nan, bad[0].beta_deg
                top = max(js, key=lambda j: j.min_jetson_w)
                return top.min_jetson_w, top.beta_deg

            lw, lb = worst_j(lens_j)
            cw, cb = worst_j(cam_j)
            out.append(
                ColdReportRow(
                    d.name,
                    c,
                    w.beta_deg,
                    w.margin_c,
                    cam,
                    " ".join(f"{b:g}" for b in hit),
                    " ".join(f"{b:g}" for b in miss),
                    bool(mode) and not miss,
                    min(warm) if warm else nan,
                    max(warm) if warm else nan,
                    lw,
                    lb,
                    cw,
                    cb,
                )  # fmt: skip
            )
    return out


@dataclass(slots=True, frozen=True)
class NamedTask:
    """One named design and corner for the risk tables.

    Inputs: design (NamedDesign); corner (Corner); settings (Settings).
    """

    design: NamedDesign
    corner: Corner
    settings: Settings


def run_power_on_cyclic(task: NamedTask) -> PowerOnRow:
    """First power-on from the cyclic unpowered on-facility cold state.

    Inputs: task (NamedTask). Outputs: PowerOnRow (``tcs.studies``).
    Notes: start: cyclic solution of the installed-but-unpowered cold case (stowed) at
    its coldest steady beta; then the Jetson runs at 25 W in sun and eclipse with the
    cameras and motor off and the assembly stowed for ``settings.power_on_h``.
    """
    s = task.settings
    d = task.design
    beta = worst_beta_unpowered(d.cfg, task.corner, s)
    cold = on_unpowered_spec(d.name, d.cfg, task.corner, beta, False)
    sol = solve_spec(cold, True, s)
    on_case = build_spec(
        replace(cold, schedule=cold_schedule(POWER_ON_JETSON_W, POWER_ON_JETSON_W)), s.n_steps
    )
    if isinstance(sol.result, TransientResult):
        start = sol.result.temps_k[-1]
    else:
        start = np.full(len(on_case.network.nodes), c_to_k(-40.0))  # (N,)
    res = solve_transient(
        on_case.network, on_case.schedule, start, s.power_on_h * 3600.0, s.transient_dt_s
    )
    idx = [res.node_names.index(n) for n in LENS_NODES]
    lens = np.min(res.temps_k[:, idx], axis=1) - 273.15  # np.ndarray[float64, (T,)]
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
class OffNamedRow:
    """Off-facility lens extremes of one named design, corner and mount.

    Inputs: design, corner, tray (str); coldest_lens_c (float), coldest_at (str,
    attitude/beta, cold environment); warmest_lens_c (float), warmest_at (str, hot
    environment); n_runs (int); n_nonconverged (int).
    """

    design: str
    corner: str
    tray: str
    coldest_lens_c: float
    coldest_at: str
    warmest_lens_c: float
    warmest_at: str
    n_runs: int
    n_nonconverged: int


def run_off_named(task: NamedTask) -> list[OffNamedRow]:
    """Survey the off-facility lens extremes of one named design at one corner.

    Inputs: task (NamedTask). Outputs: list[OffNamedRow] (adiabatic mount and tray).
    Notes: the S4 attitude set (24 axis-aligned plus the random ones) over
    ``settings.off_betas``, steady orbit-average loads, stowed, unpowered.
    """
    s = task.settings
    d = task.design
    runs = attitude_survey(
        [(d.name, d.cfg)],
        survey_attitudes(s),
        s.off_betas,
        [(False, task.corner), (True, task.corner)],
        [False, True],
        s,
        None,
    )
    out: list[OffNamedRow] = []
    for tray in ("adiabatic", "tray"):
        sel = [r for r in runs if r.tray == tray]
        ok = [r for r in sel if r.converged]
        cold = [r for r in ok if r.env == "COLD"]
        hot = [r for r in ok if r.env == "HOT"]
        c = min(cold, key=lambda r: r.t_lens_min_c) if cold else None
        h = max(hot, key=lambda r: r.t_lens_max_c) if hot else None
        out.append(
            OffNamedRow(
                d.name,
                task.corner.name,
                tray,
                math.nan if c is None else c.t_lens_min_c,
                "" if c is None else f"{c.attitude}/b{c.beta_deg:g}",
                math.nan if h is None else h.t_lens_max_c,
                "" if h is None else f"{h.attitude}/b{h.beta_deg:g}",
                len(sel),
                len(sel) - len(ok),
            )
        )
    return out


@dataclass(slots=True)
class UnpoweredRow:
    """On-facility installed-but-unpowered lens temperature of one named design.

    Inputs: design, corner (str); side (str), cold (cold boundary and environment) or hot;
    worst_beta_deg (float), beta of the steady extreme over the beta grid;
    lens_steady_c (float), steady coldest (cold) or warmest (hot) lens there;
    lens_cyclic_min_c, lens_cyclic_max_c (float), cyclic orbit extremes there;
    converged (bool).
    """

    design: str
    corner: str
    side: str
    worst_beta_deg: float
    lens_steady_c: float
    lens_cyclic_min_c: float
    lens_cyclic_max_c: float
    converged: bool


def run_unpowered_named(task: NamedTask) -> list[UnpoweredRow]:
    """Return the on-facility unpowered lens extremes of one named design and corner.

    Inputs: task (NamedTask). Outputs: list[UnpoweredRow] (cold and hot side).
    """
    s = task.settings
    d = task.design
    out: list[UnpoweredRow] = []
    for hot in (False, True):
        vals: list[tuple[float, float]] = []
        for b in s.betas:
            sol = solve_spec(on_unpowered_spec(d.name, d.cfg, task.corner, b, hot), False, s)
            if sol.summary is None:
                continue
            lens = [r for r in sol.summary.rows if r.node in LENS_NODES]
            vals.append((b, max(r.max_c for r in lens) if hot else min(r.min_c for r in lens)))
        if not vals:
            continue
        b, t = max(vals, key=lambda v: v[1]) if hot else min(vals, key=lambda v: v[1])
        cyc = solve_spec(on_unpowered_spec(d.name, d.cfg, task.corner, b, hot), True, s)
        lo = hi = math.nan
        if cyc.summary is not None:
            lens_c = [r for r in cyc.summary.rows if r.node in LENS_NODES]
            lo = min(r.min_c for r in lens_c)
            hi = max(r.max_c for r in lens_c)
        out.append(
            UnpoweredRow(
                d.name, task.corner.name, "hot" if hot else "cold", b, t, lo, hi, cyc.converged
            )
        )
    return out


# ---------------------------------------------------------------------------------------
# Driver.
# ---------------------------------------------------------------------------------------
@dataclass(slots=True)
class DutyStudy:
    """Everything the duty-cycle study produces.

    Inputs: runs (list[DutyRow]); sustain (list[SustainRow]); fits (list[FitRow]);
    jetson (list[JetsonRow]); history (list[DutyHistoryRow]); intervals
    (list[DutyIntervalRow]); startup (list[StartupRow]); startup_summary
    (list[StartupSummaryRow]); env_change (list[EnvChangeRow]); governing
    (dict[str, dict[str, float]]), per design the hot and cold governing betas (cold:
    cyclic); aliases (dict[str, str]), designs skipped because they equal an earlier one;
    cold_report (list[ColdReportRow]); power_on (list[PowerOnRow]); off_named
    (list[OffNamedRow]); unpowered (list[UnpoweredRow]).
    """

    runs: list[DutyRow]
    sustain: list[SustainRow]
    fits: list[FitRow]
    jetson: list[JetsonRow]
    history: list[DutyHistoryRow]
    intervals: list[DutyIntervalRow]
    startup: list[StartupRow]
    startup_summary: list[StartupSummaryRow]
    env_change: list[EnvChangeRow]
    governing: dict[str, dict[str, float]]
    aliases: dict[str, str]
    cold_report: list[ColdReportRow]
    power_on: list[PowerOnRow]
    off_named: list[OffNamedRow]
    unpowered: list[UnpoweredRow]


def study_designs(ds: DutySettings) -> tuple[list[NamedDesign], dict[str, str]]:
    """Return the distinct registry designs of the study and the aliases.

    Inputs: ds (DutySettings). Outputs: tuple (designs, alias name -> kept name).
    """
    reg = {d.name: d for d in design_registry()}
    out: list[NamedDesign] = []
    aliases: dict[str, str] = {}
    for name in ds.designs:
        d = reg.get(name)
        if d is None:
            continue
        twin = next(
            (
                o
                for o in out
                if (o.cfg, o.hot_schedule, o.cold_schedule, o.mount_g_w_per_k)
                == (d.cfg, d.hot_schedule, d.cold_schedule, d.mount_g_w_per_k)
            ),
            None,
        )
        if twin is not None:
            aliases[name] = twin.name
            continue
        out.append(d)
    return out, aliases


def _hot_item(
    d: NamedDesign, c: Corner, b: float, p: Pattern, duty: float, study: str, hist: bool
) -> DutySpec:
    """Return a hot-case duty run.

    Inputs: design, corner, beta, pattern, duty, study label, history flag.
    Outputs: DutySpec.
    """
    sc = d.hot_schedule
    return DutySpec(
        d, CASE_B_HOT, c, b, p, duty, sc.jetson_idle_sun_w, sc.jetson_eclipse_w, study, hist
    )


def _cold_item(
    d: NamedDesign, c: Corner, b: float, duty: float, js: float, je: float, study: str, hist: bool
) -> DutySpec:
    """Return a cold-case duty run (ONE pattern).

    Inputs: design, corner, beta, duty, Jetson sun and eclipse power, study, history.
    Outputs: DutySpec.
    """
    return DutySpec(d, CASE_C_COLD, c, b, Pattern.ONE, duty, js, je, study, hist)


def _duties(ds: DutySettings, pattern: Pattern, beta: float) -> list[float]:
    """Return the fitting coarse duty cycles plus the largest fitting value.

    Inputs: ds; pattern; beta. Outputs: list[float].
    """
    fit = max_fitting_duty(pattern, beta)
    out = [d for d in ds.duty_grid if d <= fit + 1.0e-9]
    if fit < 1.0 - 1.0e-9 and all(abs(d - fit) > 1.0e-6 for d in out):
        out.append(fit)
    return out


def duty_study(ds: DutySettings, executor: Executor | None = None) -> DutyStudy:
    """S7: run the duty-cycle study.

    Inputs: ds (DutySettings); executor (Executor | None).
    Outputs: DutyStudy.
    Notes: order: governing betas (hot: cyclic ONE at 50 percent over the beta grid,
    nominal; cold: smallest cyclic lens survival margin of the cold sweeps at the idle
    schedule), hot coarse sweeps, refinement around each crossing, cold sweeps over
    ``ds.cold_betas``, histories, start-up, environment change, then the named-design
    risk tables (first power-on, off-facility and on-facility unpowered lens extremes).
    """
    s = ds.base
    designs, aliases = study_designs(ds)
    scan = [
        _hot_item(d, CORNER_NOMINAL, b, Pattern.ONE, 0.5, "scan", False)
        for d in designs
        for b in s.betas
    ]
    scan_res = run_duties(scan, s, executor, 4)
    governing: dict[str, dict[str, float]] = {}
    for d in designs:
        rs = [
            r
            for res in scan_res
            for r in res.rows
            if r.design == d.name and math.isfinite(r.margin_c)
        ]
        worst = min(rs, key=lambda r: r.margin_c) if rs else None
        governing[d.name] = {"hot": worst.beta_deg if worst else 0.0, "cold": math.nan}

    items: list[DutySpec] = []
    for d in designs:
        g = governing[d.name]["hot"]
        betas = sorted({*ds.hot_betas, g})
        for c in ds.corners:
            for b in betas:
                pats = ds.patterns if b == g else (Pattern.ONE,)
                for p in pats:
                    for duty in _duties(ds, p, b):
                        items.append(_hot_item(d, c, b, p, duty, STUDY_HOT, False))
    runs = [r for res in run_duties(items, s, executor, 6) for r in res.rows]
    refine: list[DutySpec] = []
    by_name = {d.name: d for d in designs}
    corner_of = {c.name: c for c in ds.corners}
    for (dn, cn, b, pn), grp in _groups(runs).items():
        pts = _worst_by_duty(grp)
        for (d0, m_a, _), (d1, m_b, _) in zip(pts, pts[1:], strict=False):
            if m_a >= 0.0 > m_b:
                x = d0 + ds.refine_step
                while x < d1 - 1.0e-9:
                    refine.append(
                        _hot_item(
                            by_name[dn],
                            corner_of[cn],
                            b,
                            Pattern(pn),
                            round(x, 6),
                            STUDY_HOT,
                            False,
                        )
                    )
                    x += ds.refine_step
                break
    runs += [r for res in run_duties(refine, s, executor, 4) for r in res.rows]
    sustain = [sustainable_duty(g) for g in _groups(runs).values()]

    cold_items: list[DutySpec] = []
    for d in designs:
        jet = d.cold_schedule
        for c in ds.corners:
            for b in ds.cold_betas:
                for duty in ds.cold_duties:
                    if duty <= max_fitting_duty(Pattern.ONE, b) + 1.0e-9:
                        cold_items.append(
                            _cold_item(
                                d,
                                c,
                                b,
                                duty,
                                jet.jetson_idle_sun_w,
                                jet.jetson_eclipse_w,
                                STUDY_COLD,
                                False,
                            )
                        )
                for pw in ds.jetson_levels_w:
                    cold_items.append(_cold_item(d, c, b, 0.0, pw, pw, STUDY_COLD, False))
                for pe in ds.eclipse_levels_w:
                    cold_items.append(
                        _cold_item(d, c, b, 0.0, jet.jetson_idle_sun_w, pe, STUDY_COLD, False)
                    )
    cold_runs = [r for res in run_duties(cold_items, s, executor, 6) for r in res.rows]
    for d in designs:
        idle = d.cold_schedule
        lens = [
            r
            for r in cold_runs
            if r.design == d.name
            and r.corner == CORNER_NOMINAL.name
            and r.duty == 0.0
            and r.jetson_sun_w == idle.jetson_idle_sun_w
            and r.jetson_eclipse_w == idle.jetson_eclipse_w
            and r.node in LENS_NODES
            and r.limit_kind == "cold_survival"
            and math.isfinite(r.margin_c)
        ]
        governing[d.name]["cold"] = (
            min(lens, key=lambda r: r.margin_c).beta_deg if lens else ds.cold_betas[0]
        )

    h_items: list[DutySpec] = []
    for d in designs:
        g = governing[d.name]["hot"]
        for b in sorted({*ds.history_betas, g}):
            sus = next(
                (
                    x.sustainable_duty
                    for x in sustain
                    if (x.design, x.corner, x.beta_deg, x.pattern)
                    == (d.name, CORNER_NOMINAL.name, b, Pattern.ONE.value)
                ),
                math.nan,
            )
            duties = [*ds.history_duties] + (
                [round(sus, 4)] if math.isfinite(sus) and sus > 0.0 else []
            )
            for duty in sorted(set(duties)):
                h_items.append(
                    _hot_item(d, CORNER_NOMINAL, b, Pattern.ONE, duty, STUDY_HISTORY, True)
                )
        jet = d.cold_schedule
        for duty in ds.cold_history_duties:
            h_items.append(
                _cold_item(
                    d,
                    CORNER_NOMINAL,
                    governing[d.name]["cold"],
                    duty,
                    jet.jetson_idle_sun_w,
                    jet.jetson_eclipse_w,
                    STUDY_HISTORY,
                    True,
                )
            )
    h_res = run_duties(h_items, s, executor, 2)
    history = [h for res in h_res for h in res.history]
    intervals = [i for res in h_res for i in res.intervals]
    h_rows = [r for res in h_res for r in res.rows]

    st_tasks = [StartupTask(d, governing[d.name]["hot"], ds.startup_orbits, s) for d in designs]
    startup: list[StartupRow] = []
    st_summ: list[StartupSummaryRow] = []
    for a, b2 in pmap(executor, run_startup, st_tasks):
        startup.extend(a)
        st_summ.extend(b2)

    best = next((d for d in designs if d.name == "BEST_BALANCED"), designs[0])
    sus_best = [
        x.sustainable_duty
        for x in sustain
        if x.design == best.name
        and x.corner == CORNER_NOMINAL.name
        and x.pattern == Pattern.ONE.value
        and math.isfinite(x.sustainable_duty)
    ]
    duty_env = round(min(sus_best), 4) if sus_best else 0.5
    env_rows = pmap(
        executor, run_env_change, [EnvTask(best, duty_env, ds.env_betas, ds.env_orbits_per_beta, s)]
    )[0]
    jet_rows = min_jetson(cold_runs)
    named = [NamedTask(d, c, s) for d in designs for c in ds.corners]
    power_on = pmap(executor, run_power_on_cyclic, named)
    off_named = [r for part in pmap(executor, run_off_named, named) for r in part]
    unpowered = [r for part in pmap(executor, run_unpowered_named, named) for r in part]
    return DutyStudy(
        runs + cold_runs + h_rows,
        sustain,
        fit_table(ds),
        jet_rows,
        history,
        intervals,
        startup,
        st_summ,
        env_rows,
        governing,
        aliases,
        cold_report(designs, cold_runs, jet_rows),
        power_on,
        off_named,
        unpowered,
    )


def duty_summary(st: DutyStudy) -> dict[str, object]:
    """Return the S7 headline numbers for the summary file.

    Inputs: st (DutyStudy). Outputs: dict.
    """

    def r2(v: float) -> float | None:
        """Round, NaN to None."""
        return round(v, 3) if math.isfinite(v) else None

    sus: dict[str, object] = {}
    for d, g in st.governing.items():
        entry: dict[str, object] = {
            "governing_hot_beta_deg": g["hot"],
            "governing_cold_beta_deg": g["cold"],
        }
        per_corner = {
            x.corner: {
                "duty": r2(x.sustainable_duty),
                "limited_by": x.limited_by,
                "node": x.governing_node,
            }
            for x in st.sustain
            if x.design == d and x.beta_deg == g["hot"] and x.pattern == Pattern.ONE.value
        }
        per_pattern = {
            x.pattern: {"duty": r2(x.sustainable_duty), "limited_by": x.limited_by}
            for x in st.sustain
            if x.design == d and x.beta_deg == g["hot"] and x.corner == CORNER_NOMINAL.name
        }
        worst_beta_nom = [
            x.sustainable_duty
            for x in st.sustain
            if x.design == d
            and x.corner == CORNER_NOMINAL.name
            and x.pattern == Pattern.ONE.value
            and math.isfinite(x.sustainable_duty)
        ]
        entry["sustainable_one_window_per_corner_at_governing_beta"] = per_corner
        entry["sustainable_nodes_per_corner_and_beta_one_window"] = {
            f"{x.corner}|beta{x.beta_deg:g}": {
                "duty": r2(x.sustainable_duty),
                "governing_node": x.governing_node,
                "governing_margin_c": r2(x.governing_margin_c),
                "second_node": x.second_node,
                "second_margin_c": r2(x.second_margin_c),
            }
            for x in st.sustain
            if x.design == d and x.pattern == Pattern.ONE.value
        }
        entry["cold_report"] = {
            c.corner: {
                "worst_beta_deg": c.worst_beta_deg,
                "lens_margin_idle_c": r2(c.lens_margin_idle_c),
                "vis_camera_min_idle_c": r2(c.vis_camera_min_idle_c),
                "eclipse_mode_betas_reached": c.eclipse_mode_betas_reached,
                "eclipse_mode_works_all": c.eclipse_mode_works_all,
                "min_jetson_lens_w": r2(c.min_jetson_lens_w),
                "min_jetson_lens_beta_deg": c.min_jetson_lens_beta_deg,
                "min_jetson_camera_w": r2(c.min_jetson_camera_w),
                "min_jetson_camera_beta_deg": c.min_jetson_camera_beta_deg,
            }
            for c in st.cold_report
            if c.design == d
        }
        entry["power_on_from_cyclic_unpowered"] = {
            p.corner: {
                "beta_deg": p.beta_deg,
                "lens_start_c": r2(p.lens_start_c),
                "hours_lens_m20": r2(p.hours_lens_m20),
                "hours_motor_m20": r2(p.hours_motor_m20),
                "hours_vis_camera_m5": r2(p.hours_vis_camera_m5),
            }
            for p in st.power_on
            if p.design == d
        }
        entry["off_facility_lens"] = {
            f"{o.corner}|{o.tray}": {
                "coldest_c": r2(o.coldest_lens_c),
                "warmest_c": r2(o.warmest_lens_c),
            }
            for o in st.off_named
            if o.design == d
        }
        entry["on_facility_unpowered_lens"] = {
            f"{u.corner}|{u.side}": {
                "beta_deg": u.worst_beta_deg,
                "steady_c": r2(u.lens_steady_c),
                "cyclic_min_c": r2(u.lens_cyclic_min_c),
                "cyclic_max_c": r2(u.lens_cyclic_max_c),
            }
            for u in st.unpowered
            if u.design == d
        }
        entry["sustainable_per_pattern_nominal_at_governing_beta"] = per_pattern
        entry["sustainable_nominal_one_window_min_over_betas"] = (
            r2(min(worst_beta_nom)) if worst_beta_nom else None
        )
        entry["min_jetson_w"] = {
            f"{j.corner}|beta{j.beta_deg:g}|{j.criterion}": r2(j.min_jetson_w)
            for j in st.jetson
            if j.design == d
        }
        entry["startup"] = {
            x.node: {"orbits_to_settle": x.orbits_to_settle, "overshoot_k": r2(x.overshoot_k)}
            for x in st.startup_summary
            if x.design == d
        }
        sus[d] = entry
    warm: dict[str, object] = {}
    for r in st.runs:
        if (
            r.study == STUDY_COLD
            and r.node == N_VIS_CAM
            and r.limit_kind == "min_turn_on"
            and r.duty == 0.0
        ):
            warm[
                f"{r.design}|{r.corner}|beta{r.beta_deg:g}|J{r.jetson_sun_w:g}/{r.jetson_eclipse_w:g}"
            ] = r2(r.warmup_after_eclipse_s)
    env_max = {
        n: r2(max(e.temp_c for e in st.env_change if e.node == n))
        for n in {e.node for e in st.env_change}
    }
    return {
        "definition": (
            "Duty cycle = fraction of time at full power (imaging). ONE: one window per "
            "orbit centred on noon; TWO/FOUR: split into 2/4 equal windows inside the sunlit "
            "arc; ALT2: full imaging every second orbit (two-orbit period). Imaging never in "
            "eclipse; a duty that does not fit the sunlit arc is flagged. Largest "
            "sustainable duty: every limited node inside its hot limit, interpolated."
        ),
        "designs": sus,
        "aliases": st.aliases,
        "max_fitting_duty_one_window": {
            f"{f.beta_deg:g}": round(f.max_fitting_duty, 3)
            for f in st.fits
            if f.pattern == Pattern.ONE.value
        },
        "vis_camera_warmup_after_eclipse_s": warm,
        "env_change_max_c": env_max,
        "n_runs_nonconverged": len(
            {
                (
                    r.study,
                    r.design,
                    r.corner,
                    r.beta_deg,
                    r.pattern,
                    r.duty,
                    r.jetson_sun_w,
                    r.jetson_eclipse_w,
                )
                for r in st.runs
                if not r.converged
            }
        ),
    }
