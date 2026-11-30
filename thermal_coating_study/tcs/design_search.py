"""S6 design search: a full factorial over the passive levers, ranked on raw margins.

The search replaces the judged ``BEST`` design of ``tcs.studies``. It is pure apart from
the optional process pool it is given; ``run_study.py`` writes the tables.

Non-obvious points:
- Levers (``SEARCH_LEVERS``): port and starboard kickplate finish (AZ-93, silver Teflon
  10 mil, independently, because the screening showed a small port-only benefit), Jetson
  outer-face finish (black anodize stand-in for the coated PCB, silver Teflon 10 mil,
  AZ-93 for a painted cover),
  cavity finish (black anodize, polished aluminum), imaging-assembly finish (black
  anodize, chromate as the low-emittance option), lens-cover finish (AZ-93, polished
  aluminum), exposed plate area (0, 0.02, 0.04, 0.06, 0.078 m^2), camera strap end to
  end (rated 0.2 W/K as built, 0.5, 0.8 W/K) and the heat pipe. 2880 designs. The mount
  is isolated (0.05 W/K) and every other field is the baseline.
- Reference operation: the baseline schedules: 50 percent duty cycle (one imaging window
  of half the orbit period centred on orbit noon, full power while imaging) in B-HOT,
  and the idle Jetson at 10 W (no eclipse heater) in C-COLD, so that the cold
  constraint is met by the passive design alone.
- Stage 1 (every design, steady orbit-average loads, nominal corner): B-HOT and C-COLD
  over the whole beta grid (worst hot margin and worst lens survival margin, with their
  betas) and the off-facility lens extremes over the 24 axis-aligned attitudes at
  ``SearchSettings.off_betas`` (cold environment for the coldest lens, hot environment
  for the warmest lens), stowed, unpowered, adiabatic mount.
- Stage 2 (cyclic transients, nominal corner) is exhaustive over the core of the
  factorial (``is_core``: black-anodize imaging assembly, a low-absorptance finish over
  the Jetson (silver Teflon or AZ-93) and no heat pipe, 480 designs). For the rest (heat
  pipe, black Jetson face, chromate assembly) it keeps a steady-based selection, so the
  table still shows why they lose. Stage-2 cases: B-HOT at the fixed
  bracket ``HOT_BRACKET_BETAS`` plus the design's steady worst beta, C-COLD at
  ``COLD_BRACKET_BETAS`` plus its steady worst beta. The bracket holds every beta that
  governed any design of the S2 matrix. Non-core candidates: the best steady hot margins
  among
  designs whose steady cold lens margin is above ``STAGE2_COLD_SLACK_C``, the best of
  each plate area, the steady Pareto sets, and at least ``n_top_asbuilt`` designs with
  the as-built (rated) camera strap, spread evenly over the plate areas (the best at
  plate area 0 always included), because the strap joins the rotating assembly and the
  owner allows only coatings there.
- Ranking (stage 2 only, nominal corner, reference duty cycle ``REFERENCE_DUTY``):
  ``cold_ok`` means the cyclic C-COLD lens survival margin is at least 0;
  ``hot_ok_at_ref_duty`` means the cyclic B-HOT worst raw margin over every limited
  node is at least 0; ``feasible`` is both. ``cold_ok`` designs are ranked by the cyclic
  hot margin. Pareto sets (over ``cold_ok`` designs): hot margin against exposed plate
  area, and hot margin against the off-facility warm-side lens temperature.
- Winners (all ``cold_ok``): BEST_HOT, the largest hot margin. BEST_MIN_PLATE, the least
  plate area with ``hot_ok_at_ref_duty`` (largest hot margin on a tie); if none closes,
  the least plate area among the five largest hot margins. BEST_BALANCED, the largest
  min(hot margin, off-facility warm lens margin to 60 C, cold lens margin), least plate
  area on a tie. BEST_STRAP_ASBUILT, the largest hot margin with the as-built strap.
  BEST_COATINGS_ONLY, the largest hot margin with the as-built strap and no exposed
  plate (finishes are the only change from the baseline).
- Stage 3: the cyclic C-COLD lens margin at the COLD corner for every named design and
  every stage-2 design within ``COLD_CORNER_BAND_K`` of ``cold_ok`` = 0 (``cold_ok`` itself
  stays a nominal-corner flag).
- AZ-93 preference: when a design with AZ-93 on both kickplates and over the Jetson
  passes ``cold_ok``, satisfies the role's own filter and is within ``AZ93_PREFER_K`` of
  the role winner on hot margin (and, for BEST_BALANCED, on the balanced score), it takes
  the role, because AZ-93 avoids the specular and tape-adhesive questions; the margin
  given up is reported (``role_choices``). BEST_STRAP_0P5: the largest hot margin with the
  0.5 W/K strap (the smaller hardware request).
- ``lever_summary`` gives, per lever value, the best steady and cyclic hot margins over
  all designs and among ``cold_ok`` designs, and paired mean effects of swapping a
  kickplate finish and of AZ-93 against silver Teflon over the Jetson, every other lever
  fixed.
"""

import itertools
import math
from collections.abc import Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace

from .finishes import get_finish
from .payload import PLATE_EXPOSED_MAX_M2, DesignConfig
from .studies import (
    BASELINE,
    LIMIT_HOT,
    LIMIT_SURVIVAL,
    LabeledSpec,
    NamedDesign,
    OffRunRow,
    ResultRow,
    Settings,
    attitude_survey,
    b_hot_spec,
    c_cold_spec,
    full_settings,
    pmap,
    quick_settings,
    rows_from_solved,
    solve_spec,
    survey_attitudes,
)
from .types import CORNER_COLD, CORNER_NOMINAL

KICK_OPTIONS: tuple[str, ...] = ("az93", "silver_teflon_10mil")
JETSON_OPTIONS: tuple[str, ...] = ("black_anodize", "silver_teflon_10mil", "az93")
LOW_ALPHA_JETSON: tuple[str, ...] = ("silver_teflon_10mil", "az93")  # core of the factorial
CAVITY_OPTIONS: tuple[str, ...] = ("black_anodize", "polished_al")
ASSEMBLY_OPTIONS: tuple[str, ...] = ("black_anodize", "chromate")
COVER_OPTIONS: tuple[str, ...] = ("az93", "polished_al")
PLATE_OPTIONS_M2: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, PLATE_EXPOSED_MAX_M2)
STRAP_OPTIONS_W_PER_K: tuple[float | None, ...] = (None, 0.5, 0.8)
HEAT_PIPE_OPTIONS: tuple[bool, ...] = (False, True)
SEARCH_LEVERS: tuple[str, ...] = (
    "port_kickplate_finish",
    "starboard_kickplate_finish",
    "jetson_outer_finish",
    "cavity_finish",
    "assembly_finish",
    "cover_finish",
    "plate_exposed_area_m2",
    "camera_strap_g_w_per_k",
    "heat_pipe",
)
HOT_BRACKET_BETAS: tuple[float, ...] = (0.0, 15.0, 30.0, 75.0)
COLD_BRACKET_BETAS: tuple[float, ...] = (-75.0, -60.0, -45.0, 0.0)
STAGE2_COLD_SLACK_C: float = -2.0  # steady cold margin accepted into stage 2
OFF_WARM_LIMIT_C: float = 60.0  # GIVEN lens hot limit, used for the warm off-facility side
ROLE_BEST_HOT = "BEST_HOT"
ROLE_BEST_MIN_PLATE = "BEST_MIN_PLATE"
ROLE_BEST_BALANCED = "BEST_BALANCED"
ROLE_BEST_STRAP_ASBUILT = "BEST_STRAP_ASBUILT"
ROLE_BEST_COATINGS_ONLY = "BEST_COATINGS_ONLY"
ROLE_BEST_STRAP_0P5 = "BEST_STRAP_0P5"
AZ93_PREFER_K: float = 0.5  # hot margin an all-AZ-93 design may give up to take a role
COLD_CORNER_BAND_K: float = 1.0  # stage 3 covers cold lens margins within this of 0
REFERENCE_DUTY: float = 0.5  # duty cycle of the ranking (BASELINE hot schedule)
RANKING_CORNER: str = CORNER_NOMINAL.name


@dataclass(slots=True, frozen=True)
class SearchSettings:
    """Grid sizes of the design search.

    Inputs:
        base (Settings): numerical settings and the beta grid (``tcs.studies``).
        off_betas (tuple[float, ...]): betas of the off-facility attitude scan.
        n_top_hot (int): stage-2 candidates taken by steady hot margin.
        n_top_per_plate (int): stage-2 candidates taken per plate area.
        n_top_asbuilt (int): least number of as-built-strap stage-2 candidates.
        n_top_table (int): ranked designs written to the top table.
        quick (bool): tiny factorial for tests.
    """

    base: Settings
    off_betas: tuple[float, ...]
    n_top_hot: int
    n_top_per_plate: int
    n_top_asbuilt: int
    n_top_table: int
    quick: bool


def full_search_settings() -> SearchSettings:
    """Return the settings of the full search.

    Outputs: SearchSettings (full numerics, off-facility betas -75 and +75 deg).
    """
    return SearchSettings(full_settings(), (-75.0, 75.0), 120, 25, 30, 25, False)


def quick_search_settings() -> SearchSettings:
    """Return the settings of the tiny test search.

    Outputs: SearchSettings (quick numerics, 4 designs, one off-facility beta).
    """
    return SearchSettings(quick_settings(), (-75.0,), 4, 2, 2, 4, True)


@dataclass(slots=True, frozen=True)
class SearchDesign:
    """One point of the factorial.

    Inputs: port, starboard, jetson, cavity, assembly, cover (str), finish keys;
    plate_area_m2 (float); strap_g_w_per_k (float | None), None for the rated strap;
    heat_pipe (bool).
    """

    port: str
    starboard: str
    jetson: str
    cavity: str
    assembly: str
    cover: str
    plate_area_m2: float
    strap_g_w_per_k: float | None
    heat_pipe: bool

    def key(self) -> str:
        """Return a compact, unique label.

        Outputs: str, for example ``P:az93|S:az93|J:black_anodize|...|HP:0``.
        """
        strap = "rated" if self.strap_g_w_per_k is None else f"{self.strap_g_w_per_k:g}"
        return (
            f"P:{self.port}|S:{self.starboard}|J:{self.jetson}|C:{self.cavity}"
            f"|A:{self.assembly}|V:{self.cover}|A_pl:{self.plate_area_m2:.3g}"
            f"|G:{strap}|HP:{int(self.heat_pipe)}"
        )

    def cfg(self) -> DesignConfig:
        """Return the design configuration (baseline for every other field).

        Outputs: DesignConfig.
        """
        return replace(
            DesignConfig(),
            port_kickplate_finish=self.port,
            starboard_kickplate_finish=self.starboard,
            jetson_outer_finish=self.jetson,
            cavity_finish=self.cavity,
            assembly_finish=self.assembly,
            cover_finish=self.cover,
            plate_exposed_area_m2=self.plate_area_m2,
            camera_strap_g_w_per_k=self.strap_g_w_per_k,
            heat_pipe=self.heat_pipe,
        )

    def named(self, name: str) -> NamedDesign:
        """Return the design with the baseline schedules and isolated mount.

        Inputs: name (str). Outputs: NamedDesign.
        """
        return replace(BASELINE, name=name, description=self.key(), cfg=self.cfg())


def search_space(ss: SearchSettings) -> list[SearchDesign]:
    """Return every design of the factorial.

    Inputs: ss (SearchSettings). Outputs: list[SearchDesign] (2880 in full, 4 quick).
    """
    if ss.quick:
        return [
            SearchDesign(
                "az93",
                "az93",
                "black_anodize",
                "black_anodize",
                "black_anodize",
                "az93",
                a,
                None,
                False,
            )
            for a in (0.0, 0.04)
        ] + [
            SearchDesign(
                "silver_teflon_10mil",
                "az93",
                "silver_teflon_10mil",
                "polished_al",
                "black_anodize",
                "az93",
                a,
                0.5,
                False,
            )
            for a in (0.0, 0.04)
        ]
    out: list[SearchDesign] = []
    for combo in itertools.product(
        KICK_OPTIONS,
        KICK_OPTIONS,
        JETSON_OPTIONS,
        CAVITY_OPTIONS,
        ASSEMBLY_OPTIONS,
        COVER_OPTIONS,
        PLATE_OPTIONS_M2,
        STRAP_OPTIONS_W_PER_K,
        HEAT_PIPE_OPTIONS,
    ):
        port, stbd, jet, cav, asm, cov, area, strap, pipe = combo
        out.append(SearchDesign(port, stbd, jet, cav, asm, cov, area, strap, pipe))
    return out


@dataclass(slots=True)
class SearchRow:
    """One design of the search with its stage-1 and stage-2 results.

    Inputs:
        design_key (str): ``SearchDesign.key``.
        port_kickplate_finish ... cover_finish (str); plate_exposed_area_m2 (float);
        camera_strap_g_w_per_k (float, NaN = rated 0.2 W/K strap); heat_pipe (bool).
        hot_margin_steady_c (float), hot_node_steady (str), hot_beta_steady_deg (float):
            stage 1 B-HOT worst raw margin over the limited nodes and the beta grid.
        cold_lens_margin_steady_c (float), cold_beta_steady_deg (float): stage 1 C-COLD
            worst lens survival margin.
        off_lens_min_c (float), off_lens_min_attitude (str): coldest off-facility lens.
        off_lens_max_c (float), off_lens_max_attitude (str): warmest off-facility lens.
        stage2 (bool): evaluated with cyclic transients.
        hot_margin_c (float), hot_node (str), hot_beta_deg (float): stage 2 B-HOT worst
            raw margin (NaN if not evaluated).
        cold_lens_margin_c (float), cold_beta_deg (float): stage 2 C-COLD lens survival.
        cold_turn_on_margin_c (float): stage 2 C-COLD worst turn-on margin.
        cold_lens_margin_cold_corner_c (float), cold_beta_cold_corner_deg (float): stage 3
            cyclic C-COLD lens survival margin at the COLD corner (NaN if not run).
        q_facility_conducted_w (float): mean conduction into the facility at the hot
            governing beta.
        converged (bool): every solve of the design converged.
        cold_ok (bool): stage 2 and cyclic C-COLD lens survival margin >= 0.
        hot_ok_at_ref_duty (bool): stage 2 and cyclic B-HOT worst margin >= 0 at the
            reference duty cycle.
        feasible (bool): cold_ok and hot_ok_at_ref_duty.
        pareto_plate, pareto_off_warm (bool): on the Pareto set (hot margin against plate
            area; hot margin against the off-facility warm lens).
        balanced_score_c (float): min(hot margin, 60 C - off_lens_max_c, cold lens margin).
        rank (int): rank by cyclic hot margin among cold_ok designs (0 = not ranked).
        role (str): winner roles, comma separated ("" if none).
    """

    design_key: str
    port_kickplate_finish: str
    starboard_kickplate_finish: str
    jetson_outer_finish: str
    cavity_finish: str
    assembly_finish: str
    cover_finish: str
    plate_exposed_area_m2: float
    camera_strap_g_w_per_k: float
    heat_pipe: bool
    hot_margin_steady_c: float
    hot_node_steady: str
    hot_beta_steady_deg: float
    cold_lens_margin_steady_c: float
    cold_beta_steady_deg: float
    off_lens_min_c: float
    off_lens_min_attitude: str
    off_lens_max_c: float
    off_lens_max_attitude: str
    stage2: bool
    hot_margin_c: float
    hot_node: str
    hot_beta_deg: float
    cold_lens_margin_c: float
    cold_beta_deg: float
    cold_turn_on_margin_c: float
    cold_lens_margin_cold_corner_c: float
    cold_beta_cold_corner_deg: float
    q_facility_conducted_w: float
    converged: bool
    cold_ok: bool
    hot_ok_at_ref_duty: bool
    feasible: bool
    pareto_plate: bool
    pareto_off_warm: bool
    balanced_score_c: float
    rank: int
    role: str


def _worst(rows: Sequence[ResultRow], kind: str, lens_only: bool) -> ResultRow | None:
    """Return the row with the smallest finite margin of one limit kind.

    Inputs: rows; kind (str); lens_only (bool), lens nodes only.
    Outputs: ResultRow | None.
    """
    sel = [
        r
        for r in rows
        if r.limit_kind == kind
        and math.isfinite(r.margin_c)
        and (not lens_only or r.node in ("vis_lens_front", "vis_lens_barrel", "swir_lens"))
    ]
    return min(sel, key=lambda r: r.margin_c) if sel else None


def _solve_rows(spec_list: Sequence[LabeledSpec], cyclic: bool, s: Settings) -> list[ResultRow]:
    """Solve cases and return limited-node rows with every limit kind.

    Inputs: spec_list; cyclic (bool); s (Settings). Outputs: list[ResultRow].
    """
    out: list[ResultRow] = []
    for item in spec_list:
        sol = solve_spec(item.spec, cyclic, s)
        out.extend(rows_from_solved(item, sol, "S6", False, False))
    return out


def _empty_row(d: SearchDesign) -> SearchRow:
    """Return a search row with only the design fields filled.

    Inputs: d (SearchDesign). Outputs: SearchRow.
    """
    nan = math.nan
    strap = nan if d.strap_g_w_per_k is None else d.strap_g_w_per_k
    return SearchRow(
        d.key(), d.port, d.starboard, d.jetson, d.cavity, d.assembly, d.cover,
        d.plate_area_m2, strap, d.heat_pipe,
        nan, "", nan, nan, nan, nan, "", nan, "",
        False, nan, "", nan, nan, nan, nan, nan, nan, nan, True, False, False, False, False,
        False, nan, 0, "",
    )  # fmt: skip


@dataclass(slots=True, frozen=True)
class StageTask:
    """A batch of designs for one search stage.

    Inputs: designs (tuple[SearchDesign, ...]); rows (tuple[SearchRow, ...]), stage-1
    rows of the same designs for stage 2 (empty for stage 1); ss (SearchSettings).
    """

    designs: tuple[SearchDesign, ...]
    rows: tuple[SearchRow, ...]
    ss: SearchSettings


def run_stage1(task: StageTask) -> list[SearchRow]:
    """Evaluate stage 1 (steady) for a batch of designs.

    Inputs: task (StageTask). Outputs: list[SearchRow].
    """
    s = task.ss.base
    atts = survey_attitudes(replace(s, n_random=0))
    out: list[SearchRow] = []
    for d in task.designs:
        row = _empty_row(d)
        nd = d.named(d.key())
        hot = _solve_rows(
            [LabeledSpec(b_hot_spec(nd, CORNER_NOMINAL, b), "", "") for b in s.betas], False, s
        )
        cold = _solve_rows(
            [LabeledSpec(c_cold_spec(nd, CORNER_NOMINAL, b), "", "") for b in s.betas], False, s
        )
        wh = _worst(hot, LIMIT_HOT, False)
        wc = _worst(cold, LIMIT_SURVIVAL, True)
        ok = all(r.converged for r in hot + cold)
        if wh is not None:
            row.hot_margin_steady_c, row.hot_node_steady, row.hot_beta_steady_deg = (
                wh.margin_c,
                wh.node,
                wh.beta_deg,
            )
        if wc is not None:
            row.cold_lens_margin_steady_c, row.cold_beta_steady_deg = wc.margin_c, wc.beta_deg
        off: list[OffRunRow] = attitude_survey(
            [(nd.name, nd.cfg)],
            atts,
            task.ss.off_betas,
            [(False, CORNER_NOMINAL), (True, CORNER_NOMINAL)],
            [False],
            s,
            None,
        )
        cold_off = [r for r in off if r.env == "COLD" and r.converged]
        warm_off = [r for r in off if r.env == "HOT" and r.converged]
        ok = ok and all(r.converged for r in off)
        if cold_off:
            c = min(cold_off, key=lambda r: r.t_lens_min_c)
            row.off_lens_min_c = c.t_lens_min_c
            row.off_lens_min_attitude = f"{c.attitude}/b{c.beta_deg:g}"
        if warm_off:
            w = max(warm_off, key=lambda r: r.t_lens_max_c)
            row.off_lens_max_c = w.t_lens_max_c
            row.off_lens_max_attitude = f"{w.attitude}/b{w.beta_deg:g}"
        row.converged = ok
        out.append(row)
    return out


def run_stage2(task: StageTask) -> list[SearchRow]:
    """Evaluate stage 2 (cyclic) for a batch of designs.

    Inputs: task (StageTask), with the stage-1 rows. Outputs: list[SearchRow] (copies).
    """
    s = task.ss.base
    out: list[SearchRow] = []
    for d, r1 in zip(task.designs, task.rows, strict=True):
        row = replace(r1)
        nd = d.named(d.key())
        hot_b = sorted(b for b in {*HOT_BRACKET_BETAS, r1.hot_beta_steady_deg} if math.isfinite(b))
        cold_b = sorted(
            b for b in {*COLD_BRACKET_BETAS, r1.cold_beta_steady_deg} if math.isfinite(b)
        )
        hot = _solve_rows(
            [LabeledSpec(b_hot_spec(nd, CORNER_NOMINAL, b), "", "") for b in hot_b], True, s
        )
        cold = _solve_rows(
            [LabeledSpec(c_cold_spec(nd, CORNER_NOMINAL, b), "", "") for b in cold_b], True, s
        )
        wh = _worst(hot, LIMIT_HOT, False)
        wc = _worst(cold, LIMIT_SURVIVAL, True)
        wt = _worst(cold, "min_turn_on", False)
        row.stage2 = True
        row.converged = r1.converged and all(r.converged for r in hot + cold)
        if wh is not None:
            row.hot_margin_c, row.hot_node, row.hot_beta_deg = wh.margin_c, wh.node, wh.beta_deg
            row.q_facility_conducted_w = wh.q_facility_conducted_w
        if wc is not None:
            row.cold_lens_margin_c, row.cold_beta_deg = wc.margin_c, wc.beta_deg
        if wt is not None:
            row.cold_turn_on_margin_c = wt.margin_c
        out.append(row)
    return out


def run_stage3(task: StageTask) -> list[SearchRow]:
    """Evaluate the cold-corner cyclic lens margin for a batch of stage-2 designs.

    Inputs: task (StageTask), with the stage-2 rows. Outputs: list[SearchRow] (copies).
    """
    s = task.ss.base
    out: list[SearchRow] = []
    for d, r2 in zip(task.designs, task.rows, strict=True):
        row = replace(r2)
        nd = d.named(d.key())
        betas = sorted(b for b in {*COLD_BRACKET_BETAS, r2.cold_beta_deg} if math.isfinite(b))
        cold = _solve_rows(
            [LabeledSpec(c_cold_spec(nd, CORNER_COLD, b), "", "") for b in betas], True, s
        )
        wc = _worst(cold, LIMIT_SURVIVAL, True)
        row.converged = r2.converged and all(r.converged for r in cold)
        if wc is not None:
            row.cold_lens_margin_cold_corner_c = wc.margin_c
            row.cold_beta_cold_corner_deg = wc.beta_deg
        out.append(row)
    return out


def is_core(d: SearchDesign) -> bool:
    """Return whether a design belongs to the exhaustively evaluated core.

    Inputs: d (SearchDesign). Outputs: bool: black-anodize assembly, silver Teflon or AZ-93
    over the Jetson, no heat pipe.
    """
    return d.assembly == "black_anodize" and d.jetson in LOW_ALPHA_JETSON and not d.heat_pipe


def _pareto(rows: Sequence[SearchRow], cost: str) -> set[str]:
    """Return the keys of the Pareto set: maximize hot margin, minimize a cost.

    Inputs: rows (Sequence[SearchRow]), feasible stage-2 rows; cost (str): "plate" for
    the exposed plate area, "off_warm" for the off-facility warm lens temperature.
    Outputs: set[str] of design keys.
    """

    def c(r: SearchRow) -> float:
        """Return the cost of one row."""
        return r.plate_exposed_area_m2 if cost == "plate" else r.off_lens_max_c

    out: set[str] = set()
    for r in rows:
        dominated = any(
            (o.hot_margin_c >= r.hot_margin_c and c(o) <= c(r))
            and (o.hot_margin_c > r.hot_margin_c or c(o) < c(r))
            for o in rows
        )
        if not dominated:
            out.add(r.design_key)
    return out


def _stage2_candidates(
    rows: Sequence[SearchRow], designs: Sequence[SearchDesign], ss: SearchSettings
) -> list[int]:
    """Pick the stage-2 candidates from the stage-1 rows.

    Inputs: rows; designs (same order); ss (SearchSettings).
    Outputs: list[int], indices into ``rows``: every core design, plus the steady-based
    selection among the other designs.
    """
    core = {i for i, d in enumerate(designs) if is_core(d)}
    ok = [
        i
        for i, r in enumerate(rows)
        if i not in core
        and r.converged
        and math.isfinite(r.hot_margin_steady_c)
        and r.cold_lens_margin_steady_c >= STAGE2_COLD_SLACK_C
    ]
    by_hot = sorted(ok, key=lambda i: -rows[i].hot_margin_steady_c)
    pick: set[int] = set(by_hot[: ss.n_top_hot])
    for area in {rows[i].plate_exposed_area_m2 for i in ok}:
        same = [i for i in by_hot if rows[i].plate_exposed_area_m2 == area]
        pick.update(same[: ss.n_top_per_plate])
    asbuilt = [i for i in by_hot if math.isnan(rows[i].camera_strap_g_w_per_k)]
    areas = sorted({rows[i].plate_exposed_area_m2 for i in asbuilt})
    if areas:
        per = math.ceil(ss.n_top_asbuilt / len(areas))
        for area in areas:
            pick.update([i for i in asbuilt if rows[i].plate_exposed_area_m2 == area][:per])
    pseudo = [replace(rows[i], hot_margin_c=rows[i].hot_margin_steady_c) for i in ok]
    for cost in ("plate", "off_warm"):
        keys = _pareto(pseudo, cost)
        pick.update(i for i in ok if rows[i].design_key in keys)
    return sorted(pick | core)


def rank_and_select(rows: list[SearchRow]) -> list[SearchRow]:
    """Rank the stage-2 designs, mark the Pareto sets and the winners.

    Inputs: rows (list[SearchRow]), modified in place. Outputs: the same list.
    """
    cand = [r for r in rows if r.stage2 and r.converged and math.isfinite(r.hot_margin_c)]
    for r in cand:
        r.cold_ok = math.isfinite(r.cold_lens_margin_c) and r.cold_lens_margin_c >= 0.0
        r.hot_ok_at_ref_duty = r.hot_margin_c >= 0.0
        r.feasible = r.cold_ok and r.hot_ok_at_ref_duty
        r.balanced_score_c = min(
            r.hot_margin_c, OFF_WARM_LIMIT_C - r.off_lens_max_c, r.cold_lens_margin_c
        )
    feas = [r for r in cand if r.cold_ok]
    for i, r in enumerate(sorted(feas, key=lambda r: -r.hot_margin_c)):
        r.rank = i + 1
    plate_keys = _pareto(feas, "plate")
    warm_keys = _pareto(feas, "off_warm")
    for r in feas:
        r.pareto_plate = r.design_key in plate_keys
        r.pareto_off_warm = r.design_key in warm_keys
    roles: dict[str, list[str]] = {}
    for ch in select_roles(feas):
        roles.setdefault(ch.chosen.design_key, []).append(ch.role)
    for r in rows:
        if r.design_key in roles:
            r.role = ",".join(roles[r.design_key])
    return rows


def all_az93(r: SearchRow) -> bool:
    """Return whether both kickplates and the Jetson face are AZ-93.

    Inputs: r (SearchRow). Outputs: bool.
    """
    return (
        r.port_kickplate_finish == "az93"
        and r.starboard_kickplate_finish == "az93"
        and r.jetson_outer_finish == "az93"
    )


@dataclass(slots=True, frozen=True)
class RoleChoice:
    """How one role was filled.

    Inputs: role (str); best (SearchRow), the role winner by its metric; chosen
    (SearchRow), the design that takes the role (an all-AZ-93 design within
    ``AZ93_PREFER_K``, else ``best``); az93_preferred (bool).
    """

    role: str
    best: SearchRow
    chosen: SearchRow
    az93_preferred: bool


def select_roles(cold_ok_rows: Sequence[SearchRow]) -> list[RoleChoice]:
    """Fill every role from the cold_ok stage-2 rows.

    Inputs: cold_ok_rows (Sequence[SearchRow]). Outputs: list[RoleChoice] (roles with no
    candidate are left out).
    Notes: see the module notes for the role definitions and the AZ-93 preference.
    """
    feas = list(cold_ok_rows)
    out: list[RoleChoice] = []
    if not feas:
        return out

    def hot(r: SearchRow) -> float:
        """Return the hot margin."""
        return r.hot_margin_c

    def pick(role: str, cands: list[SearchRow], best: SearchRow, bal: bool) -> None:
        """Apply the AZ-93 preference and record the choice."""
        alt = [
            r
            for r in cands
            if all_az93(r)
            and r.hot_margin_c >= best.hot_margin_c - AZ93_PREFER_K
            and (not bal or r.balanced_score_c >= best.balanced_score_c - AZ93_PREFER_K)
        ]
        chosen = best
        if alt and not all_az93(best):
            chosen = max(alt, key=hot)
        out.append(RoleChoice(role, best, chosen, chosen is not best))

    pick(ROLE_BEST_HOT, feas, max(feas, key=hot), False)
    closing = [r for r in feas if r.hot_margin_c >= 0.0]
    if closing:
        mp = min(closing, key=lambda r: (r.plate_exposed_area_m2, -r.hot_margin_c))
        same = [r for r in closing if r.plate_exposed_area_m2 == mp.plate_exposed_area_m2]
    else:
        top5 = sorted(feas, key=lambda r: -r.hot_margin_c)[:5]
        mp = min(top5, key=lambda r: (r.plate_exposed_area_m2, -r.hot_margin_c))
        same = [mp]
    pick(ROLE_BEST_MIN_PLATE, same, mp, False)
    bal_best = max(feas, key=lambda r: (r.balanced_score_c, -r.plate_exposed_area_m2))
    pick(ROLE_BEST_BALANCED, feas, bal_best, True)
    asb = [r for r in feas if math.isnan(r.camera_strap_g_w_per_k)]
    if asb:
        pick(ROLE_BEST_STRAP_ASBUILT, asb, max(asb, key=hot), False)
    coat = [r for r in asb if r.plate_exposed_area_m2 == 0.0]
    if coat:
        pick(ROLE_BEST_COATINGS_ONLY, coat, max(coat, key=hot), False)
    half = [r for r in feas if r.camera_strap_g_w_per_k == 0.5]
    if half:
        pick(ROLE_BEST_STRAP_0P5, half, max(half, key=hot), False)
    return out


def design_search(ss: SearchSettings, executor: Executor | None = None) -> list[SearchRow]:
    """S6: run the two-stage factorial search.

    Inputs: ss (SearchSettings); executor (Executor | None).
    Outputs: list[SearchRow], every design, in factorial order, ranked and with roles.
    """
    designs = search_space(ss)
    size = max(1, math.ceil(len(designs) / 160))
    tasks = [StageTask(tuple(designs[i : i + size]), (), ss) for i in range(0, len(designs), size)]
    rows: list[SearchRow] = []
    for part in pmap(executor, run_stage1, tasks):
        rows.extend(part)
    idx = _stage2_candidates(rows, designs, ss)
    t2 = [
        StageTask(
            tuple(designs[i] for i in idx[k : k + 2]), tuple(rows[i] for i in idx[k : k + 2]), ss
        )
        for k in range(0, len(idx), 2)
    ]
    done: list[SearchRow] = []
    for part in pmap(executor, run_stage2, t2):
        done.extend(part)
    for i, r in zip(idx, done, strict=True):
        rows[i] = r
    rank_and_select(rows)
    idx3 = [
        i
        for i, r in enumerate(rows)
        if r.stage2
        and (
            r.role
            or (
                math.isfinite(r.cold_lens_margin_c)
                and abs(r.cold_lens_margin_c) <= COLD_CORNER_BAND_K
            )
        )
    ]
    t3 = [
        StageTask(
            tuple(designs[i] for i in idx3[k : k + 2]), tuple(rows[i] for i in idx3[k : k + 2]), ss
        )
        for k in range(0, len(idx3), 2)
    ]
    done3: list[SearchRow] = []
    for part in pmap(executor, run_stage3, t3):
        done3.extend(part)
    for i, r in zip(idx3, done3, strict=True):
        rows[i] = r
    return rows


def top_rows(rows: Sequence[SearchRow], n: int) -> list[SearchRow]:
    """Return the winners, the Pareto designs and the ``n`` best ranked designs.

    Inputs: rows; n (int). Outputs: list[SearchRow] sorted by rank (winners first).
    """
    sel = [r for r in rows if r.role or (0 < r.rank <= n) or r.pareto_plate or r.pareto_off_warm]
    return sorted(sel, key=lambda r: (0 if r.role else 1, r.rank if r.rank > 0 else 10**9))


def winner_design(row: SearchRow) -> SearchDesign:
    """Return the factorial point of a search row.

    Inputs: row (SearchRow). Outputs: SearchDesign.
    """
    strap = None if math.isnan(row.camera_strap_g_w_per_k) else row.camera_strap_g_w_per_k
    for name in (row.port_kickplate_finish, row.cover_finish):
        get_finish(name)
    return SearchDesign(
        row.port_kickplate_finish,
        row.starboard_kickplate_finish,
        row.jetson_outer_finish,
        row.cavity_finish,
        row.assembly_finish,
        row.cover_finish,
        row.plate_exposed_area_m2,
        strap,
        row.heat_pipe,
    )


def search_summary(rows: Sequence[SearchRow]) -> dict[str, object]:
    """Return the S6 headline numbers for the summary file.

    Inputs: rows (Sequence[SearchRow]). Outputs: dict.
    """

    def entry(r: SearchRow) -> dict[str, object]:
        """Return one winner entry."""
        return {
            "design_key": r.design_key,
            "hot_margin_c": round(r.hot_margin_c, 2),
            "hot_node": r.hot_node,
            "hot_beta_deg": r.hot_beta_deg,
            "cold_lens_margin_c": round(r.cold_lens_margin_c, 2),
            "cold_turn_on_margin_c": round(r.cold_turn_on_margin_c, 2),
            "cold_lens_margin_cold_corner_c": None
            if math.isnan(r.cold_lens_margin_cold_corner_c)
            else round(r.cold_lens_margin_cold_corner_c, 2),
            "off_lens_min_c": round(r.off_lens_min_c, 2),
            "off_lens_max_c": round(r.off_lens_max_c, 2),
            "plate_exposed_area_m2": r.plate_exposed_area_m2,
            "q_facility_conducted_w": round(r.q_facility_conducted_w, 3),
        }

    winners: dict[str, object] = {}
    for r in rows:
        for role in r.role.split(","):
            if role:
                winners[role] = entry(r)
    return {
        "definition": (
            "Full factorial over the passive levers; stage 1 steady for every design, "
            "stage 2 cyclic at the nominal corner for the candidates; cold_ok = cyclic "
            "C-COLD lens survival margin >= 0 with the Jetson idle at 10 W; "
            "hot_ok_at_ref_duty = cyclic B-HOT worst raw margin >= 0 at the reference duty "
            "cycle (one window centred on orbit noon); feasible = both; cold_ok designs "
            "are ranked by the cyclic B-HOT worst raw margin."
        ),
        "reference_duty": REFERENCE_DUTY,
        "ranking_corner": RANKING_CORNER,
        "levers": list(SEARCH_LEVERS),
        "n_designs": len(rows),
        "n_stage2": sum(1 for r in rows if r.stage2),
        "n_cold_ok": sum(1 for r in rows if r.cold_ok),
        "n_feasible": sum(1 for r in rows if r.feasible),
        "n_stage2_asbuilt_strap": sum(
            1 for r in rows if r.stage2 and math.isnan(r.camera_strap_g_w_per_k)
        ),
        "n_nonconverged": sum(1 for r in rows if not r.converged),
        "winners": winners,
        "role_choices": {
            ch.role: {
                "chosen": ch.chosen.design_key,
                "best_by_metric": ch.best.design_key,
                "az93_preferred": ch.az93_preferred,
                "hot_margin_given_up_k": round(ch.best.hot_margin_c - ch.chosen.hot_margin_c, 3),
            }
            for ch in select_roles([r for r in rows if r.cold_ok])
        },
        "az93_prefer_k": AZ93_PREFER_K,
        "cold_ok_note": (
            "cold_ok is decided at the nominal corner with a 0 K threshold (the cyclic "
            "tolerance is 0.02 K); cold_lens_margin_cold_corner_c gives the cold corner "
            "for named designs and designs within 1 K of the threshold."
        ),
        "n_stage2_core": sum(1 for r in rows if r.stage2 and _row_is_core(r)),
        "lever_summary": lever_summary(rows),
    }


def _lever_value(r: SearchRow, lever: str) -> str:
    """Return the value of one lever of a row as text.

    Inputs: r (SearchRow); lever (str), a ``SEARCH_LEVERS`` name. Outputs: str.
    """
    if lever == "port_kickplate_finish":
        return r.port_kickplate_finish
    if lever == "starboard_kickplate_finish":
        return r.starboard_kickplate_finish
    if lever == "jetson_outer_finish":
        return r.jetson_outer_finish
    if lever == "cavity_finish":
        return r.cavity_finish
    if lever == "assembly_finish":
        return r.assembly_finish
    if lever == "cover_finish":
        return r.cover_finish
    if lever == "plate_exposed_area_m2":
        return f"{r.plate_exposed_area_m2:.3g}"
    if lever == "camera_strap_g_w_per_k":
        g = r.camera_strap_g_w_per_k
        return "rated" if math.isnan(g) else f"{g:g}"
    return str(r.heat_pipe)


def _paired(rows: Sequence[SearchRow], ports: bool, stbd: bool) -> dict[str, object]:
    """Return the paired effect of switching kickplates from AZ-93 to silver Teflon.

    Inputs: rows; ports, stbd (bool), which kickplates switch (both for a joint swap).
    Outputs: dict: steady and cyclic mean / min / max change of the hot margin and the
    cold lens margin, and the number of pairs (cyclic pairs need both designs in stage 2).
    """
    st = "silver_teflon_10mil"
    by_key: dict[tuple[str, ...], SearchRow] = {}
    for r in rows:
        rest = tuple(_lever_value(r, lv) for lv in SEARCH_LEVERS[2:])
        by_key[(r.port_kickplate_finish, r.starboard_kickplate_finish, *rest)] = r
    d_hot: list[float] = []
    d_cold: list[float] = []
    c_hot: list[float] = []
    c_cold: list[float] = []
    for key, a in by_key.items():
        port_a, stbd_a = key[0], key[1]
        if (ports and port_a != "az93") or (stbd and stbd_a != "az93"):
            continue
        twin = (st if ports else port_a, st if stbd else stbd_a, *key[2:])
        b = by_key.get(twin)
        if b is None:
            continue
        d_hot.append(b.hot_margin_steady_c - a.hot_margin_steady_c)
        d_cold.append(b.cold_lens_margin_steady_c - a.cold_lens_margin_steady_c)
        if a.stage2 and b.stage2:
            c_hot.append(b.hot_margin_c - a.hot_margin_c)
            c_cold.append(b.cold_lens_margin_c - a.cold_lens_margin_c)

    def stats(v: list[float]) -> dict[str, float | None]:
        """Return mean, min and max of a list (None if empty)."""
        ok = [x for x in v if math.isfinite(x)]
        if not ok:
            return {"mean": None, "min": None, "max": None}
        return {
            "mean": round(sum(ok) / len(ok), 3),
            "min": round(min(ok), 3),
            "max": round(max(ok), 3),
        }

    return {
        "n_pairs_steady": len(d_hot),
        "n_pairs_cyclic": len(c_hot),
        "steady_hot_margin_change_k": stats(d_hot),
        "steady_cold_lens_margin_change_k": stats(d_cold),
        "cyclic_hot_margin_change_k": stats(c_hot),
        "cyclic_cold_lens_margin_change_k": stats(c_cold),
    }


def lever_summary(rows: Sequence[SearchRow]) -> dict[str, object]:
    """Return the per-lever summary of the search table.

    Inputs: rows (Sequence[SearchRow]), the full table.
    Outputs: dict: ``per_value`` (lever -> value -> best steady and best cyclic hot
    margin, count) and ``kickplate_swap`` (paired AZ-93 to silver Teflon 10 mil effect for
    the port plate, the starboard plate and both, every other lever fixed).
    """
    per: dict[str, dict[str, dict[str, object]]] = {}
    for lv in SEARCH_LEVERS:
        groups: dict[str, list[SearchRow]] = {}
        for r in rows:
            groups.setdefault(_lever_value(r, lv), []).append(r)
        per[lv] = {}
        for val, rs in sorted(groups.items()):
            steady = [r.hot_margin_steady_c for r in rs if math.isfinite(r.hot_margin_steady_c)]
            cyc = [r.hot_margin_c for r in rs if r.stage2 and math.isfinite(r.hot_margin_c)]
            cyc_ok = [r.hot_margin_c for r in rs if r.cold_ok and math.isfinite(r.hot_margin_c)]
            per[lv][val] = {
                "n": len(rs),
                "best_steady_hot_margin_c": round(max(steady), 2) if steady else None,
                "best_cyclic_hot_margin_c": round(max(cyc), 2) if cyc else None,
                "n_cyclic": len(cyc),
                "best_cyclic_hot_margin_cold_ok_c": round(max(cyc_ok), 2) if cyc_ok else None,
                "n_cold_ok": len(cyc_ok),
            }
    return {
        "per_value": per,
        "kickplate_swap": {
            "port": _paired(rows, True, False),
            "starboard": _paired(rows, False, True),
            "both": _paired(rows, True, True),
        },
        "jetson_az93_vs_silver_teflon": _paired_jetson(rows),
    }


def _row_is_core(r: SearchRow) -> bool:
    """Return whether a row belongs to the exhaustive core (see ``is_core``).

    Inputs: r (SearchRow). Outputs: bool.
    """
    return (
        r.assembly_finish == "black_anodize"
        and r.jetson_outer_finish in LOW_ALPHA_JETSON
        and not r.heat_pipe
    )


def _paired_jetson(rows: Sequence[SearchRow]) -> dict[str, object]:
    """Return the paired effect of AZ-93 against silver Teflon 10 mil over the Jetson.

    Inputs: rows (Sequence[SearchRow]).
    Outputs: dict: mean / min / max of (AZ-93 minus silver Teflon) for the steady and
    cyclic hot margin and cold lens margin, every other lever fixed, with pair counts.
    """
    others = [lv for lv in SEARCH_LEVERS if lv != "jetson_outer_finish"]
    by_key: dict[tuple[str, ...], dict[str, SearchRow]] = {}
    for r in rows:
        key = tuple(_lever_value(r, lv) for lv in others)
        by_key.setdefault(key, {})[r.jetson_outer_finish] = r
    fields: dict[str, list[float]] = {
        "steady_hot_margin_change_k": [],
        "steady_cold_lens_margin_change_k": [],
        "cyclic_hot_margin_change_k": [],
        "cyclic_cold_lens_margin_change_k": [],
    }
    for grp in by_key.values():
        a = grp.get("az93")
        b = grp.get("silver_teflon_10mil")
        if a is None or b is None:
            continue
        fields["steady_hot_margin_change_k"].append(a.hot_margin_steady_c - b.hot_margin_steady_c)
        fields["steady_cold_lens_margin_change_k"].append(
            a.cold_lens_margin_steady_c - b.cold_lens_margin_steady_c
        )
        if a.stage2 and b.stage2:
            fields["cyclic_hot_margin_change_k"].append(a.hot_margin_c - b.hot_margin_c)
            fields["cyclic_cold_lens_margin_change_k"].append(
                a.cold_lens_margin_c - b.cold_lens_margin_c
            )
    out: dict[str, object] = {
        "n_pairs_steady": len(fields["steady_hot_margin_change_k"]),
        "n_pairs_cyclic": len(fields["cyclic_hot_margin_change_k"]),
    }
    for name, vals in fields.items():
        ok = [v for v in vals if math.isfinite(v)]
        out[name] = (
            {
                "mean": round(sum(ok) / len(ok), 3),
                "min": round(min(ok), 3),
                "max": round(max(ok), 3),
            }
            if ok
            else {"mean": None, "min": None, "max": None}
        )
    return out
