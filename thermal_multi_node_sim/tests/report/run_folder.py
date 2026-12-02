"""A small synthetic run folder in the layout of spec section 6, for the table and chart tests.

``build_run`` writes ``summary.csv``, ``margins.csv``, the histories and the peaks of one
environment with two regimes, four nodes and six cases, with made-up but consistent
numbers: orbit peaks inside the bounds, the settling transient tends to the peaks of its
reference, margins follow the limits. No solver, no trace.

Every number is rounded to the precision of its table cell, so the rows of
``summary_rows``, ``history_of`` and ``peak_rows`` equal the rows read back.
"""

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

from tcs.inputs.case_schema import CaseKind
from tcs.report.limits import Regime, regime_of
from tcs.report.tables import (
    History,
    HistoryRow,
    PeakRow,
    SummaryRow,
    case_dir,
    history_path,
    input_dir,
    margin_rows,
    margins_path,
    peaks_path,
    summary_path,
    write_history,
    write_margins,
    write_peaks,
    write_summary,
)

ROOT = Path(__file__).resolve().parents[2]
GRAPH = "synthetic"
CASES = "synthetic_cases"
ENVIRONMENT = "on_facility"
ATTITUDE = "XVV_POS"
NODES: tuple[str, ...] = ("jetson", "vis_camera", "swir_lens", "tray")

BOUND_HOT = "of_hot_bound"
BOUND_COLD = "of_cold_bound_off"
ORBIT_HOT = "of_imaging_hot"
ORBIT_COLD = "of_off_cold"
SETTLE = "of_imaging_settle"
POWER_LOSS = "of_power_loss"
CASE_IDS: tuple[str, ...] = (BOUND_HOT, BOUND_COLD, ORBIT_HOT, ORBIT_COLD, SETTLE, POWER_LOSS)
HISTORY_CASES: tuple[str, ...] = (ORBIT_HOT, ORBIT_COLD, SETTLE)
PEAK_CASES: tuple[str, ...] = (SETTLE, POWER_LOSS)

HIGH_FLUXES: tuple[str, ...] = ("high_albedo", "high_combined", "high_olr")
LOW_FLUXES: tuple[str, ...] = ("low_albedo", "low_combined", "low_olr")
HOT_OFFSETS_K: tuple[float, ...] = (-1.0, 0.0, 1.5)
COLD_OFFSETS_K: tuple[float, ...] = (1.0, 0.5, 0.0)

PERIOD_S = 5560.0
SAMPLES = 60
ECLIPSE: tuple[float, float] = (0.32, 0.68)
SETTLE_ORBITS = 8
POWER_LOSS_ORBITS = 3
SETTLE_TOL_K = 0.1


@dataclass(slots=True, frozen=True)
class NodeSpec:
    """Made-up behaviour of one node (deg C).

    Inputs: hot_mean, hot_amp, cold_mean, cold_amp (float): imaging and off orbits;
        start_gap (float): settling transient distance at the start;
        operating, survival (tuple[float | None, float | None]): cold and hot limits.
    """

    hot_mean: float
    hot_amp: float
    cold_mean: float
    cold_amp: float
    start_gap: float
    operating: tuple[float | None, float | None]
    survival: tuple[float | None, float | None]


SPECS: dict[str, NodeSpec] = {
    "jetson": NodeSpec(40.0, 6.0, -15.0, 3.0, 26.0, (-20.0, 90.0), (None, None)),
    "vis_camera": NodeSpec(25.0, 4.0, -18.0, 3.0, 10.0, (-5.0, 45.0), (-25.0, 60.0)),
    "swir_lens": NodeSpec(20.0, 3.0, -14.0, 3.0, 8.0, (-20.0, 60.0), (-20.0, 60.0)),
    "tray": NodeSpec(10.0, 12.0, -30.0, 12.0, 15.0, (None, None), (None, None)),
}


def _t3(value: float) -> float:
    """Round to the 0.001 of a temperature cell."""
    return round(value, 3)


def _limits(node: str, regime: Regime) -> tuple[float | None, float | None]:
    """Cold and hot limit of a node in a regime (deg C)."""
    spec = SPECS[node]
    return spec.survival if regime is Regime.SURVIVAL else spec.operating


def _orbit_temp(node: str, hot: bool, t_s: float) -> float:
    """Temperature of a node on the imaging (hot) or off orbit at time t_s from noon."""
    spec = SPECS[node]
    mean, amp = (spec.hot_mean, spec.hot_amp) if hot else (spec.cold_mean, spec.cold_amp)
    return mean + amp * math.cos(2.0 * math.pi * t_s / PERIOD_S)


def _sunlit(t_s: float) -> bool:
    """Eclipse in the middle part of every orbit."""
    phase = (t_s % PERIOD_S) / PERIOD_S
    return not ECLIPSE[0] <= phase < ECLIPSE[1]


def _times(orbits: int) -> list[float]:
    """Output times of a run of whole orbits, rounded to the 0.001 s of a time cell."""
    return [round(k * PERIOD_S / SAMPLES, 3) for k in range(orbits * SAMPLES)]


def _temp(case: str, node: str, t_s: float) -> float:
    """Temperature of a node in a case with history or peaks at time t_s."""
    if case == ORBIT_HOT:
        return _orbit_temp(node, True, t_s)
    if case == ORBIT_COLD:
        return _orbit_temp(node, False, t_s)
    if case == SETTLE:
        gap = SPECS[node].start_gap * math.exp(-t_s / PERIOD_S)
        return _orbit_temp(node, True, t_s) - gap
    return _orbit_temp(node, False, t_s) + 5.0 * math.exp(-t_s / PERIOD_S)


def _mode(case: str, t_s: float) -> str:
    """Power mode in force in a case at time t_s."""
    if case in (ORBIT_HOT, SETTLE):
        return "imaging" if _sunlit(t_s) else "idle"
    return "off"


def _orbits(case: str) -> int:
    """Orbits of the output of a case."""
    if case == SETTLE:
        return SETTLE_ORBITS
    if case == POWER_LOSS:
        return POWER_LOSS_ORBITS
    return 1


def history_of(case: str) -> History:
    """History table of a case in ``HISTORY_CASES`` (or the power-loss run)."""
    rows = tuple(
        HistoryRow(t, _sunlit(t), _mode(case, t), tuple(_t3(_temp(case, n, t)) for n in NODES))
        for t in _times(_orbits(case))
    )
    return History(NODES, rows)


def _reference(case: str) -> str | None:
    """Reference orbit case of a settling transient."""
    return ORBIT_HOT if case == SETTLE else None


def peak_rows(case: str) -> list[PeakRow]:
    """Per-orbit peaks of a transient in ``PEAK_CASES``, from its history samples."""
    history = history_of(case)
    reference = _reference(case)
    ref_peaks = None if reference is None else _peaks(history_of(reference))
    out: list[PeakRow] = []
    for orbit in range(1, _orbits(case) + 1):
        part = history.rows[(orbit - 1) * SAMPLES : orbit * SAMPLES]
        for i, node in enumerate(NODES):
            t_max = max(row.temps_c[i] for row in part)
            t_min = min(row.temps_c[i] for row in part)
            if ref_peaks is None:
                out.append(PeakRow(orbit, node, t_max, t_min, None, None, None))
                continue
            d_max = _t3(t_max - ref_peaks[node][0])
            d_min = _t3(t_min - ref_peaks[node][1])
            settled = abs(d_max) <= SETTLE_TOL_K and abs(d_min) <= SETTLE_TOL_K
            out.append(PeakRow(orbit, node, t_max, t_min, d_max, d_min, settled))
    return out


def _peaks(history: History) -> dict[str, tuple[float, float]]:
    """Largest and smallest temperature of each node over a whole history."""
    out: dict[str, tuple[float, float]] = {}
    for i, node in enumerate(NODES):
        values = [row.temps_c[i] for row in history.rows]
        out[node] = (max(values), min(values))
    return out


def settle_orbit() -> int:
    """Settling orbit of the payload in the settling transient (largest over the nodes)."""
    rows = peak_rows(SETTLE)
    last = 0
    for node in NODES:
        mine = [row for row in rows if row.node == node]
        entry = len(mine) + 1
        for row in reversed(mine):
            if not row.settled:
                break
            entry = row.orbit
        last = max(last, entry)
    return last


@dataclass(slots=True, frozen=True)
class _Point:
    """The point cells of a case."""

    kind: CaseKind
    pose: str
    beta_deg: float | None
    schedule: str | None
    duty: float | None
    mode: str | None
    life: str | None
    fluxes: tuple[str, ...]


POINTS: dict[str, _Point] = {
    BOUND_HOT: _Point(CaseKind.BOUND_HOT, "operating", None, None, None, "imaging", None,
                      HIGH_FLUXES),
    BOUND_COLD: _Point(CaseKind.BOUND_COLD, "stowed", None, None, None, "off", None, LOW_FLUXES),
    ORBIT_HOT: _Point(CaseKind.ORBIT, "operating", 75.0, "imaging", 0.5, None, "eol",
                      ("high_combined",)),
    ORBIT_COLD: _Point(CaseKind.ORBIT, "stowed", 0.0, "off", None, None, "bol", ("low_olr",)),
    SETTLE: _Point(CaseKind.TRANSIENT, "operating", 75.0, "imaging", 0.5, None, "eol",
                   ("high_combined",)),
    POWER_LOSS: _Point(CaseKind.TRANSIENT, "stowed", 0.0, "off", None, None, "bol",
                       ("low_olr",)),
}  # fmt: skip


def _row(
    case: str, flux: str, node: str, t_max: float, t_min: float, extra: dict[str, float | None]
) -> SummaryRow:
    """One summary row; ``extra`` holds the optional number cells by column name."""
    point = POINTS[case]
    regime = regime_of(point.mode if point.schedule is None else point.schedule)
    cold, hot = _limits(node, regime)
    margin_cold = None if cold is None else _t3(t_min - cold)
    margin_hot = None if hot is None else _t3(hot - t_max)
    is_bound = point.kind in (CaseKind.BOUND_HOT, CaseKind.BOUND_COLD)
    orbits = None if is_bound else _orbits(case)
    settle = settle_orbit() if case == SETTLE else None
    settle_h = None if settle is None else round(settle * PERIOD_S / 3600.0, 6)
    return SummaryRow(
        ENVIRONMENT, case, point.kind, regime, flux, point.life, point.pose, ATTITUDE, None,
        None, point.beta_deg, point.schedule, point.duty, point.mode, node, t_max, t_min,
        extra.get("t_mean_c"), extra.get("t_orbit_mean_c"), extra.get("max_rate_c_per_min"),
        cold, hot, margin_cold, margin_hot, True, orbits, settle, settle_h, 1.5e-09,
        0.25, 0.75, extra.get("envelope_load_w"), extra.get("envelope_beta_deg"),
        extra.get("envelope_angle_deg"),
    )  # fmt: skip


def summary_rows() -> list[SummaryRow]:
    """The rows of ``summary.csv``: case-file order, flux sets in study order, nodes."""
    rows: list[SummaryRow] = []
    for flux, offset in zip(HIGH_FLUXES, HOT_OFFSETS_K, strict=True):
        for node in NODES:
            spec = SPECS[node]
            t = _t3(spec.hot_mean + spec.hot_amp + 8.0 + offset)
            extra: dict[str, float | None] = {
                "envelope_load_w": round(2.0 + offset / 10.0, 6),
                "envelope_beta_deg": 75.0,
                "envelope_angle_deg": 0.0,
            }
            rows.append(_row(BOUND_HOT, flux, node, t, t, extra))
    for flux, offset in zip(LOW_FLUXES, COLD_OFFSETS_K, strict=True):
        for node in NODES:
            spec = SPECS[node]
            t = _t3(spec.cold_mean - spec.cold_amp - 6.0 + offset)
            rows.append(_row(BOUND_COLD, flux, node, t, t, {}))
    for case in (ORBIT_HOT, ORBIT_COLD, SETTLE, POWER_LOSS):
        history = history_of(case)
        peaks = _peaks(history)
        for i, node in enumerate(NODES):
            spec = SPECS[node]
            hot = case in (ORBIT_HOT, SETTLE)
            amp = spec.hot_amp if hot else spec.cold_amp
            values = [row.temps_c[i] for row in history.rows]
            extra = {
                "t_mean_c": _t3(sum(values) / len(values)),
                "max_rate_c_per_min": _t3(amp * 2.0 * math.pi / PERIOD_S * 60.0),
            }
            if POINTS[case].kind is CaseKind.ORBIT:
                extra["t_orbit_mean_c"] = _t3(spec.hot_mean if hot else spec.cold_mean)
            rows.append(_row(case, POINTS[case].fluxes[0], node, *peaks[node], extra))
    return rows


def run_record() -> dict[str, object]:
    """The minimal ``run.json`` of the synthetic run."""
    return {"schema": "tcs-run/3", "graph": {"name": GRAPH}, "cases": {"name": CASES}}


def copy_inputs(run_dir: Path) -> None:
    """Copy the installed graph, study, case file, environments and configs into ``input/``."""
    folder = input_dir(run_dir)
    (folder / "environments").mkdir(parents=True, exist_ok=True)
    (folder / "configs").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "graphs" / "baseline.json", folder / "graph.json")
    shutil.copyfile(ROOT / "study.json", folder / "study.json")
    shutil.copyfile(ROOT / "cases" / "baseline.json", folder / "cases.json")
    for sub in ("environments", "configs"):
        for path in sorted((ROOT / sub).glob("*.json")):
            shutil.copyfile(path, folder / sub / path.name)


def build_run(run_dir: Path, inputs: bool = False) -> None:
    """Write the synthetic run folder into ``run_dir`` (``runs/<graph>/<cases>/``).

    With ``inputs`` the installed input files are copied into ``input/`` as well.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    if inputs:
        copy_inputs(run_dir)
    (run_dir / "run.json").write_text(json.dumps(run_record(), indent=2) + "\n", encoding="utf-8")
    summary = summary_rows()
    write_summary(summary_path(run_dir), summary)
    write_margins(margins_path(run_dir), margin_rows(summary))
    for case in HISTORY_CASES:
        write_history(history_path(case_dir(run_dir, case)), history_of(case))
    for case in PEAK_CASES:
        write_peaks(peaks_path(case_dir(run_dir, case)), peak_rows(case))
