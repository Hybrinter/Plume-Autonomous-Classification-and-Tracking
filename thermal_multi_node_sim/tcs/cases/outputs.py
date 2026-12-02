"""Files of a run folder after solving (spec 3.3, 3.4, 5.8, 6).

Under ``run_dir = runs/<graph>/<cases>/`` (the temporary folder while the run writes):
    - ``summary.csv`` and ``margins.csv`` (rows given; the margins rows are
      ``margin_rows`` of the summary rows, made by the caller, which prints them too);
    - ``findings.md``: the findings of the cases (rules I1, E1 to E8, B1);
    - per case, ``cases/<case id>/``:
        orbit: ``history.csv`` (the last orbit) and ``state.json`` (end state);
        transient: ``peaks.csv``, ``state.json`` and, with ``"history": true``,
        ``history.csv``; bound: nothing (the heat-flow page is written elsewhere);
        a failed case: nothing;
    - ``input/``: ``graph.json``, ``study.json``, ``cases.json``,
      ``environments/<name>.json`` and ``configs/<file>.json``, exact byte copies under
      fixed names.

Non-obvious behaviour:
    - ``history.csv`` of an orbit: ``t_s`` from orbit noon (0 to the period), the
      sunlit flag and the mode in force at that time, then the output nodes in deg C
      (payload nodes, then environment diffusion nodes). Of a transient: ``t_s`` from the
      start of the run, which starts at orbit noon, so the flag and the mode are those of
      ``t_s`` modulo the period.
    - ``peaks.csv``: one row per orbit and output node, orbits 1-based; a last part
      orbit of a set duration is a row. ``d_max_k``, ``d_min_k`` and ``settled`` are
      written only for ``until_settled``.
    - ``findings.md``: a plain table (rule, severity, object, message), ERROR rows first,
      then WARN, then INFO, each group in the order found; exact duplicates once. A ``|``
      in a cell is written ``\\|``.

Classes: InputFiles. Functions: orbit_history, transient_history, peak_rows,
write_case_files, copy_inputs, findings_md, write_run_files.

Satisfies: spec 3.3 (output without the full history), 3.4, 5.8, 6.
"""

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..inputs.load_config import CONFIG_FILES
from ..report.tables import (
    History,
    HistoryRow,
    MarginRow,
    PeakRow,
    SummaryRow,
    case_dir,
    history_path,
    input_dir,
    margins_path,
    peaks_path,
    state_path,
    summary_path,
    write_history,
    write_margins,
    write_peaks,
    write_summary,
)
from ..report.validation_md import unique_findings
from ..types import ZERO_C_K, Finding, FloatArray, Severity, k_to_c
from .assemble import Problem
from .schedule import mode_at, sunlit_at
from .solve_case import CaseSolution, OrbitSolution, TransientSolution
from .state import state_of, write_state

FINDINGS_FILE = "findings.md"
SEVERITY_ORDER: tuple[Severity, ...] = (Severity.ERROR, Severity.WARN, Severity.INFO)


@dataclass(frozen=True, slots=True)
class InputFiles:
    """The input files of a run, copied into ``input/``.

    Inputs (fields): graph, study, cases (Path); environments (tuple[tuple[str, Path],
        ...]): (environment name, file) in load order; config_dir (Path): the folder of
        the seven configuration files.
    """

    graph: Path
    study: Path
    cases: Path
    environments: tuple[tuple[str, Path], ...]
    config_dir: Path


def _history(problem: Problem, beta_deg: float, t_s: FloatArray, temps_k: FloatArray) -> History:
    """History table of a time series of one problem.

    Inputs: problem (Problem); beta_deg (float); t_s (FloatArray (T,)): s, from orbit noon
        or from a run that starts at orbit noon; temps_k (FloatArray (T, N)), K.
    Outputs: History: the output nodes in deg C.
    """
    plan = problem.plan
    sunlit = sunlit_at(beta_deg, problem.altitude_m, plan.period_s, t_s)
    modes = mode_at(plan, t_s)
    cols = list(problem.outputs)
    temps_c = temps_k[:, cols] - ZERO_C_K  # np.ndarray[float64, (T, n)]
    rows = tuple(
        HistoryRow(float(t), bool(sunlit[i]), modes[i], tuple(float(v) for v in temps_c[i]))
        for i, t in enumerate(t_s)
    )
    names = tuple(problem.network.nodes[i].name for i in cols)
    return History(names, rows)


def orbit_history(solution: OrbitSolution) -> History:
    """History of the last orbit of a repeating orbit.

    Inputs: solution (OrbitSolution). Outputs: History, ``t_s`` from orbit noon.
    """
    series = solution.result.series
    return _history(solution.problem, solution.point.beta_deg, series.t_s, series.temps_k)


def transient_history(solution: TransientSolution) -> History | None:
    """Full history of a transient run.

    Inputs: solution (TransientSolution).
    Outputs: History | None: None when the case did not ask for the history.
    """
    hist = solution.run.history
    if hist is None:
        return None
    return _history(solution.problem, solution.point.beta_deg, hist.t_s, hist.temps_k)


def peak_rows(solution: TransientSolution) -> list[PeakRow]:
    """Rows of ``peaks.csv`` (see module notes).

    Inputs: solution (TransientSolution). Outputs: list[PeakRow] by orbit, then node.
    """
    run = solution.run
    nodes = solution.problem.network.nodes
    out: list[PeakRow] = []
    for o in range(run.orbit_max_k.shape[0]):
        for i in solution.problem.outputs:
            d_max = d_min = None
            settled = None
            if run.d_max_k is not None and run.d_min_k is not None and run.within is not None:
                d_max = float(run.d_max_k[o, i])
                d_min = float(run.d_min_k[o, i])
                settled = bool(run.within[o, i])
            out.append(
                PeakRow(
                    o + 1,
                    nodes[i].name,
                    k_to_c(float(run.orbit_max_k[o, i])),
                    k_to_c(float(run.orbit_min_k[o, i])),
                    d_max,
                    d_min,
                    settled,
                )
            )
    return out


def write_case_files(run_dir: Path, solution: CaseSolution, graph: tuple[str, str]) -> list[Path]:
    """The files of one case folder (see module notes).

    Inputs: run_dir (Path); solution (CaseSolution); graph (tuple[str, str]): graph name
        and SHA-256 for the state file.
    Outputs: list[Path] written; empty for a bound or a failed case.
    """
    folder = case_dir(run_dir, solution.case.id)
    written: list[Path] = []
    history: History | None = None
    if isinstance(solution, OrbitSolution):
        history = orbit_history(solution)
    elif isinstance(solution, TransientSolution):
        history = transient_history(solution)
        write_peaks(peaks_path(folder), peak_rows(solution))
        written.append(peaks_path(folder))
    if history is not None:
        write_history(history_path(folder), history)
        written.append(history_path(folder))
    state = state_of(solution, graph[0], graph[1])
    if state is not None:
        write_state(state_path(folder), state)
        written.append(state_path(folder))
    return written


def copy_inputs(run_dir: Path, files: InputFiles) -> list[Path]:
    """Exact copies of the inputs under ``input/`` with fixed names.

    Inputs: run_dir (Path); files (InputFiles). Outputs: list[Path] written.
    Notes: a configuration file that is absent from the folder is not copied (the run
        does not start without the seven files, so this does not occur in a run).
    """
    folder = input_dir(run_dir)
    pairs: list[tuple[Path, Path]] = [
        (files.graph, folder / "graph.json"),
        (files.study, folder / "study.json"),
        (files.cases, folder / "cases.json"),
    ]
    pairs += [(path, folder / "environments" / f"{name}.json") for name, path in files.environments]
    pairs += [
        (files.config_dir / name, folder / "configs" / name)
        for name in CONFIG_FILES
        if (files.config_dir / name).is_file()
    ]
    for source, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return [target for _, target in pairs]


def _cell(text: str) -> str:
    """A table cell: ``|`` escaped, line ends as spaces. Inputs: text (str). Outputs: str."""
    return text.replace("|", "\\|").replace("\n", " ")


def findings_md(title: str, findings: Sequence[Finding]) -> str:
    """Text of ``findings.md`` (see module notes).

    Inputs: title (str): ``<graph> / <cases>``; findings (Sequence[Finding]).
    Outputs: str, final line end.
    """
    unique = unique_findings(list(findings))
    lines = [f"# Findings of the cases: {title}", ""]
    if not unique:
        lines.append("No findings.")
        return "\n".join(lines) + "\n"
    counts = ", ".join(
        f"{sum(1 for f in unique if f.severity is s)} {s.value}" for s in SEVERITY_ORDER
    )
    lines += [counts + ".", "", "| Rule | Severity | Object | Message |", "|---|---|---|---|"]
    for severity in SEVERITY_ORDER:
        for f in unique:
            if f.severity is severity:
                cells = (f.rule, f.severity.value, _cell(f.obj), _cell(f.message))
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_run_files(
    run_dir: Path,
    solutions: Mapping[str, CaseSolution],
    rows: Sequence[SummaryRow],
    margins: Sequence[MarginRow],
    findings: Sequence[Finding],
    graph: tuple[str, str],
    files: InputFiles,
) -> list[Path]:
    """Every table and file of a run folder except ``run.json`` and the charts.

    Inputs: run_dir (Path); solutions (Mapping[str, CaseSolution]): by case id in file
        order; rows (Sequence[SummaryRow]): ``results.summary_rows``; margins
        (Sequence[MarginRow]): ``margin_rows(rows)``; findings
        (Sequence[Finding]): of the cases; graph (tuple[str, str]): name and SHA-256;
        files (InputFiles): the inputs to copy.
    Outputs: list[Path] written.
    Notes: the title of ``findings.md`` is ``<graph name> / <case-file stem>`` (the stem
        equals the case-file name, rule S9); the name of ``run_dir`` is not used, since
        it is the temporary name while the run writes.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    write_summary(summary_path(run_dir), rows)
    write_margins(margins_path(run_dir), margins)
    written = [summary_path(run_dir), margins_path(run_dir)]
    md = run_dir / FINDINGS_FILE
    md.write_text(
        findings_md(f"{graph[0]} / {files.cases.stem}", findings), encoding="utf-8", newline="\n"
    )
    written.append(md)
    for solution in solutions.values():
        written += write_case_files(run_dir, solution, graph)
    written += copy_inputs(run_dir, files)
    return written
