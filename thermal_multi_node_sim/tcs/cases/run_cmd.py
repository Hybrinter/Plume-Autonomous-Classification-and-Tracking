"""The ``run`` command: load and check, trace, solve the cases, write the run folder (spec
5.3, 6).

``run GRAPH CASES [--config-dir DIR] [--workers N] [--no-cache] [--study FILE] [--out DIR]
[--no-charts]``

Order of a run (``execute_run``):
    1. Load and validate the configs, the graph, the study, the environments the cases
       name and the case file (``check_cmd.load_check_inputs``). An ERROR stops the run:
       the findings are printed, ``validation.md`` and ``view.html`` are written to
       ``<out>/<graph>/`` and nothing is solved.
    2. Read and check the state files of the ``state_file`` starts (rule I1,
       ``state.check_state_starts``). An ERROR stops the run likewise; the I1 findings
       then appear in ``validation.md``.
    3. Trace only the (environment, pose) pairs the cases use
       (``check_cmd.trace_and_resolve``, on ``--workers`` threads): ``validation.md``,
       ``view.html`` and
       ``<environment>/resolved/`` go to ``<out>/<graph>/`` as ``check`` writes them. A
       geometry ERROR stops the run before the solve.
    4. Solve every case (``runner.solve_run``): in this process when the case file has
       fewer than ``runner.POOL_MIN_CASES`` cases or ``--workers`` is 1, else in a spawn
       pool of ``--workers`` processes (``runner.solve_processes``).
    5. Rows, the check rules of the cases, the files (``outputs.write_run_files``), the
       margins block printed and flushed (``margins_text.margin_block``), the heat-flow
       tables and pages of the bound and ``orbit`` cases with ``"heatflow": true``
       (``flows.write_heatflow_files``), ``run.json`` and, without ``--no-charts``, the
       charts (``draw_charts``), all in ``<target>.tmp-<pid>-<random>``.
    6. Swap the temporary folder in as ``<out>/<graph>/<cases>/`` (``folders.swap_in``).

Non-obvious behaviour:
    - Paths of ``study.json``, ``environments/``, ``runs/`` and ``.cache/`` default to the
      tool folder, not the working directory. ``--workers`` (trace threads and solve
      processes) defaults to ``cli.default_workers`` (``TCS_WORKERS``, else half the
      logical processors).
    - A run that fails at any point leaves the old ``<cases>/`` folder untouched; the
      temporary folder is removed. Leftovers of a crashed run are removed at the start;
      those of a run that is still going are kept (``folders.clean_leftovers``).
    - Right after the trace, the line about cache files of an older trace version that
      the trace deleted (``check_cmd.removed_line``) is printed like the leftover lines;
      nothing when none was deleted or with ``--no-cache``.
    - The temporary name is made once per run (it has a random part) and carried in
      ``_Checked.tmp``, so every writer of the run uses the same folder. Two runs of one
      graph and case file at once both end complete; the one that swaps last is in the
      folder (``folders.swap_in``).
    - The margins block (at most 12 lines) comes from the same ``margin_rows`` that
      ``margins.csv`` is written from and is printed before the heat-flow pages and the
      charts are written, so it can be read while they are made. ``margins.csv`` is in
      the temporary folder until the swap.
    - ``--no-charts`` writes every table, state and finding and no chart; ``run.json``
      records ``charts_drawn``; ``plot`` draws the charts later from the tables.
    - ``run.json`` is written before the charts (the charts read the names in it) and
      again after them with the final times.
    - The findings of the cases (rules I1, E1 to E8, B1) go to ``findings.md`` of the run
      folder; the input and geometry findings to ``validation.md``. The counts printed
      and recorded in ``run.json`` are of all of them.
    - Exit code 1 when any ERROR finding exists (results of a solved run are still
      written), 2 when the swap fails or the case file has the name of an environment
      of the run (``<out>/<graph>/<name>/`` holds that environment's ``resolved/``),
      else 0.
    - ``draw_charts`` is the one call into the chart code; it imports it when called.
    - The heat-flow files are built in this process with the ``Assembler``s of this
      process that the solve used (``SolveRun.assemblers``): after a main-process solve
      their views and loads are cached, so the pages compute only the loads that the
      LRUs of the assemblers have dropped since the solve.
    - One ``envload.ViewStore`` per run: the resolve fills it, and the assemblers of
      this process (solve and heat-flow pages) take their views from it, so each view is
      built once. It never goes to a pool worker.
    - ``accel.warn_fallback`` is called before the trace (in ``trace_and_resolve``) and
      again before the solve; it writes its one stderr line at most once per process,
      when Numba is not usable; stdout is unchanged. ``run.json`` records the trace
      kernel, the solve kernel and the number of solve processes.

Classes: RunRequest. Functions: request_of, draw_charts, execute_run, cmd_run.

Satisfies: spec 5.3 (``run``), 6 (run folder, temporary folder swapped in).
"""

import argparse
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .. import accel
from ..check_cmd import (
    CACHE_DIR,
    TOOL_ROOT,
    CheckInputs,
    GeometryRun,
    file_sha256,
    load_check_inputs,
    removed_line,
    show_path,
    trace_and_resolve,
    write_check_pages,
)
from ..cli import workers_of
from ..inputs.load_config import DEFAULT_CONFIG_DIR
from ..inputs.validate import has_error
from ..report.heatflow_page import PageSource
from ..report.margins_text import margin_block
from ..report.tables import margin_rows
from ..report.validation_md import count_by_severity, unique_findings
from ..types import Finding, Severity
from .assemble import output_nodes
from .checks import case_findings
from .envload import ViewStore
from .flows import heatflow_solutions, write_heatflow_files
from .folders import SwapError, clean_leftovers, remove_path, run_folder, swap_in, temp_path
from .outputs import InputFiles, write_run_files
from .results import summary_rows
from .run_record import RunSources, Seconds, run_json, stamp, write_run_json
from .runner import env_setups, solve_processes, solve_run
from .solve_case import CaseSolution
from .state import check_state_starts


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Everything a run needs from the command line.

    Inputs (fields): graph, cases, study (Path): input files; config_dir (Path);
        out_root (Path): ``runs/`` or ``--out``; workers (int): at least 1; use_cache
        (bool); cache_dir (Path): the geometry cache; root (Path): tool folder, where
        ``environments/`` lives; charts (bool): draw the charts (False for
        ``--no-charts``).
    """

    graph: Path
    cases: Path
    study: Path
    config_dir: Path
    out_root: Path
    workers: int
    use_cache: bool
    cache_dir: Path
    root: Path
    charts: bool


def request_of(args: argparse.Namespace) -> RunRequest:
    """The request of parsed ``run`` arguments (defaults in the module notes).

    Inputs: args (argparse.Namespace). Outputs: RunRequest.
    """
    return RunRequest(
        graph=Path(args.graph),
        cases=Path(args.cases),
        study=Path(args.study) if args.study else TOOL_ROOT / "study.json",
        config_dir=Path(args.config_dir) if args.config_dir else DEFAULT_CONFIG_DIR,
        out_root=Path(args.out) if args.out else TOOL_ROOT / "runs",
        workers=workers_of(args.workers),
        use_cache=not args.no_cache,
        cache_dir=CACHE_DIR,
        root=TOOL_ROOT,
        charts=not args.no_charts,
    )


def draw_charts(run_dir: Path) -> list[Path]:
    """Draw the charts of a run folder (``report.plot.draw_run``, only the nodes with a
    limit).

    Inputs: run_dir (Path): the run folder with its tables and input copies.
    Outputs: list[Path]: charts written.
    Notes: imports the chart code when called; the one call of the run into it.
    """
    from ..report.plot import draw_run

    return draw_run(run_dir, False)


def _print_findings(title: str, findings: Sequence[Finding]) -> None:
    """Counts by severity and every ERROR and WARN finding.

    Inputs: title (str); findings (Sequence[Finding]). Outputs: None.
    """
    unique = unique_findings(list(findings))
    counts = count_by_severity(unique)
    print(f"run {title}: " + ", ".join(f"{n} {s.value}" for s, n in counts.items()))
    for f in unique:
        if f.severity is not Severity.INFO:
            print(f"  {f.severity.value} {f.rule} {f.obj}: {f.message}")


def _stop(ci: CheckInputs, geo: GeometryRun, graph_dir: Path, title: str, why: str) -> int:
    """Write the check pages, print the findings and stop before solving.

    Inputs: ci (CheckInputs); geo (GeometryRun): what was traced, and the findings to
        list besides those of ``ci``; graph_dir (Path): ``<out>/<graph>``; title (str);
        why (str): the line printed. Outputs: int: 1.
    """
    write_check_pages(ci, geo, graph_dir, title)
    _print_findings(title, [*ci.findings, *geo.findings])
    print(f"  not solved: {why}")
    return 1


def _input_files(req: RunRequest, ci: CheckInputs) -> InputFiles:
    """The input files of the run. Inputs: req; ci. Outputs: InputFiles."""
    by_name = {p.name: p for p in ci.env_files}
    envs = tuple((env.name, by_name[env.source]) for env in ci.inputs.environments)
    return InputFiles(req.graph, req.study, req.cases, envs, req.config_dir)


@dataclass(frozen=True, slots=True, eq=False)
class _Checked:
    """A run that passed the checks and the trace.

    Inputs (fields): req (RunRequest); ci (CheckInputs); geo (GeometryRun); i1
        (tuple[Finding, ...]): rule I1; state_temps (dict[str, dict[str, float]]);
        target (Path); title (str): graph name; started (str); start (float):
        ``perf_counter`` at the start; t_trace (float), s; tmp (Path): the temporary
        folder of the run (``folders.temp_path``, made once); views (ViewStore): the
        load views of the run, filled by the resolve.
    """

    req: RunRequest
    ci: CheckInputs
    geo: GeometryRun
    i1: tuple[Finding, ...]
    state_temps: dict[str, dict[str, float]]
    target: Path
    title: str
    started: str
    start: float
    t_trace: float
    tmp: Path
    views: ViewStore


def _record(
    run: _Checked,
    base: RunSources,
    solutions: Mapping[str, CaseSolution],
    every: Sequence[Finding],
    report_start: float,
) -> None:
    """Write ``run.json`` into the temporary folder with the times so far.

    Inputs: run (_Checked); base (RunSources): its ``seconds`` hold trace and solve;
        solutions; every (Sequence[Finding]): every finding of the run; report_start
        (float): ``perf_counter`` at the start of the report phase. Outputs: None.
    """
    now = time.perf_counter()
    seconds = replace(base.seconds, total=now - run.start, report=now - report_start)
    src = replace(base, seconds=seconds, finished=stamp())
    write_run_json(run.tmp / "run.json", run_json(src, solutions, every))


def _solve_and_write(run: _Checked) -> int:
    """Steps 4 to 6 of the module notes.

    Inputs: run (_Checked). Outputs: int: exit code.
    """
    ci, geo, req = run.ci, run.geo, run.req
    graph, study, configs, case_file = ci.inputs.graph, ci.inputs.study, ci.configs, ci.case_file
    assert graph is not None and study is not None and configs is not None
    assert case_file is not None
    accel.warn_fallback()
    kernel = accel.kernel_name()
    t_solve = time.perf_counter()
    setups = env_setups(ci, geo)
    processes = solve_processes(len(ci.cases), req.workers)
    solved = solve_run(setups, ci.cases, None, run.state_temps, processes, run.views)
    solutions = solved.solutions
    t_solve = time.perf_counter() - t_solve
    t_report = time.perf_counter()
    envs = {env.name: env for env in ci.inputs.environments}
    source = case_file.source.name
    found = [*run.i1, *case_findings(solutions, graph, envs, study, configs, source)]
    every = [*ci.findings, *geo.findings, *found]
    files = _input_files(req, ci)
    base = RunSources(
        graph.name, case_file.name, files, req.workers, run.started, run.started,
        Seconds(0.0, run.t_trace, t_solve, 0.0), geo.traced, geo.from_cache, req.charts,
        kernel, solved.processes, geo.kernel,
    )  # fmt: skip
    tmp = run.tmp
    charts: list[Path] = []
    try:
        remove_path(tmp)
        rows = summary_rows(solutions, graph, envs, study)
        margins = margin_rows(rows)
        graph_id = (graph.name, file_sha256(req.graph))
        write_run_files(tmp, solutions, rows, margins, found, graph_id, files)
        print("\n".join(margin_block(margins)), flush=True)
        pages = PageSource(tuple(geo.results), ci.report, ci.inputs, tuple(every))
        write_heatflow_files(
            tmp, heatflow_solutions(solutions), setups, pages, None,
            assemblers=solved.assemblers, views=run.views,
        )  # fmt: skip
        _record(run, base, solutions, every, t_report)
        if req.charts:
            charts = draw_charts(tmp)
            _record(run, base, solutions, every, t_report)
        lines = swap_in(tmp, run.target)
    except SwapError as exc:
        print(f"run {run.title}: {exc}")
        return 2
    finally:
        if tmp.exists():
            remove_path(tmp)
    t_report = time.perf_counter() - t_report
    _print_findings(f"{run.title}/{case_file.name}", every)
    for line in lines:
        print(f"  {line}")
    print(f"  {len(solutions)} cases, {len(charts)} charts, {req.workers} worker(s)")
    print(f"  geometry: {geo.traced} traced, {geo.from_cache} from the cache")
    print(f"  seconds: trace {run.t_trace:.1f}, solve {t_solve:.1f}, report {t_report:.1f}")
    print(f"  wrote {show_path(run.target)}")
    print(f"  {time.perf_counter() - run.start:.1f} s")
    return 1 if has_error(every) else 0


def execute_run(req: RunRequest) -> int:
    """Run the cases of a case file (see module notes).

    Inputs: req (RunRequest). Outputs: int: exit code.
    """
    start = time.perf_counter()
    started = stamp()
    ci = load_check_inputs(req.graph, req.study, req.config_dir, None, req.cases, req.root)
    graph, case_file = ci.inputs.graph, ci.case_file
    title = graph.name if graph is not None else req.graph.stem
    graph_dir = req.out_root / title
    if not ci.ready or graph is None or case_file is None:
        return _stop(ci, GeometryRun(), graph_dir, title, "fix the ERROR findings first")
    graph_id = (graph.name, file_sha256(req.graph))
    nodes = {env.name: output_nodes(graph, env) for env in ci.inputs.environments}
    i1, state_temps = check_state_starts(case_file, ci.cases, graph_id, nodes)
    if has_error(i1):
        return _stop(ci, GeometryRun(findings=i1), graph_dir, title, "fix the state files first")
    if case_file.name in nodes:
        print(
            f"run {title}: the case file '{case_file.name}' has the name of an environment; "
            "its run folder would replace that environment's resolved files. Rename it."
        )
        return 2
    target = run_folder(req.out_root, title, case_file.name)
    for line in clean_leftovers(target):
        print(f"  {line}")
    t_trace = time.perf_counter()
    views = ViewStore()
    cache = (req.cache_dir, req.use_cache)
    geo = trace_and_resolve(ci, req.graph, graph_dir, cache, views, req.workers)
    removed = removed_line(geo)
    if removed is not None:
        print(f"  {removed}")
    write_check_pages(ci, geo, graph_dir, title)
    t_trace = time.perf_counter() - t_trace
    if has_error(geo.findings):
        _print_findings(title, [*ci.findings, *geo.findings])
        print("  not solved: fix the geometry ERROR findings first")
        return 1
    tmp = temp_path(target)
    checked = _Checked(
        req, ci, geo, tuple(i1), state_temps, target, title, started, start, t_trace, tmp, views
    )
    return _solve_and_write(checked)


def cmd_run(args: argparse.Namespace) -> int:
    """The ``run`` command. Inputs: args (parsed). Outputs: int, exit code."""
    return execute_run(request_of(args))
