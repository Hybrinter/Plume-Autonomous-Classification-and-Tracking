"""The ``heatflow`` command: solve one bound or ``orbit`` case and write its heat-flow
tables and pages into its case folder (spec 5.4, 6).

``heatflow GRAPH CASES --case ID [--flux SET] [--config-dir DIR] [--workers N]
[--no-cache] [--study FILE] [--out DIR]``

Order (``execute_heatflow``):
    1. Load and validate the configs, the graph, the study, the environments the cases
       name and the case file (``check_cmd.load_check_inputs``). An ERROR stops it.
    2. Check the request (``request_case``): ``--case`` is a case of the file and a bound
       or an ``orbit`` case; ``--flux`` of a bound is one of the flux sets of its side;
       ``--flux`` of an ``orbit`` case equals the case's flux set.
    3. Read the state files of the ``state_file`` starts of the cases solved (rule I1).
    4. Trace only the (environment, pose) pairs of the case and of the cases it refers to
       (``runner.needed_cases``) with ``check_cmd.trace_and_resolve`` on ``--workers``
       threads.
    5. Solve them (``runner.solve_run`` with ``wanted`` the case; in this process unless
       ``--workers`` is above 1 and they are at least ``runner.POOL_MIN_CASES`` cases).
    6. Write ``flows*.csv`` and ``heatflow*.html`` of the case
       (``flows.write_heatflow_files``) into ``<out>/<graph>/<cases>/cases/<ID>/``.

Non-obvious behaviour:
    - The resolved files of the traced pairs go where ``check`` writes them,
      ``<out>/<graph>/<environment>/resolved/<pose>.json`` (same inputs, same bytes).
      ``validation.md`` and ``view.html`` are not written: a page of one pair would
      replace the page of the whole check.
    - Other files of the run folder are left as they are; files of the same name in the
      case folder are replaced. The folders are created when the case file has not run.
    - The result rules of the solved cases (E1 to E8, B1, ``checks.case_findings``) are
      printed. A case that did not converge is written; its E2 ERROR gives exit code 1.
    - Exit code 0, or 1 when the request is wrong, an input, state-file or geometry ERROR
      stops it, the solve fails (nothing is written) or a result rule gives an ERROR.
    - Paths of ``study.json``, ``environments/``, ``runs/`` and ``.cache/`` default to the
      tool folder. ``--workers`` (trace threads, and the solve pool size) defaults to
      ``cli.default_workers`` (``TCS_WORKERS``, else half the logical processors); one
      case still solves in this process (``runner.solve_processes``).
    - One ``envload.ViewStore`` for the command: the resolve fills it and the assemblers
      of this process take their views from it. The pages reuse the assemblers of the
      solve (``SolveRun.assemblers``).
    - ``accel.warn_fallback`` is called before the trace (in ``trace_and_resolve``) and
      before the solve; it writes its one stderr line at most once per process.
    - Right after the trace, the line about cache files of an older trace version that
      the trace deleted (``check_cmd.removed_line``) is printed; nothing when none was
      deleted or with ``--no-cache``.

Classes: HeatflowRequest. Functions: request_of, request_case, execute_heatflow,
cmd_heatflow.

Satisfies: spec 4.1 (``heatflow``: bounds and ``orbit`` only), 5.4 (``heatflow``), 6
(``flows.csv``, ``heatflow*.html`` in the case folder).
"""

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .. import accel
from ..check_cmd import (
    CACHE_DIR,
    TOOL_ROOT,
    CheckInputs,
    file_sha256,
    load_check_inputs,
    removed_line,
    show_path,
    trace_and_resolve,
    wanted_pairs,
)
from ..cli import workers_of
from ..inputs.case_schema import CaseDef, CaseKind
from ..inputs.load_config import DEFAULT_CONFIG_DIR
from ..inputs.study_schema import Study
from ..inputs.validate import has_error
from ..report.heatflow_page import PageSource
from ..report.validation_md import unique_findings
from ..types import Finding, Severity, Side
from .assemble import output_nodes
from .bounds import bound_fluxes
from .checks import case_findings
from .envload import ViewStore
from .flows import write_heatflow_files
from .folders import run_folder
from .runner import env_setups, needed_cases, solve_processes, solve_run
from .solve_case import Failed
from .state import check_state_starts


@dataclass(frozen=True, slots=True)
class HeatflowRequest:
    """Everything the command needs from the command line.

    Inputs (fields): graph, cases, study (Path): input files; case (str): ``--case``;
        flux (str | None): ``--flux``; config_dir (Path); out_root (Path): ``runs/`` or
        ``--out``; workers (int): at least 1; use_cache (bool); cache_dir (Path); root
        (Path): tool folder, where ``environments/`` lives.
    """

    graph: Path
    cases: Path
    study: Path
    case: str
    flux: str | None
    config_dir: Path
    out_root: Path
    workers: int
    use_cache: bool
    cache_dir: Path
    root: Path


def request_of(args: argparse.Namespace) -> HeatflowRequest:
    """The request of parsed ``heatflow`` arguments (defaults in the module notes).

    Inputs: args (argparse.Namespace). Outputs: HeatflowRequest.
    """
    return HeatflowRequest(
        graph=Path(args.graph),
        cases=Path(args.cases),
        study=Path(args.study) if args.study else TOOL_ROOT / "study.json",
        case=args.case,
        flux=args.flux,
        config_dir=Path(args.config_dir) if args.config_dir else DEFAULT_CONFIG_DIR,
        out_root=Path(args.out) if args.out else TOOL_ROOT / "runs",
        workers=workers_of(args.workers),
        use_cache=not args.no_cache,
        cache_dir=CACHE_DIR,
        root=TOOL_ROOT,
    )


def request_case(
    cases: Sequence[CaseDef], study: Study, case_id: str, flux: str | None
) -> CaseDef | str:
    """The case of the request, or a message that names the problem.

    Inputs: cases (Sequence[CaseDef]): resolved cases; study (Study); case_id (str):
        ``--case``; flux (str | None): ``--flux``.
    Outputs: CaseDef, or str: the message (the case is unknown, a transient, or the flux
        set is not one of the case).
    """
    case = next((c for c in cases if c.id == case_id), None)
    if case is None:
        known = ", ".join(c.id for c in cases if c.kind is not CaseKind.TRANSIENT)
        return f"case '{case_id}' is not in the case file; bound and orbit cases: {known}"
    if case.kind is CaseKind.TRANSIENT:
        return (
            f"case '{case_id}' is a transient; a heat-flow page is written for a bound or "
            "an orbit case only"
        )
    if flux is None:
        return case
    if case.kind is CaseKind.ORBIT:
        if flux != case.flux:
            return f"--flux {flux}: orbit case '{case_id}' has flux set '{case.flux}' only"
        return case
    side = Side.HIGH if case.kind is CaseKind.BOUND_HOT else Side.LOW
    sets = bound_fluxes(study, side)
    if flux not in sets:
        return f"--flux {flux}: bound case '{case_id}' has the flux sets {', '.join(sets)}"
    return case


def _print_findings(title: str, findings: Sequence[Finding]) -> None:
    """Print every ERROR and WARN finding.

    Inputs: title (str); findings (Sequence[Finding]). Outputs: None.
    """
    for f in unique_findings(list(findings)):
        if f.severity is not Severity.INFO:
            print(f"  {f.severity.value} {f.rule} {f.obj}: {f.message}")


def _stop(title: str, findings: Sequence[Finding], why: str) -> int:
    """Print the findings and why nothing is solved. Outputs: int: 1."""
    print(f"heatflow {title}: not solved: {why}")
    _print_findings(title, findings)
    return 1


def _narrowed(ci: CheckInputs, chosen: Sequence[CaseDef]) -> CheckInputs:
    """The check inputs with only the pairs of the chosen cases to trace.

    Inputs: ci (CheckInputs): ready; chosen (Sequence[CaseDef]). Outputs: CheckInputs.
    """
    graph = ci.inputs.graph
    assert graph is not None
    return replace(ci, pairs=wanted_pairs(graph, ci.inputs.environments, chosen, None))


def execute_heatflow(req: HeatflowRequest) -> int:
    """Solve one case and write its heat-flow files (see module notes).

    Inputs: req (HeatflowRequest). Outputs: int: exit code.
    """
    start = time.perf_counter()
    ci = load_check_inputs(req.graph, req.study, req.config_dir, None, req.cases, req.root)
    graph, study, case_file = ci.inputs.graph, ci.inputs.study, ci.case_file
    title = graph.name if graph is not None else req.graph.stem
    if not ci.ready or graph is None or study is None or case_file is None:
        return _stop(title, ci.findings, "fix the ERROR findings first")
    configs = ci.configs
    assert configs is not None
    case = request_case(ci.cases, study, req.case, req.flux)
    if isinstance(case, str):
        print(f"heatflow {title}: {case}")
        return 1
    chosen = needed_cases(ci.cases, [case.id])
    graph_id = (graph.name, file_sha256(req.graph))
    nodes = {env.name: output_nodes(graph, env) for env in ci.inputs.environments}
    i1, state_temps = check_state_starts(case_file, chosen, graph_id, nodes)
    if has_error(i1):
        return _stop(title, i1, "fix the state files first")
    ci = _narrowed(ci, chosen)
    graph_dir = req.out_root / title
    views = ViewStore()
    cache = (req.cache_dir, req.use_cache)
    geo = trace_and_resolve(ci, req.graph, graph_dir, cache, views, req.workers)
    removed = removed_line(geo)
    if removed is not None:
        print(f"  {removed}")
    if has_error(geo.findings):
        return _stop(title, geo.findings, "fix the geometry ERROR findings first")
    accel.warn_fallback()
    setups = env_setups(ci, geo)
    processes = solve_processes(len(chosen), req.workers)
    solved = solve_run(setups, ci.cases, [case.id], state_temps, processes, views)
    solutions = solved.solutions
    solution = solutions[case.id]
    if isinstance(solution, Failed):
        print(f"heatflow {title}: case '{case.id}' failed: {solution.error}")
        return 1
    envs = {env.name: env for env in ci.inputs.environments}
    source_name = case_file.source.name
    found = [*i1, *case_findings(solutions, graph, envs, study, configs, source_name)]
    every = (*ci.findings, *geo.findings, *found)
    pages = PageSource(tuple(geo.results), ci.report, ci.inputs, every)
    run_dir = run_folder(req.out_root, title, case_file.name)
    written = write_heatflow_files(
        run_dir, [solution], setups, pages, req.flux, assemblers=solved.assemblers, views=views
    )
    print(f"heatflow {title}/{case_file.name}: case {case.id}, {len(written) // 2} page(s)")
    _print_findings(title, found)
    for path in [*geo.outputs, *written]:
        print(f"  wrote {show_path(path)}")
    print(f"  {time.perf_counter() - start:.1f} s")
    return 1 if has_error(found) else 0


def cmd_heatflow(args: argparse.Namespace) -> int:
    """The ``heatflow`` command. Inputs: args (parsed). Outputs: int, exit code."""
    return execute_heatflow(request_of(args))
