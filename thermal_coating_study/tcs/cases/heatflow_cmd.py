"""The ``heatflow`` command: solve one point and write its heat-flow map (spec 5.10, 5.11 (d),
5.13).

``thermal.py heatflow GRAPH --env E --life bol|eol --case C --beta B [--coating K]
[--duty D] [--attitude N]`` loads the graph, the one environment and the study, checks
the request, then runs the check path (``check_cmd.check_geometry``: geometry from the
cache, traced rules, resolve) and solves the point in this process
(``onepoint.solve_point_flows``: steady state of a ``steady_sweep`` case, repeating orbit
of a ``cyclic_sweep`` case). It writes into ``runs/<graph>/<environment>/<life>/``:

    - ``heatflow/<case>__<point>.html`` (``report.heatflow_page``);
    - ``tables/flows_<case>__<point>.csv``;
    - ``states/<case>__<point>.json``.

The folders are created when the graph has not run. No other file of a run is touched:
the resolved graphs of the check go to a temporary folder that is deleted afterwards. The
three files of the point are replaced as a whole (a same-named file of an earlier ``run``
is overwritten).

Request rules (exit code 2, one plain line each): ``--env`` names one environment file
that exists; ``--life`` is ``bol`` or ``eol``; the case exists and is not a transient;
``--coating``, when given, is a coating of the study (left out: every coating, as ``run``
writes the page); ``--duty`` is in 0..1, is refused for a case whose schedule is
``constant`` and is required when the case (or the case its ``at`` names) sweeps duty;
``--attitude`` is an orientation 0..23 of a ``free`` environment and is refused in a
``station`` environment (there the attitude is the case's). Without ``--attitude`` a free
environment takes the first orientation the case chain lists, else 0. Input findings with
an ERROR (any rule of ``check``) give exit code 1 and nothing is written; a failed solve
gives exit code 1.

Classes: Request. Functions: request_problem, cmd_heatflow.

Satisfies: spec 5.13 ``heatflow``, 5.11 (d), 5.10, 5.7 (state files on demand).
"""

import argparse
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ..check_cmd import (
    CHECK_TOL,
    TOOL_ROOT,
    CheckRun,
    check_geometry,
    check_inputs,
    env_paths,
    file_sha256,
    show_path,
)
from ..inputs.env_schema import CaseKind, Environment
from ..inputs.study_schema import Study
from ..inputs.validate import has_error
from ..report.heatflow_page import FlowPoint, page_base, write_heatflow_page
from ..report.tables import FlowRow, flows_path, life_dir, write_flows
from ..report.validation_md import unique_findings
from ..resolve.exchange import Life
from ..types import Severity
from .assemble import EnvSetup
from .onepoint import PointFlows, chain_of, duty_choices, solve_point_flows
from .points import ORIENTATIONS, is_free
from .results import end_label
from .runner import life_word
from .state import StateFile, state_path, write_state


@dataclass(frozen=True, slots=True)
class Request:
    """A checked ``heatflow`` request.

    Inputs: case (str); coatings (tuple[str, ...]): study order; orientation (int | None):
        free environments only; duty (float | None): explicit or the single choice.
    """

    case: str
    coatings: tuple[str, ...]
    orientation: int | None
    duty: float | None


def _parse_life(text: str) -> Life | None:
    """``bol`` / ``eol`` to Life. Inputs: text. Outputs: Life | None for anything else."""
    word = text.strip().lower()
    if word == "bol":
        return Life.BOL
    elif word == "eol":
        return Life.EOL
    return None


def request_problem(
    env: Environment, study: Study, args: argparse.Namespace
) -> tuple[Request | None, str | None]:
    """Check case, coating, duty and attitude of the request (module notes).

    Inputs: env (Environment); study (Study); args (argparse.Namespace): ``case``,
        ``coating``, ``duty``, ``attitude``.
    Outputs: (Request, None) or (None, message naming the problem and what to do).
    """
    case = next((c for c in env.cases if c.id == args.case), None)
    if case is None:
        known = ", ".join(c.id for c in env.cases if c.kind is not CaseKind.TRANSIENT)
        return None, f"case '{args.case}' is not in {env.source}; choose one of: {known}"
    if case.kind is CaseKind.TRANSIENT:
        return None, f"case '{case.id}' is a transient; choose a steady_sweep or cyclic_sweep"
    ids = tuple(c.id for c in study.coatings)
    if args.coating is not None and args.coating not in ids:
        return (
            None,
            f"coating '{args.coating}' is not in the study; choose one of: {', '.join(ids)}",
        )
    coatings = ids if args.coating is None else (args.coating,)
    choices = duty_choices(env, study, case)
    duty: float | None = args.duty
    if duty is not None and not 0.0 <= duty <= 1.0:
        return None, f"--duty {duty}: give a value from 0 to 1"
    if duty is not None and choices is None:
        return None, f"case '{case.id}' runs a constant schedule; leave out --duty"
    if duty is None and choices is not None and len(choices) > 1:
        values = ", ".join(f"{v:g}" for v in choices)
        return None, f"case '{case.id}' sweeps duty ({values}); give one with --duty"
    if duty is None and choices is not None:
        duty = choices[0]
    orientation: int | None = None
    if is_free(env):
        listed = next((c.orientations for c in chain_of(env, case) if c.orientations), ())
        orientation = args.attitude if args.attitude is not None else (listed[0] if listed else 0)
        if not 0 <= orientation < ORIENTATIONS:
            return None, f"--attitude {orientation}: {env.name} has orientations 0 to 23"
    elif args.attitude is not None:
        return None, (
            f"--attitude: {env.name} is a station environment (the attitude is the case's); "
            "leave it out"
        )
    return Request(case.id, coatings, orientation, duty), None


def _print_errors(title: str, cr: CheckRun) -> None:
    """Print every ERROR finding. Inputs: title; cr. Outputs: None."""
    for f in unique_findings(cr.state.findings):
        if f.severity is Severity.ERROR:
            print(f"  {f.severity.value} {f.rule} {f.obj}: {f.message}")
    print(f"heatflow {title}: not solved; fix the ERROR findings first (see 'check')")


def _env_file(text: str) -> Path | str:
    """The one environment file of ``--env``, or a message. Outputs: Path | str."""
    paths = env_paths(text, TOOL_ROOT)
    if len(paths) != 1:
        return f"--env '{text}': name exactly one environment"
    if not paths[0].is_file():
        known = ", ".join(p.stem for p in sorted((TOOL_ROOT / "environments").glob("*.json")))
        return f"--env '{text}': no file {paths[0].name}; known environments: {known}"
    return paths[0]


def _solve(setup: EnvSetup, life: Life, req: Request, beta: float) -> list[PointFlows] | str:
    """Solve the point for every requested coating. Outputs: list[PointFlows] or a message."""
    out: list[PointFlows] = []
    for coating in req.coatings:
        try:
            pf = solve_point_flows(setup, life, req.case, coating, req.orientation, beta, req.duty)
        except ValueError as exc:
            return f"{coating}: {exc}"
        if pf.solution.error is not None or not pf.flows:
            return f"{coating}: the solve failed ({pf.solution.error})"
        out.append(pf)
    return out


def _write_point(
    cr: CheckRun,
    out_root: Path,
    where: tuple[Environment, Life, Path],
    req: Request,
    solved: list[PointFlows],
) -> list[Path]:
    """Write the page, the flow table and the state file of the point.

    Inputs: cr (CheckRun, traced); out_root (Path): ``runs/``; where (environment, life,
        graph file); req (Request); solved (list[PointFlows], one per coating, study order).
    Outputs: list[Path]: page, flow table, state file.
    """
    env, life, graph_path = where
    graph = cr.inputs.graph
    assert graph is not None
    word = life_word(life)
    life_path = life_dir(out_root / graph.name, env.name, word)
    first = solved[0]
    point = first.point.name
    kind = next(c.kind for c in env.cases if c.id == req.case)
    rows: list[FlowRow] = [r for pf in solved for r in pf.flows]
    temps = {pf.solution.coating: pf.temps_c for pf in solved}
    table = flows_path(life_path, req.case, point)
    write_flows(table, rows)
    state = StateFile(
        graph.name, file_sha256(graph_path), env.name, word, req.case, point,
        end_label(first.solution, kind), {pf.solution.coating: pf.end_c for pf in solved},
    )  # fmt: skip
    state_file = state_path(life_path, req.case, point)
    write_state(state_file, state)
    base = page_base(cr.results, cr.report, cr.inputs, cr.state.findings, env.name)
    fp = FlowPoint(req.case, point, first.point.cond.pose, tuple(rows), temps)
    page = write_heatflow_page(life_path, base, env.name, word, fp)
    return [page, table, state_file]


def cmd_heatflow(args: argparse.Namespace) -> int:
    """The ``heatflow`` command (module notes). Inputs: args (parsed). Outputs: exit code."""
    start = time.perf_counter()
    graph_path = Path(args.graph)
    life = _parse_life(args.life)
    if life is None:
        print(f"heatflow: --life '{args.life}': use bol or eol")
        return 2
    env_file = _env_file(args.env)
    if isinstance(env_file, str):
        print(f"heatflow: {env_file}")
        return 2
    study_path = Path(args.study) if args.study else TOOL_ROOT / "study.json"
    cr = check_inputs(graph_path, [env_file], study_path, None)
    graph, study = cr.inputs.graph, cr.inputs.study
    title = graph.name if graph is not None else graph_path.stem
    if graph is None or study is None or not cr.inputs.environments:
        _print_errors(title, cr)
        return 1
    env = cr.inputs.environments[0]
    req, problem = request_problem(env, study, args)
    if req is None:
        print(f"heatflow: {problem}")
        return 2
    if has_error(cr.state.findings):
        _print_errors(title, cr)
        return 1
    with tempfile.TemporaryDirectory(prefix="tcs-heatflow-") as tmp:
        check_geometry(cr, graph_path, Path(tmp), (TOOL_ROOT / ".cache", not args.no_cache),
                       CHECK_TOL)  # fmt: skip
    if has_error(cr.state.findings):
        _print_errors(title, cr)
        return 1
    setup = EnvSetup(graph, env, study, cr.state.geometry[env.name])
    solved = _solve(setup, life, req, float(args.beta))
    if isinstance(solved, str):
        print(f"heatflow {title}: {solved}")
        return 1
    out_root = Path(args.out) if args.out else TOOL_ROOT / "runs"
    written = _write_point(cr, out_root, (env, life, graph_path), req, solved)
    point = solved[0].point.name
    print(f"heatflow {title}: {env.name} {life_word(life)} {req.case} {point}, "
          f"{len(solved)} coating(s)")  # fmt: skip
    for path in written:
        print(f"  wrote {show_path(path)}")
    print(f"  {time.perf_counter() - start:.1f} s")
    return 0
