"""Command line of the thermal tool: ``check``, ``run``, ``plot``, ``heatflow``, ``diff``,
``fmt`` (spec 5.13). A thin dispatcher: ``check``, ``plot`` and ``fmt`` are here; ``run``
is ``cases.run_cmd`` (it reuses the ``check`` steps: ``check_inputs``,
``check_geometry``, ``write_check_report``); ``heatflow`` and ``diff`` parse their
options and print "not implemented yet" (exit code 2).

``check`` (spec 5.12 to 5.14, notes R16, R19, R21): load the graph, the selected
environments (``--env a,b``; default every ``environments/*.json`` in name order) and the
study; run the static rules (S, T, M, K1 to K3, O, P) and the static geometry rules (G1
to G4, K4) for every pose the cases of each environment use. With an ERROR it writes
``validation.md`` and stops before the trace. Otherwise, per environment and pose: place,
trace and map (cached in ``.cache/geometry_<key>.npz``; the same placed geometry in two
environments is traced once), the traced rules (G5 to G7, K5), resolve (G8, E3) and write
``runs/<graph>/<environment>/resolved/<pose>.json`` and ``.view_factors.csv``; then
``validation.md`` and the viewer (``write_view_html``: ``report.html_view``). Other files of an
earlier run are left untouched. Exit code 1 if any ERROR, else 0.

``plot RUN_DIR [--all-nodes]``: ``report.plot.draw_run``.

``fmt FILE... [--check]``: canonical layout; ``--check`` only reports and gives exit code
1 if a file is not canonical.

Non-obvious behaviour:
    - Paths of ``study.json``, ``environments/``, ``runs/`` and ``.cache/`` default to the
      tool folder (the parent of ``tcs``), not to the working directory.
    - File hashes are SHA-256 of the bytes with ``\\r\\n`` read as ``\\n`` (R16).
    - Text files are written UTF-8 with ``\\n`` line ends (R17).
    - ``--no-cache`` neither reads nor writes the geometry cache.
    - Thresholds of G6 and G7 are 0.01 (R30; ``check`` has no ``--quick``; ``run --quick``
      passes 0.03).

Satisfies: spec 5.13 (check, plot, fmt; the other commands' options), 5.12, notes R16, R17,
R19, R21, R30.
"""

import argparse
import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from .geometry.cache import (
    GeometryResult,
    GeometrySettings,
    compute_geometry,
    geometry_key,
    load_or_compute,
)
from .geometry.checks import static_checks, traced_checks
from .geometry.place import PlacedGeometry, place
from .inputs.env_schema import Environment
from .inputs.fmt import format_file
from .inputs.graph_schema import Graph
from .inputs.load import Inputs, load_inputs, read_inputs_sections
from .inputs.study_schema import Study
from .inputs.validate import ValidationReport, has_error, validate_all
from .report.html_view import write_view_html_full
from .report.plot import draw_run
from .report.validation_md import count_by_severity, render_validation_md, unique_findings
from .resolve.build import BuildResult, build_resolved, poses_used
from .resolve.resolved import resolved_json, view_factors_csv
from .types import Finding, Severity

TOOL_ROOT: Path = Path(__file__).resolve().parents[1]
CHECK_TOL: float = 0.01


def file_sha256(path: Path) -> str:
    """SHA-256 of a file with ``\\r\\n`` read as ``\\n`` (R16).

    Inputs: path (Path). Outputs: str, 64 hex characters.
    """
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_text(path: Path, text: str) -> None:
    """Write a text file (UTF-8, ``\\n``), creating folders. Inputs: path; text. Outputs: None."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def env_paths(names: str | None, root: Path) -> list[Path]:
    """Environment files selected by ``--env``.

    Inputs: names (str | None): comma-separated names or paths; None selects every
    ``environments/*.json``; root (Path): tool folder.
    Outputs: list[Path]. A name without ``.json`` is ``root/environments/<name>.json``.
    """
    if names is None:
        return sorted((root / "environments").glob("*.json"))
    out: list[Path] = []
    for word in (w.strip() for w in names.split(",")):
        if not word:
            continue
        out.append(Path(word) if word.endswith(".json") else root / "environments" / f"{word}.json")
    return out


def _common(parser: argparse.ArgumentParser) -> None:
    """Options shared by the solving commands. Inputs: parser. Outputs: None."""
    parser.add_argument("--study", help="study file (default: study.json of the tool folder)")
    parser.add_argument("--out", help="output folder (default: runs/ of the tool folder)")
    parser.add_argument("--workers", type=int, help="worker processes (default: the CPUs)")
    parser.add_argument("--no-cache", action="store_true", help="do not use the geometry cache")


def build_parser() -> argparse.ArgumentParser:
    """The argument parser with every command. Outputs: argparse.ArgumentParser."""
    parser = argparse.ArgumentParser(prog="thermal.py", description="Thermal tool (spec 5.13).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check", help="load, validate, trace (cached) and resolve")
    p.add_argument("graph")
    p.add_argument("--env", help="environments, comma separated (default: all)")
    _common(p)
    p = sub.add_parser("run", help="check, then solve the cases and write the run folder")
    p.add_argument("graph")
    p.add_argument("--env")
    p.add_argument("--life", help="bol, eol or both (default)")
    p.add_argument("--only", help="cases, comma separated")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--steady", action="store_true")
    _common(p)
    p = sub.add_parser("plot", help="redraw the charts of a run from its tables")
    p.add_argument("run_dir")
    p.add_argument("--all-nodes", action="store_true")
    p = sub.add_parser("heatflow", help="solve one point and draw its heat-flow map")
    p.add_argument("graph")
    p.add_argument("--env", required=True)
    p.add_argument("--life", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--coating", required=True)
    p.add_argument("--duty", type=float)
    p.add_argument("--attitude", type=int)
    _common(p)
    p = sub.add_parser("diff", help="what changed between two graphs")
    p.add_argument("graph_a")
    p.add_argument("graph_b")
    _common(p)
    p = sub.add_parser("fmt", help="rewrite files in canonical layout")
    p.add_argument("files", nargs="+")
    p.add_argument("--check", action="store_true", help="only report")
    return parser


@runtime_checkable
class InputsHook(Protocol):
    """Changes loaded inputs after validation (``run --quick`` uses it)."""

    def apply(self, inputs: Inputs) -> Inputs:
        """Return the changed inputs. Inputs: inputs (Inputs). Outputs: Inputs."""
        ...


@dataclass(slots=True)
class CheckState:
    """What ``check`` collected. Fields: findings; outputs (written files); traced,
    from_cache (counts of geometries); memo (geometry results by cache key); geometry
    (placed geometry and trace by environment name and pose, for ``run``).
    """

    findings: list[Finding] = field(default_factory=list)
    outputs: list[Path] = field(default_factory=list)
    traced: int = 0
    from_cache: int = 0
    memo: dict[str, GeometryResult] = field(default_factory=dict)
    geometry: dict[str, dict[str, tuple[PlacedGeometry, GeometryResult]]] = field(
        default_factory=dict
    )


def _geometry(
    placed: PlacedGeometry, study: Study, cache_dir: Path, use_cache: bool, state: CheckState
) -> GeometryResult:
    """Trace and map of a placed geometry, from memory, the cache or computed.

    Inputs: placed; study (numerics); cache_dir; use_cache; state (counts, memo).
    Outputs: GeometryResult.
    """
    n = study.numerics
    settings = GeometrySettings(n.rays_per_surface, n.ray_seed, n.visibility_directions)
    surfaces = placed.kernel()
    key = geometry_key(surfaces, settings)
    if key in state.memo:
        return state.memo[key]
    if use_cache:
        geo, cached = load_or_compute(surfaces, settings, cache_dir)
    else:
        geo, cached = compute_geometry(surfaces, settings), False
    state.memo[key] = geo
    state.traced += 0 if cached else 1
    state.from_cache += 1 if cached else 0
    return geo


def write_view_html(
    run_dir: Path,
    results: Sequence[tuple[str, BuildResult]],
    report: ValidationReport,
    inputs: Inputs,
    findings: Sequence[Finding],
) -> Path:
    """Write ``runs/<graph>/view.html`` (the full page of ``report.html_view``).

    Inputs: run_dir (Path); results (Sequence[(environment name, BuildResult)]); report
    (ValidationReport); inputs (Inputs): the loaded files; findings (Sequence[Finding]):
    every finding of the command (G5 to G7 and K5 included). Outputs: Path of the page.
    """
    return write_view_html_full(run_dir, results, report, inputs, findings)


def _check_env(
    graph: Graph,
    env: Environment,
    study: Study,
    hashes: tuple[str, str],
    paths: tuple[Path, Path, bool],
    state: CheckState,
    tol: float = CHECK_TOL,
) -> list[tuple[str, BuildResult]]:
    """Trace, check and resolve one environment; write its resolved files.

    Inputs: graph; env; study; hashes (graph, environment SHA-256); paths (run folder,
    cache folder, use cache); state; tol (float): G6 / G7 threshold (R30).
    Outputs: list of (environment name, BuildResult).
    """
    run_dir, cache_dir, use_cache = paths
    traced: list[tuple[PlacedGeometry, GeometryResult]] = []
    for pose in poses_used(graph, env):
        placed = place(graph, env, pose)
        traced.append((placed, _geometry(placed, study, cache_dir, use_cache, state)))
    state.geometry[env.name] = {placed.pose: (placed, geo) for placed, geo in traced}
    n = study.numerics
    state.findings += traced_checks(env, traced, n.max_back_hit, tol, tol)
    out: list[tuple[str, BuildResult]] = []
    folder = run_dir / env.name / "resolved"
    for placed, geo in traced:
        result = build_resolved(graph, env, study, placed, geo, hashes)
        state.findings += result.findings
        json_path = folder / f"{placed.pose}.json"
        csv_path = folder / f"{placed.pose}.view_factors.csv"
        write_text(json_path, resolved_json(result.resolved))
        write_text(csv_path, view_factors_csv(result.exchange))
        state.outputs += [json_path, csv_path]
        out.append((env.name, result))
    return out


def _show(path: Path) -> str:
    """A path relative to the working directory when possible. Outputs: str."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


@dataclass(slots=True)
class CheckRun:
    """Everything ``check`` produced; ``run`` continues from it.

    Fields: inputs (Inputs); report (ValidationReport); state (CheckState); results
    (list of (environment name, BuildResult)); traced (bool): the geometry was traced;
    env_files (list[Path]): the environment files in load order.
    """

    inputs: Inputs
    report: ValidationReport
    state: CheckState
    results: list[tuple[str, BuildResult]]
    traced: bool
    env_files: list[Path]


def check_inputs(
    graph_path: Path, env_files: list[Path], study_path: Path, adjust: InputsHook | None
) -> CheckRun:
    """Load, validate and run the static geometry rules (no file is written).

    Inputs: graph_path; env_files; study_path; adjust (InputsHook | None): changes the
    loaded inputs after validation (``run --quick``). Outputs: CheckRun.
    """
    inputs = load_inputs(graph_path, env_files, study_path)
    report = validate_all(inputs, read_inputs_sections())
    if adjust is not None:
        inputs = adjust.apply(inputs)
    state = CheckState(findings=list(report.findings))
    if inputs.graph is not None and inputs.study is not None:
        for env in inputs.environments:
            state.findings += static_checks(inputs.graph, env, poses_used(inputs.graph, env))
    return CheckRun(inputs, report, state, [], False, env_files)


def check_geometry(
    cr: CheckRun, graph_path: Path, run_dir: Path, cache: tuple[Path, bool], tol: float
) -> None:
    """Trace, check and resolve every environment unless an ERROR was found.

    Inputs: cr (filled in place); graph_path; run_dir (resolved files go under it);
    cache (folder, use it); tol (G6 / G7 threshold). Outputs: None.
    """
    graph, study = cr.inputs.graph, cr.inputs.study
    if graph is None or study is None or has_error(cr.state.findings):
        return
    cr.traced = True
    by_name = {p.name: p for p in cr.env_files}
    for env in cr.inputs.environments:
        hashes = (file_sha256(graph_path), file_sha256(by_name[env.source]))
        paths = (run_dir, cache[0], cache[1])
        cr.results += _check_env(graph, env, study, hashes, paths, cr.state, tol)


def write_check_report(cr: CheckRun, run_dir: Path, title: str, findings: list[Finding]) -> Path:
    """Write ``validation.md`` and the viewer into a run folder.

    Inputs: cr; run_dir; title (graph name); findings (all findings to report).
    Outputs: Path of ``validation.md``.
    """
    names = [env.name for env in cr.inputs.environments]
    report = cr.report
    text = render_validation_md(
        title, report.fixed_finishes, report.coatings, findings, report.provenance, names
    )
    path = run_dir / "validation.md"
    write_text(path, text)
    write_view_html(run_dir, cr.results, report, cr.inputs, findings)
    return path


def cmd_check(args: argparse.Namespace) -> int:
    """The ``check`` command. Inputs: args (parsed). Outputs: int, exit code."""
    start = time.perf_counter()
    graph_path = Path(args.graph)
    study_path = Path(args.study) if args.study else TOOL_ROOT / "study.json"
    out_root = Path(args.out) if args.out else TOOL_ROOT / "runs"
    cache_dir = TOOL_ROOT / ".cache"
    cr = check_inputs(graph_path, env_paths(args.env, TOOL_ROOT), study_path, None)
    graph = cr.inputs.graph
    title = graph.name if graph is not None else graph_path.stem
    run_dir = out_root / title
    check_geometry(cr, graph_path, run_dir, (cache_dir, not args.no_cache), CHECK_TOL)
    state = cr.state
    state.outputs.insert(0, write_check_report(cr, run_dir, title, state.findings))
    _summary(title, state, cr.traced, args.no_cache, time.perf_counter() - start)
    return 1 if has_error(state.findings) else 0


def _summary(title: str, state: CheckState, traced: bool, no_cache: bool, seconds: float) -> None:
    """Print the short summary of ``check``. Outputs: None."""
    unique = unique_findings(state.findings)
    counts = count_by_severity(unique)
    print(f"check {title}: " + ", ".join(f"{n} {s.value}" for s, n in counts.items()))
    for f in unique:
        if f.severity is not Severity.INFO:
            print(f"  {f.severity.value} {f.rule} {f.obj}: {f.message}")
    if not traced:
        print("  not traced: fix the ERROR findings first")
    elif no_cache:
        print(f"  geometry: {state.traced} traced, cache not used")
    else:
        print(f"  geometry: {state.traced} traced, {state.from_cache} from the cache")
    for path in state.outputs:
        print(f"  wrote {_show(path)}")
    print(f"  {seconds:.1f} s")


def cmd_plot(args: argparse.Namespace) -> int:
    """The ``plot`` command: redraw the charts of a run folder from its tables.

    Inputs: args (parsed). Outputs: int, exit code (1 when the folder cannot be read).
    """
    start = time.perf_counter()
    run_dir = Path(args.run_dir)
    try:
        written = draw_run(run_dir, args.all_nodes)
    except (OSError, ValueError) as exc:
        print(f"plot {run_dir}: {exc}")
        return 1
    print(f"plot {run_dir}: {len(written)} charts, {time.perf_counter() - start:.1f} s")
    return 0


def cmd_fmt(args: argparse.Namespace) -> int:
    """The ``fmt`` command. Inputs: args (parsed). Outputs: int, exit code."""
    code = 0
    for name in args.files:
        path = Path(name)
        try:
            canonical = format_file(path, args.check)
        except (OSError, ValueError) as exc:
            print(f"{name}: cannot format ({exc})")
            code = 1
            continue
        if canonical:
            print(f"{name}: canonical")
        elif args.check:
            print(f"{name}: not canonical; run 'fmt' on it")
            code = 1
        else:
            print(f"{name}: rewritten")
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Inputs: argv (Sequence[str] | None): arguments without the program
    name; None reads ``sys.argv``. Outputs: int, exit code.
    Notes: the ``run`` and ``plot`` modules are imported when used; they import this
    module for the ``check`` steps.
    """
    args = build_parser().parse_args(argv)
    if args.command == "check":
        return cmd_check(args)
    elif args.command == "fmt":
        return cmd_fmt(args)
    elif args.command == "run":
        from .cases.run_cmd import cmd_run

        return cmd_run(args)
    elif args.command == "plot":
        return cmd_plot(args)
    elif args.command in ("heatflow", "diff"):
        print(f"{args.command}: not implemented yet")
        return 2
    print(f"unknown command {args.command}")
    return 2
