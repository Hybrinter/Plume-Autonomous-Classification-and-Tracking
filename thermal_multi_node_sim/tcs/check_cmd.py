"""The ``check`` command and the three check steps that ``run``, ``heatflow`` and ``diff``
reuse (spec 5.2, 4.4).

``check GRAPH [--cases FILE] [--env a,b] [--config-dir DIR] [--workers N]``: load the
configs, the graph, the study, the environments and (with ``--cases``) the case file; run
the static rules, the case rules and the static geometry rules (G1 to G4, K4) for the
(environment, pose) pairs that are traced. With an ERROR it writes ``validation.md`` and
``view.html`` and stops before the trace. Otherwise: place every pair, then trace and map
every geometry that is neither in memory nor in the cache (``.cache/geometry_<key>.npz``)
on one pool of ``--workers`` threads (``geometry.jobs.compute_jobs``; the same placed
geometry in two environments is traced once) and save them to the cache; then per pair
the traced rules (G5 to G7, K5), resolve (G8, E3) and write
``<out>/<graph>/<environment>/resolved/<pose>.json`` and ``.view_factors.csv``; then the
two pages. Other files of an earlier run are left untouched. Exit code 1 if any ERROR.

The three steps:
    - ``load_check_inputs``: load and validate everything; choose the pairs to trace;
      no file is written.
    - ``trace_and_resolve``: place every pair, trace (cache or compute, all geometries on
      one pool), check and resolve the pairs; write the resolved files.
    - ``write_check_pages``: write ``validation.md`` and ``view.html``.

Non-obvious behaviour:
    - Paths of ``study.json``, ``environments/``, ``runs/`` and ``.cache/`` default to the
      tool folder (the parent of ``tcs``), not to the working directory.
    - Pairs without ``--cases``: per environment (every ``environments/*.json``, or those
      of ``--env``) the poses of ``poses_used`` (the declared ``poses``, else every graph
      pose). With ``--cases``: the environments the cases name are loaded and validated
      (no other environment), and only the (environment, pose) pairs that the resolved
      cases use are traced; ``--env`` then narrows the traced pairs, not the validation.
    - The trace settings are the five keys of ``configs.geometry``; G5 takes
      ``configs.checks.max_back_hit``, G6 and G7 take ``configs.checks.geometry_check_tol``.
    - A config ERROR, like an input ERROR, stops before the trace. Config findings come
      first in the findings list.
    - ``--workers`` is the number of trace threads (``cli.workers_of``: default
      ``TCS_WORKERS``, else half the logical processors; at least 1). The result does not
      depend on it. With 1, or with the numpy kernels, the rows run in this thread.
    - ``trace_and_resolve`` calls ``accel.warn_fallback`` before the trace: one stderr
      line per process when Numba is not usable; stdout is unchanged. It records
      ``accel.kernel_name()`` in ``GeometryRun.kernel`` (``run.json`` of ``run``).
    - The geometries are saved to the cache only after every job is computed: a row that
      raises ends the command with its exception and no cache file is written.
    - File hashes are SHA-256 of the bytes with ``\\r\\n`` read as ``\\n``.
    - ``--no-cache`` neither reads nor writes the geometry cache.
    - With the cache in use, ``trace_and_resolve`` first deletes the cache files of an
      older trace version (``geometry.cache.remove_old_versions``) and keeps the deleted
      paths in ``GeometryRun.removed``; ``removed_line`` gives the one stdout line about
      them. ``check`` prints it after its ``geometry:`` line, so the first line stays the
      summary line; ``run`` and ``heatflow`` print it right after the trace, as they print
      the leftover lines; ``diff`` gets it through ``cmd_check``. Nothing is printed when
      nothing was deleted, so a second command prints no line.
    - A graph without any payload surface has nothing to trace: it is a G1 ERROR.
    - ``trace_and_resolve`` takes the load views of the command (``envload.ViewStore``):
      ``run`` and ``heatflow`` pass the store their solve uses, so each view is built
      once per command; ``check`` passes None and the resolve uses one private store.

Classes: CheckInputs, GeometryRun. Functions: file_sha256, write_text, env_paths,
show_path, no_surface_findings, geometry_settings, wanted_pairs, load_check_inputs,
trace_and_resolve, removed_line, write_check_pages, cmd_check.

Satisfies: spec 4.4 (``--config-dir``), 5.2 (``check``), 6 (``validation.md``,
``view.html``, ``resolved/<pose>.json``); speed-up spec 4.2 items 8, 9 and 11, 5 item 5.
"""

import argparse
import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import accel
from .cases.envload import ViewStore
from .cli import workers_of
from .geometry.cache import (
    GeometryResult,
    GeometrySettings,
    load_geometry,
    remove_old_versions,
    save_geometry,
)
from .geometry.checks import static_checks, traced_checks
from .geometry.jobs import GeometryJob, compute_jobs, make_job
from .geometry.place import PlacedGeometry, place
from .geometry.shapes import Surface
from .inputs.case_schema import CaseDef, CaseFile, resolve_cases
from .inputs.env_schema import Environment
from .inputs.graph_schema import Graph
from .inputs.load import Inputs, load_cases, load_inputs, read_inputs_sections
from .inputs.load_config import DEFAULT_CONFIG_DIR, load_configs
from .inputs.validate import ValidationReport, has_error, validate_all, validate_with_cases
from .report.html_view import write_view_html_full
from .report.validation_md import count_by_severity, render_validation_md, unique_findings
from .resolve.build import BuildResult, build_resolved, poses_used
from .resolve.resolved import resolved_json, view_factors_csv
from .settings import Configs, GeometryConfig
from .types import Finding, Severity

TOOL_ROOT: Path = Path(__file__).resolve().parents[1]
CACHE_DIR: Path = TOOL_ROOT / ".cache"

type GeometryByPose = dict[str, dict[str, tuple[PlacedGeometry, GeometryResult]]]


def file_sha256(path: Path) -> str:
    """SHA-256 of a file with ``\\r\\n`` read as ``\\n``.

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


def show_path(path: Path) -> str:
    """A path relative to the working directory when possible. Outputs: str."""
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def no_surface_findings(graph: Graph) -> list[Finding]:
    """Rule G1 for a graph without any payload surface (nothing to trace).

    Inputs: graph (Graph). Outputs: list[Finding]: one ERROR on ``<source>:nodes``, or
    empty when any node has a surface.
    """
    if any(node.surfaces for node in graph.nodes):
        return []
    message = (
        "the graph has no surface, so there is nothing to ray trace; add at least one "
        "payload surface (for a conduction-only bench, one surface with a finish of "
        "absorptance 0 and emittance 0)."
    )
    return [Finding("G1", Severity.ERROR, f"{graph.source}:nodes", message)]


def geometry_settings(cfg: GeometryConfig) -> GeometrySettings:
    """Trace settings from the geometry config (all five keys).

    Inputs: cfg (GeometryConfig). Outputs: GeometrySettings.
    """
    return GeometrySettings(
        cfg.rays_per_surface,
        cfg.ray_seed,
        cfg.visibility_directions,
        cfg.visibility_points_per_surface,
        cfg.chunk_rays,
    )


@dataclass(slots=True, frozen=True)
class CheckInputs:
    """Everything ``load_check_inputs`` loaded and found; no file is written yet.

    Inputs (fields):
        inputs (Inputs): graph, environments, study as loaded.
        configs (Configs | None): None when a config file has an ERROR.
        case_file (CaseFile | None): the loaded case file; None without ``--cases`` or
            when it did not load.
        cases (tuple[CaseDef, ...]): the cases with ``like`` applied; empty without a file.
        report (ValidationReport): static rules of inputs and cases with the tables.
        findings (tuple[Finding, ...]): config findings, then the report's, then G1 of a
            bare graph and the static geometry rules of the traced pairs.
        env_files (tuple[Path, ...]): environment files in load order.
        pairs (dict[str, tuple[str, ...]]): environment name -> poses to trace, in load
            order of the environments and graph order of the poses.
    """

    inputs: Inputs
    configs: Configs | None
    case_file: CaseFile | None
    cases: tuple[CaseDef, ...]
    report: ValidationReport
    findings: tuple[Finding, ...]
    env_files: tuple[Path, ...]
    pairs: dict[str, tuple[str, ...]]

    @property
    def ready(self) -> bool:
        """True when the trace may start: everything loaded and no ERROR. Outputs: bool."""
        return (
            self.inputs.graph is not None
            and self.inputs.study is not None
            and self.configs is not None
            and not has_error(self.findings)
        )


@dataclass(slots=True)
class GeometryRun:
    """What ``trace_and_resolve`` produced.

    Inputs (fields):
        geometry (GeometryByPose): environment -> pose -> (placed geometry, trace).
        results (list[(environment name, BuildResult)]): in trace order.
        findings (list[Finding]): G5 to G7, K5, G8 and E3.
        outputs (list[Path]): resolved files written.
        traced (int): geometries computed; from_cache (int): geometries read from the cache.
            A geometry that two environments share counts once.
        kernel (str): ``accel.kernel_name()`` when the trace started (``"numpy"`` when
            nothing was traced).
        removed (list[Path]): cache files of an older trace version deleted before the
            trace (``geometry.cache.remove_old_versions``), sorted.
    Notes: every field has a default because production builds empty or partial runs:
        ``trace_and_resolve`` starts from ``GeometryRun()`` (and returns it as it is when
        nothing is traced), and ``run`` stops with ``GeometryRun()`` or
        ``GeometryRun(findings=...)`` before any trace.
    """

    geometry: GeometryByPose = field(default_factory=dict)
    results: list[tuple[str, BuildResult]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    outputs: list[Path] = field(default_factory=list)
    traced: int = 0
    from_cache: int = 0
    kernel: str = accel.KERNEL_NUMPY
    removed: list[Path] = field(default_factory=list)


def _env_names(names: str | None) -> set[str] | None:
    """Environment names of ``--env`` (file stems for paths). Outputs: set[str] | None."""
    if names is None:
        return None
    words = (w.strip() for w in names.split(","))
    return {Path(w).stem if w.endswith(".json") else w for w in words if w}


def wanted_pairs(
    graph: Graph,
    envs: Sequence[Environment],
    cases: Sequence[CaseDef] | None,
    only: set[str] | None,
) -> dict[str, tuple[str, ...]]:
    """The (environment, pose) pairs to trace.

    Inputs: graph (Graph); envs (Sequence[Environment]): loaded environments; cases
    (Sequence[CaseDef] | None): resolved cases, None without a case file; only
    (set[str] | None): environment names of ``--env``, None for all.
    Outputs: dict environment name -> poses (graph order); an environment without a pose
    is left out.
    Notes: with cases, a pose the graph does not have is left out (rule S4 reports it).
    """
    out: dict[str, tuple[str, ...]] = {}
    for env in envs:
        if only is not None and env.name not in only:
            continue
        if cases is None:
            poses = poses_used(graph, env)
        else:
            named = {c.pose for c in cases if c.environment == env.name and c.pose is not None}
            poses = tuple(p for p in graph.poses if p in named)
        if poses:
            out[env.name] = tuple(poses)
    return out


def _case_env_files(case_file: CaseFile | None, root: Path) -> list[Path]:
    """Environment files of the environments the cases name (existing files only).

    Inputs: case_file (CaseFile | None); root (Path): tool folder.
    Outputs: list[Path] in name order. Notes: a name without a file is left to rule S4.
    """
    if case_file is None:
        return []
    names = sorted({c.environment for c in resolve_cases(case_file) if c.environment})
    paths = [root / "environments" / f"{name}.json" for name in names]
    return [p for p in paths if p.is_file()]


def load_check_inputs(
    graph_path: Path,
    study_path: Path,
    config_dir: Path,
    env_names: str | None,
    cases_path: Path | None,
    root: Path = TOOL_ROOT,
) -> CheckInputs:
    """Load and validate the inputs of a check; choose the pairs to trace.

    Inputs: graph_path (Path); study_path (Path); config_dir (Path): the configs folder;
    env_names (str | None): ``--env``; cases_path (Path | None): ``--cases``; root (Path):
    tool folder (``environments/`` lives there).
    Outputs: CheckInputs. Notes: writes nothing; see the module notes for the pairs.
    """
    loaded_cfg = load_configs(config_dir)
    configs = loaded_cfg.value
    case_file: CaseFile | None = None
    cases: tuple[CaseDef, ...] = ()
    if cases_path is None:
        env_files = env_paths(env_names, root)
        inputs = load_inputs(graph_path, env_files, study_path)
        report = validate_all(inputs, read_inputs_sections())
    else:
        loaded_cases = load_cases(cases_path)
        case_file = loaded_cases.value
        env_files = _case_env_files(case_file, root)
        inputs = load_inputs(graph_path, env_files, study_path)
        sections = read_inputs_sections()
        if configs is not None:
            report = validate_with_cases(inputs, sections, loaded_cases, configs)
        else:
            base = validate_all(inputs, sections)
            all_findings = (*base.findings, *loaded_cases.findings)
            report = ValidationReport(all_findings, base.finishes, base.provenance)
        cases = resolve_cases(case_file) if case_file is not None else ()
    findings: list[Finding] = [*loaded_cfg.findings, *report.findings]
    pairs: dict[str, tuple[str, ...]] = {}
    graph = inputs.graph
    if graph is not None and inputs.study is not None:
        findings += no_surface_findings(graph)
        chosen = None if cases_path is None else cases
        pairs = wanted_pairs(graph, inputs.environments, chosen, _env_names(env_names))
        for env in inputs.environments:
            if env.name in pairs:
                findings += static_checks(graph, env, pairs[env.name])
    return CheckInputs(
        inputs, configs, case_file, cases, report, tuple(findings), tuple(env_files), pairs
    )


def _geometries(
    surfaces: Sequence[tuple[Surface, ...]],
    settings: GeometrySettings,
    cache: tuple[Path, bool],
    workers: int,
    run: GeometryRun,
) -> list[GeometryResult]:
    """Trace and map of placed geometries, from the cache or computed on one pool.

    Inputs: surfaces (Sequence[tuple[Surface, ...]]): the kernel surfaces of each placed
    geometry; settings; cache (folder, use it); workers (int): trace threads; run
    (counts updated).
    Outputs: list[GeometryResult], one per entry of ``surfaces``.
    Notes: one job per distinct key that the cache does not hold; the computed results
    are saved (with the cache on) after every job is done.
    """
    by_key: dict[str, GeometryResult] = {}
    jobs: list[GeometryJob] = []
    keys: list[str] = []
    pending: set[str] = set()
    for surfs in surfaces:
        job = make_job(surfs, settings)
        keys.append(job.key)
        if job.key in by_key or job.key in pending:
            continue
        cached = load_geometry(job.key, tuple(s.id for s in surfs), cache[0]) if cache[1] else None
        if cached is not None:
            by_key[job.key] = cached
            run.from_cache += 1
        else:
            jobs.append(job)
            pending.add(job.key)
    computed = compute_jobs(jobs, workers)
    for geo in computed:
        by_key[geo.key] = geo
        if cache[1]:
            save_geometry(geo, cache[0])
    run.traced += len(jobs)
    return [by_key[k] for k in keys]


def trace_and_resolve(
    ci: CheckInputs,
    graph_path: Path,
    run_dir: Path,
    cache: tuple[Path, bool],
    views: ViewStore | None,
    workers: int,
) -> GeometryRun:
    """Place, trace, check and resolve every wanted pair; write the resolved files.

    Inputs: ci (CheckInputs): from ``load_check_inputs``; graph_path (Path): for its hash;
    run_dir (Path): ``<out>/<graph name>``; cache (tuple[Path, bool]): cache folder and
    whether to use it; views (ViewStore | None): the load views of the command, filled
    by the resolve; None (``check``, which solves nothing) for one private store; workers
    (int): trace threads.
    Outputs: GeometryRun; empty when ``ci.ready`` is False (nothing is traced, no cache
    file is deleted).
    Notes: with the cache in use, deletes the cache files of an older trace version first
    (``GeometryRun.removed``; nothing is printed here). Then places every pair, computes
    every missing geometry on one pool (``_geometries``), then checks and resolves per
    environment. Writes ``run_dir/<environment>/resolved/<pose>.json`` and
    ``<pose>.view_factors.csv`` for each pair.
    """
    run = GeometryRun()
    graph, study, configs = ci.inputs.graph, ci.inputs.study, ci.configs
    if graph is None or study is None or configs is None or not ci.ready:
        return run
    if cache[1]:
        run.removed = remove_old_versions(cache[0])
    accel.warn_fallback()
    run.kernel = accel.kernel_name()
    settings = geometry_settings(configs.geometry)
    store = views if views is not None else ViewStore()
    tol = configs.checks.geometry_check_tol
    by_name = {p.name: p for p in ci.env_files}
    graph_hash = file_sha256(graph_path)
    envs = [env for env in ci.inputs.environments if ci.pairs.get(env.name)]
    placed_by_env = [[place(graph, env, pose) for pose in ci.pairs[env.name]] for env in envs]
    flat = [placed for group in placed_by_env for placed in group]
    geos = iter(_geometries([p.kernel() for p in flat], settings, cache, workers, run))
    for env, group in zip(envs, placed_by_env, strict=True):
        traced = [(placed, next(geos)) for placed in group]
        run.geometry[env.name] = {p.pose: (p, g) for p, g in traced}
        run.findings += traced_checks(env, traced, configs.checks.max_back_hit, tol, tol)
        hashes = (graph_hash, file_sha256(by_name[env.source]))
        folder = run_dir / env.name / "resolved"
        for placed, geo in traced:
            result = build_resolved(
                graph, env, study, placed, geo, hashes, configs.geometry, configs.loads, store
            )
            run.findings += result.findings
            json_path = folder / f"{placed.pose}.json"
            csv_path = folder / f"{placed.pose}.view_factors.csv"
            write_text(json_path, resolved_json(result.resolved))
            write_text(csv_path, view_factors_csv(result.exchange))
            run.outputs += [json_path, csv_path]
            run.results.append((env.name, result))
    return run


def removed_line(run: GeometryRun) -> str | None:
    """The stdout line about the cache files of an older trace version.

    Inputs: run (GeometryRun).
    Outputs: str | None: ``removed <n> cache file(s) of an older trace version from
        <folder>``, without indentation; None when nothing was deleted.
    """
    if not run.removed:
        return None
    n = len(run.removed)
    files = "file" if n == 1 else "files"
    return (
        f"removed {n} cache {files} of an older trace version from "
        f"{show_path(run.removed[0].parent)}"
    )


def write_check_pages(
    ci: CheckInputs, run: GeometryRun, run_dir: Path, title: str
) -> tuple[Path, Path]:
    """Write ``validation.md`` and ``view.html`` into a run folder.

    Inputs: ci (CheckInputs); run (GeometryRun): empty when nothing was traced; run_dir
    (Path); title (str): graph name.
    Outputs: (path of ``validation.md``, path of ``view.html``).
    Notes: the pages list every finding of ``ci`` and ``run``.
    """
    findings = [*ci.findings, *run.findings]
    names = [env.name for env in ci.inputs.environments]
    report = ci.report
    text = render_validation_md(title, report.finishes, findings, report.provenance, names)
    md_path = run_dir / "validation.md"
    write_text(md_path, text)
    html_path = write_view_html_full(run_dir, run.results, report, ci.inputs, findings)
    return md_path, html_path


def cmd_check(args: argparse.Namespace) -> int:
    """The ``check`` command. Inputs: args (parsed). Outputs: int, exit code."""
    start = time.perf_counter()
    graph_path = Path(args.graph)
    study_path = Path(args.study) if args.study else TOOL_ROOT / "study.json"
    out_root = Path(args.out) if args.out else TOOL_ROOT / "runs"
    config_dir = Path(args.config_dir) if args.config_dir else DEFAULT_CONFIG_DIR
    cases_path = Path(args.cases) if args.cases else None
    ci = load_check_inputs(graph_path, study_path, config_dir, args.env, cases_path)
    graph = ci.inputs.graph
    title = graph.name if graph is not None else graph_path.stem
    run_dir = out_root / title
    cache = (CACHE_DIR, not args.no_cache)
    run = trace_and_resolve(ci, graph_path, run_dir, cache, None, workers_of(args.workers))
    pages = write_check_pages(ci, run, run_dir, title)
    findings = [*ci.findings, *run.findings]
    _summary(title, findings, run, ci.ready, args.no_cache, [*pages, *run.outputs])
    print(f"  {time.perf_counter() - start:.1f} s")
    return 1 if has_error(findings) else 0


def _summary(
    title: str,
    findings: list[Finding],
    run: GeometryRun,
    traced: bool,
    no_cache: bool,
    outputs: list[Path],
) -> None:
    """Print the short summary of ``check``.

    Inputs: title; findings; run; traced (bool): the trace started; no_cache (bool);
    outputs (list[Path]): files written. Outputs: None.
    Notes: the first line is always ``check <title>: <counts>``; the ``removed_line`` of
    the run, if any, follows the ``geometry:`` line.
    """
    unique = unique_findings(findings)
    counts = count_by_severity(unique)
    print(f"check {title}: " + ", ".join(f"{n} {s.value}" for s, n in counts.items()))
    for f in unique:
        if f.severity is not Severity.INFO:
            print(f"  {f.severity.value} {f.rule} {f.obj}: {f.message}")
    if not traced:
        print("  not traced: fix the ERROR findings first")
    elif no_cache:
        print(f"  geometry: {run.traced} traced, cache not used")
    else:
        print(f"  geometry: {run.traced} traced, {run.from_cache} from the cache")
    line = removed_line(run)
    if line is not None:
        print(f"  {line}")
    for path in outputs:
        print(f"  wrote {show_path(path)}")
