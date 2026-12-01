"""The ``run`` command: ``check``, then every case, then the run folder (spec 5.12, 5.13;
notes R1, R2, R16, R17, R19, R26, R30, R32).

Steps:
    1. Leftovers of a crashed run are removed (R26). ``check`` runs into the temporary
       folder ``<target>.tmp-<pid>`` (``cli.check_inputs`` / ``check_geometry``), with
       the ``--quick`` reduction (R1: 20,000 rays, 500 directions, beta and duty lists
       reduced, G6/G7 threshold 0.03) applied after validation. The point references
       (S4) and the start files (I1) are checked too. With an ERROR, ``validation.md``
       and ``view.html`` go to the target as ``check`` writes them and nothing is solved
       (exit code 1).
    2. The cases are solved (``runner.solve_all``), level by level, in a spawn pool of
       ``--workers`` processes (default: the number of CPUs).
    3. Per environment and life: tables, histories, states, flow tables
       (``outputs.write_life``) and the charts (``report.plot.draw_environment_life``).
       Then ``summary.csv``, ``validation.md`` (every finding, E rules included),
       ``view.html``, the input copies under ``input/`` (the graph under its own file
       name, ``study.json``, ``environments/<name>.json``) and ``run.json``.
    4. Swap (``folders.swap_in``). A run of every environment and both lives replaces the
       whole target folder. With ``--env`` or ``--life`` and an existing target, only the
       ``<env>/<life>`` and ``<env>/resolved`` folders, the top-level files and the input
       copies of the environments run are replaced; ``summary.csv`` keeps the rows of
       the other environments and lives and ``run.json`` their entries.

Exit code: 1 when any ERROR finding was raised (results of a solved run are still
written; rows of non-converged points are kept and flagged, E2), 2 for a bad option or
a failed swap, else 0.

``run.json`` (the only file with times): ``schema`` (``tcs-run/1``), ``graph`` {name,
file, sha256}, ``study`` {file, sha256}, ``environments`` {name: {file, sha256}},
``tool_sha256`` (SHA-256 of the ``tcs`` sources), ``quick``, ``steady``, ``only``,
``lives``, ``workers``, ``started`` / ``finished`` (UTC ISO 8601), ``seconds``,
``geometry`` {traced, from_cache}, ``solves`` {steady, cyclic, transient},
``findings`` {ERROR, WARN, INFO}, ``cases`` [{environment, life, case, kind, points,
solved, failed: [point/coating], not_converged: [point/coating], worst_energy_imbalance}].

Classes: QuickAdjust. Functions: parse_lives, cmd_run.

Satisfies: spec 5.12, 5.13 ``run``, notes R1, R2, R16, R17, R19, R26, R30, R32.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from ..cli import (
    TOOL_ROOT,
    CheckRun,
    check_geometry,
    check_inputs,
    env_paths,
    file_sha256,
    write_check_report,
    write_text,
)
from ..inputs.env_schema import Case
from ..inputs.load import Inputs
from ..inputs.validate import has_error
from ..report.plot import RunInputs
from ..report.tables import (
    SummaryRow,
    case_kind_word,
    life_dir,
    read_summary,
    summary_path,
    summary_rows,
    write_summary,
)
from ..report.validation_md import count_by_severity, unique_findings
from ..resolve.exchange import Life
from ..types import Finding, Severity
from .assemble import EnvSetup
from .checks import point_reference_findings
from .folders import SwapError, clean_leftovers, swap_in, target_name, temp_path
from .outputs import write_life
from .points import quick_env
from .runner import EnvRun, RunOptions, life_word, make_env_run, solve_all
from .work import DrawJob, Executor

QUICK_RAYS: int = 20000
QUICK_DIRECTIONS: int = 500
QUICK_TOL: float = 0.03
FULL_TOL: float = 0.01
RUN_SCHEMA = "tcs-run/1"


@dataclass(frozen=True, slots=True)
class QuickAdjust:
    """The ``--quick`` change of the loaded inputs (R1); an ``cli.InputsHook``."""

    def apply(self, inputs: Inputs) -> Inputs:
        """Fewer rays and directions; reduced grids. Inputs: inputs. Outputs: Inputs."""
        study = inputs.study
        if study is not None:
            numerics = replace(
                study.numerics,
                rays_per_surface=min(study.numerics.rays_per_surface, QUICK_RAYS),
                visibility_directions=min(study.numerics.visibility_directions, QUICK_DIRECTIONS),
            )
            study = replace(study, numerics=numerics)
        envs = tuple(quick_env(env) for env in inputs.environments)
        return replace(inputs, study=study, environments=envs)


def parse_lives(text: str | None) -> tuple[Life, ...]:
    """Lives of ``--life`` (``bol``, ``eol``, ``bol,eol``; default both).

    Inputs: text (str | None). Outputs: tuple[Life, ...]. Raises ValueError.
    """
    if text is None:
        return (Life.BOL, Life.EOL)
    out: list[Life] = []
    for word in (w.strip().lower() for w in text.split(",")):
        if word == "bol" and Life.BOL not in out:
            out.append(Life.BOL)
        elif word == "eol" and Life.EOL not in out:
            out.append(Life.EOL)
        elif word not in ("bol", "eol"):
            raise ValueError(f"--life '{word}': use bol, eol or bol,eol")
    return tuple(sorted(out, key=lambda life: life.value))


def _tool_sha256() -> str:
    """SHA-256 over the ``tcs`` sources (sorted paths, ``\\r\\n`` read as ``\\n``)."""
    digest = hashlib.sha256()
    tcs = TOOL_ROOT / "tcs"
    for path in sorted(tcs.rglob("*.py")):
        digest.update(path.relative_to(tcs).as_posix().encode("ascii"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _stamp() -> str:
    """Current UTC time, ISO 8601 to the second. Outputs: str."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _copy_inputs(tmp: Path, graph_path: Path, study_path: Path, env_files: Sequence[Path]) -> None:
    """Exact copies of the files that were run under ``input/`` (R32). Outputs: None."""
    folder = tmp / "input"
    (folder / "environments").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(graph_path, folder / graph_path.name)
    shutil.copyfile(study_path, folder / "study.json")
    for path in env_files:
        shutil.copyfile(path, folder / "environments" / path.name)


def _case_entries(er: EnvRun, lives: Sequence[Life]) -> list[dict[str, object]]:
    """``cases`` entries of ``run.json`` for one environment. Outputs: list[dict]."""
    out: list[dict[str, object]] = []
    for life in lives:
        word = life_word(life)
        for case in er.setup.env.cases:
            state = er.cases.get((word, case.id))
            if state is None:
                continue
            failed, not_conv, worst = [], [], 0.0
            for (point, coating), sol in state.sols.items():
                if sol.error is not None or not sol.branches:
                    failed.append(f"{point}/{coating}")
                    continue
                series = sol.series
                if any(not b.converged for b in sol.branches) or (
                    series is not None and series.cycle_error_k is not None and not series.converged
                ):
                    not_conv.append(f"{point}/{coating}")
                values = [b.imbalance for b in sol.branches]
                if series is not None:
                    values.append(series.imbalance)
                worst = max(worst, *values)
            out.append({
                "environment": er.setup.env.name, "life": word, "case": case.id,
                "kind": case_kind_word(case.kind), "points": len(state.points),
                "solved": len(state.sols) - len(failed), "failed": failed,
                "not_converged": not_conv, "worst_energy_imbalance": worst,
            })  # fmt: skip
    return out


@dataclass(slots=True)
class _Run:
    """State of one ``run`` command (paths, options, check, environments, findings)."""

    args: argparse.Namespace
    graph_path: Path
    study_path: Path
    env_files: list[Path]
    lives: tuple[Life, ...]
    only: tuple[str, ...] | None
    target: Path
    tmp: Path
    started: str
    start: float
    cr: CheckRun | None = None
    envs: list[EnvRun] | None = None


def _env_file(run: _Run, source: str) -> Path:
    """Path of an environment file by its file name. Outputs: Path."""
    return next(p for p in run.env_files if p.name == source)


def _run_json(run: _Run, findings: Sequence[Finding], workers: int) -> dict[str, object]:
    """Content of ``run.json`` (layout in the module notes). Outputs: dict."""
    assert run.cr is not None and run.envs is not None
    graph = run.cr.inputs.graph
    solves = {"steady": 0, "cyclic": 0, "transient": 0}
    for er in run.envs:
        for kind, count in er.solves.items():
            solves[kind.lower()] += count
    counts = count_by_severity(unique_findings(list(findings)))
    return {
        "schema": RUN_SCHEMA,
        "graph": {
            "name": graph.name if graph is not None else run.graph_path.stem,
            "file": run.graph_path.name, "sha256": file_sha256(run.graph_path),
        },
        "study": {"file": run.study_path.name, "sha256": file_sha256(run.study_path)},
        "environments": {
            er.setup.env.name: {
                "file": er.setup.env.source,
                "sha256": file_sha256(_env_file(run, er.setup.env.source)),
            }
            for er in run.envs
        },
        "tool_sha256": _tool_sha256(),
        "quick": bool(run.args.quick), "steady": bool(run.args.steady),
        "only": list(run.only) if run.only is not None else None,
        "lives": [life_word(life) for life in run.lives], "workers": workers,
        "started": run.started, "finished": _stamp(),
        "seconds": round(time.perf_counter() - run.start, 1),
        "geometry": {"traced": run.cr.state.traced, "from_cache": run.cr.state.from_cache},
        "solves": solves,
        "findings": {s.value: n for s, n in counts.items()},
        "cases": [entry for er in run.envs for entry in _case_entries(er, run.lives)],
    }  # fmt: skip


def _partial(run: _Run) -> bool:
    """True when only the selected environments and lives replace their folders."""
    return (run.args.env is not None or run.args.life is not None) and run.target.is_dir()


def _merge_summary(run: _Run, rows: list[SummaryRow]) -> list[SummaryRow]:
    """Summary rows of this run plus the existing rows of other environments / lives."""
    path = summary_path(run.target)
    if not _partial(run) or not path.is_file():
        return rows
    assert run.envs is not None
    done = {(er.setup.env.name, life_word(life)) for er in run.envs for life in run.lives}
    try:
        old = [r for r in read_summary(path) if (r.environment, r.life) not in done]
    except OSError, ValueError:
        old = []
    merged = old + rows
    return sorted(merged, key=lambda r: (r.environment, r.life))


def _merge_run_json(run: _Run, data: dict[str, object]) -> dict[str, object]:
    """``run.json`` of a partial run: keep the other environments' entries."""
    path = run.target / "run.json"
    if not _partial(run) or not path.is_file():
        return data
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return data
    if not isinstance(old, dict):
        return data
    envs = dict(old.get("environments", {}))
    envs.update(data["environments"])  # type: ignore[call-overload]
    new_cases = data["cases"]
    assert isinstance(new_cases, list)
    done = {(c["environment"], c["life"]) for c in new_cases}
    kept = [c for c in old.get("cases", []) if (c.get("environment"), c.get("life")) not in done]
    return {**data, "environments": envs, "cases": kept + new_cases}


def _pairs(run: _Run) -> list[tuple[Path, Path]]:
    """(new, target) pairs of the swap. Outputs: list."""
    if not _partial(run):
        return [(run.tmp, run.target)]
    assert run.envs is not None
    tmp, target = run.tmp, run.target
    pairs: list[tuple[Path, Path]] = []
    for er in run.envs:
        name = er.setup.env.name
        pairs.append((tmp / name / "resolved", target / name / "resolved"))
        for life in run.lives:
            word = life_word(life)
            pairs.append((tmp / name / word, target / name / word))
        src = er.setup.env.source
        pairs.append(
            (tmp / "input" / "environments" / src, target / "input" / "environments" / src)
        )
    for name in ("validation.md", "view.html", "run.json", "summary.csv"):
        pairs.append((tmp / name, target / name))
    for name in (run.graph_path.name, "study.json"):
        pairs.append((tmp / "input" / name, target / "input" / name))
    return [(new, old) for new, old in pairs if new.exists()]


def _stop(run: _Run, findings: list[Finding]) -> int:
    """Write the check report to the target and stop before solving. Outputs: 1."""
    assert run.cr is not None
    graph = run.cr.inputs.graph
    title = graph.name if graph is not None else run.graph_path.stem
    run.target.mkdir(parents=True, exist_ok=True)
    write_check_report(run.cr, run.target, title, findings)
    shutil.rmtree(run.tmp, ignore_errors=True)
    _print_findings(title, findings)
    print("  not solved: fix the ERROR findings first")
    return 1


def _print_findings(title: str, findings: Sequence[Finding]) -> None:
    """Counts and every ERROR / WARN finding. Outputs: None."""
    unique = unique_findings(list(findings))
    counts = count_by_severity(unique)
    print(f"run {title}: " + ", ".join(f"{n} {s.value}" for s, n in counts.items()))
    for f in unique:
        if f.severity is not Severity.INFO:
            print(f"  {f.severity.value} {f.rule} {f.obj}: {f.message}")


def _setup(run: _Run) -> int | None:
    """Parse options, clean leftovers, check. Outputs: exit code to stop with, or None."""
    args = run.args
    for line in clean_leftovers(run.target):
        print(f"  {line}")
    adjust = QuickAdjust() if args.quick else None
    run.cr = check_inputs(run.graph_path, run.env_files, run.study_path, adjust)
    cr = run.cr
    graph, study = cr.inputs.graph, cr.inputs.study
    if graph is not None and study is not None:
        for env in cr.inputs.environments:
            cr.state.findings += point_reference_findings(env, study)
        if run.only is not None:
            known = {c.id for env in cr.inputs.environments for c in env.cases}
            unknown = [name for name in run.only if name not in known]
            if unknown:
                print(f"run: --only names unknown cases {unknown}")
                return 2
    tol = QUICK_TOL if args.quick else FULL_TOL
    cache = (TOOL_ROOT / ".cache", not args.no_cache)
    check_geometry(cr, run.graph_path, run.tmp, cache, tol)
    if has_error(cr.state.findings) or graph is None or study is None:
        return _stop(run, cr.state.findings)
    options = RunOptions(run.lives, run.only, bool(args.steady), TOOL_ROOT)
    run.envs = []
    for env in cr.inputs.environments:
        setup = EnvSetup(graph, env, study, cr.state.geometry[env.name])
        er = make_env_run(setup, options)
        cr.state.findings += er.findings
        er.findings = []
        run.envs.append(er)
    if has_error(cr.state.findings):
        return _stop(run, cr.state.findings)
    return None


def _cases_of(er: EnvRun) -> list[Case]:
    """Selected cases in file order. Outputs: list[Case]."""
    return [c for c in er.setup.env.cases if c.id in er.selected]


def cmd_run(args: argparse.Namespace) -> int:
    """The ``run`` command (see module notes). Inputs: args (parsed). Outputs: exit code."""
    start = time.perf_counter()
    graph_path = Path(args.graph)
    try:
        lives = parse_lives(args.life)
    except ValueError as exc:
        print(f"run: {exc}")
        return 2
    only = tuple(w.strip() for w in args.only.split(",") if w.strip()) if args.only else None
    out_root = Path(args.out) if args.out else TOOL_ROOT / "runs"
    name = target_name(graph_path.stem, bool(args.quick), bool(args.steady), only is not None)
    target = out_root / name
    run = _Run(
        args, graph_path, Path(args.study) if args.study else TOOL_ROOT / "study.json",
        env_paths(args.env, TOOL_ROOT), lives, only, target, temp_path(target), _stamp(), start,
    )  # fmt: skip
    try:
        stop = _setup(run)
        if stop is not None:
            return stop
        return _solve_and_write(run)
    finally:
        if run.tmp.exists():
            shutil.rmtree(run.tmp, ignore_errors=True)


def _solve_and_write(run: _Run) -> int:
    """Steps 2 to 4 of the module notes. Inputs: run. Outputs: exit code."""
    assert run.cr is not None and run.envs is not None
    cr, args = run.cr, run.args
    workers = args.workers if args.workers is not None else (os.cpu_count() or 1)
    options = RunOptions(run.lives, run.only, bool(args.steady), TOOL_ROOT)
    t0 = time.perf_counter()
    with Executor(workers) as executor:
        solve_all(run.envs, options, executor)
        t_solve = time.perf_counter() - t0
        graph, study = cr.inputs.graph, cr.inputs.study
        assert graph is not None and study is not None
        graph_sha = file_sha256(run.graph_path)
        _copy_inputs(run.tmp, run.graph_path, run.study_path, run.env_files)
        all_rows = []
        jobs: list[DrawJob] = []
        t1 = time.perf_counter()
        for er in run.envs:
            cr.state.findings += er.findings
            envs = {er.setup.env.name: er.setup.env}
            inputs = RunInputs(graph, study, envs, bool(args.quick))
            for life in run.lives:
                word = life_word(life)
                path = life_dir(run.tmp, er.setup.env.name, word)
                write_life(er, life, path, graph_sha)
                for case in _cases_of(er):
                    state = er.cases.get((word, case.id))
                    if state is not None:
                        all_rows += state.rows
                jobs.append(DrawJob(inputs, er.setup.env.name, word, path))
        n_charts = executor.draw(jobs)
        t_write = time.perf_counter() - t1
    write_summary(summary_path(run.tmp), _merge_summary(run, summary_rows(all_rows)))
    findings = cr.state.findings
    title = graph.name
    write_check_report(cr, run.tmp, title, findings)
    data = _merge_run_json(run, _run_json(run, findings, workers))
    write_text(run.tmp / "run.json", json.dumps(data, indent=2, ensure_ascii=True) + "\n")
    try:
        lines = swap_in(_pairs(run))
    except SwapError as exc:
        print(f"run {title}: {exc}")
        return 2
    _print_findings(title, findings)
    for line in lines:
        print(f"  {line}")
    solves = data["solves"]
    print(f"  solves: {solves}; {workers} worker(s)")
    print(f"  geometry: {cr.state.traced} traced, {cr.state.from_cache} from the cache")
    print(f"  solve {t_solve:.1f} s; tables and {n_charts} charts {t_write:.1f} s")
    print(f"  wrote {run.target}")
    print(f"  {time.perf_counter() - run.start:.1f} s")
    return 1 if has_error(findings) else 0
