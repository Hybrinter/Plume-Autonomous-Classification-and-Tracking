"""``run.json`` of a run folder, schema ``tcs-run/3`` (spec 6; spec 3.1 load totals;
speed-up spec 6 item 2).

Layout (keys in this order)::

    schema        "tcs-run/3"
    graph         {name, file, sha256}
    cases         {name, file, sha256}
    study         {file, sha256}
    environments  {<name>: {file, sha256}}
    configs       {folder, files: {<file>: sha256}}   the seven configuration files
    tool_sha256   SHA-256 of the tcs sources
    workers       int
    solve_processes  int: 1 when the cases were solved in the main process, else the
                  size of the spawn pool
    kernels       {solve, trace}: "compiled" or "numpy"; solve: the time-step kernel of
                  the main process; trace: the row kernels of the trace of this command
                  (both ``accel.kernel_name`` in the main process)
    started, finished   UTC, ISO 8601 to the second
    seconds       {total, trace, solve, report}
    geometry      {traced, from_cache}
    solved        {bound_hot, bound_cold, orbit, transient}: cases with a solution
    findings      {ERROR, WARN, INFO}: every finding of the run, duplicates once
    case_results  [{id, kind, environment, status, orbits?, stopped?, settle_orbit?,
                    settle_time_h?}]: every case in file order
    bound_loads   [{case, flux, envelope_total_w, instant_total_w}]: every hot bound
                  and flux set
    charts_drawn  bool: false for ``run --no-charts`` (``plot`` draws them later)

Non-obvious behaviour:
    - ``cases`` is the case file (the charts read its ``name``); the list of cases is
      ``case_results``.
    - ``status``: ``failed`` (the solve of the case failed), ``blocked`` (a case it
      refers to failed or did not converge), ``not_converged`` (a bound branch or the
      orbit-mean state did not converge, a repeating orbit not within
      ``orbit.max_orbits``, an ``until_settled`` transient that stopped at
      ``max_orbits``), else ``solved``.
    - ``orbits``: orbits run (orbit and transient). ``stopped`` (transient):
      ``duration``, ``settled`` or ``max_orbits``. ``settle_orbit`` and
      ``settle_time_h`` (``until_settled``): the settling orbit of the run and the end
      time of that orbit in hours; null when it did not settle.
    - ``seconds``: ``trace`` covers the trace, the resolve and the check pages; ``solve``
      the cases; ``report`` the rows, the check rules of the cases, the files and the
      charts; ``total`` the whole command. Rounded to 0.001 s.
    - ``tool_sha256`` hashes every ``tcs/**/*.py`` in sorted order with its relative
      path, ``\\r\\n`` read as ``\\n``, so a Windows checkout gives the same value.
    - File hashes are those of ``check_cmd.file_sha256``.
    - ``tcs-run/3`` added ``charts_drawn``, ``solve_processes`` and ``kernels`` to the
      layout of ``tcs-run/2``. ``kernels`` is an object so that other kernels can be
      recorded beside ``solve``; ``trace`` was added so, without a new schema tag.
    - ``kernels.trace`` is read when the trace starts, also when every geometry came
      from the cache. ``kernels.solve`` is read in the main process; spawn pool workers choose their
      kernel the same way (Numba importable and ``TCS_NO_NUMBA`` not set), but the test
      hook ``accel.set_disabled`` does not reach them.

Classes: Seconds, RunSources. Functions: tool_sha256, stamp, case_status, case_entry,
bound_loads, run_json, write_run_json.

Satisfies: spec 3.1 (load totals), 4.4 (configuration hashes), 6 (``run.json``).
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..accel import KERNEL_NUMPY
from ..check_cmd import TOOL_ROOT, file_sha256
from ..inputs.case_schema import CaseKind
from ..inputs.load_config import CONFIG_FILES
from ..report.tables import case_kind_word
from ..report.validation_md import count_by_severity, unique_findings
from ..types import Finding
from .outputs import InputFiles
from .settle import Stopped
from .solve_case import BoundSolution, CaseSolution, Failed, OrbitSolution, TransientSolution

RUN_SCHEMA = "tcs-run/3"
SECONDS_PER_HOUR: float = 3600.0
SECONDS_DECIMALS = 3


@dataclass(frozen=True, slots=True)
class Seconds:
    """Seconds of each phase of a run.

    Inputs (fields): total, trace, solve, report (float), s.
    """

    total: float
    trace: float
    solve: float
    report: float


@dataclass(frozen=True, slots=True)
class RunSources:
    """What ``run.json`` records besides the solutions and the findings.

    Inputs (fields): graph_name (str); cases_name (str); files (InputFiles); workers
        (int); started, finished (str): ``stamp``; seconds (Seconds); traced, from_cache
        (int): geometries; charts_drawn (bool): the run draws the charts;
        solve_kernel (str): ``accel.kernel_name()`` of the solve; solve_processes (int):
        1 for the main process, else the pool size; trace_kernel (str):
        ``accel.kernel_name()`` of the trace.
    """

    graph_name: str
    cases_name: str
    files: InputFiles
    workers: int
    started: str
    finished: str
    seconds: Seconds
    traced: int
    from_cache: int
    charts_drawn: bool = True
    solve_kernel: str = KERNEL_NUMPY
    solve_processes: int = 1
    trace_kernel: str = KERNEL_NUMPY


def tool_sha256() -> str:
    """SHA-256 over the ``tcs`` sources (sorted paths, ``\\r\\n`` read as ``\\n``).

    Outputs: str, 64 hex characters.
    """
    digest = hashlib.sha256()
    tcs = TOOL_ROOT / "tcs"
    for path in sorted(tcs.rglob("*.py")):
        digest.update(path.relative_to(tcs).as_posix().encode("ascii"))
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def stamp() -> str:
    """Current UTC time, ISO 8601 to the second. Outputs: str."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def case_status(solution: CaseSolution) -> str:
    """Status word of a case (see module notes).

    Inputs: solution (CaseSolution). Outputs: str.
    """
    if isinstance(solution, Failed):
        return "failed" if solution.blocked_by is None else "blocked"
    if isinstance(solution, BoundSolution):
        ok = all(br.converged for s in solution.solves for br in s.branches)
    elif isinstance(solution, OrbitSolution):
        ok = solution.result.converged and solution.result.branches[0].converged
    else:
        ok = solution.run.stopped is not Stopped.MAX_ORBITS
    return "solved" if ok else "not_converged"


def case_entry(solution: CaseSolution) -> dict[str, object]:
    """The ``case_results`` entry of one case (see module notes).

    Inputs: solution (CaseSolution). Outputs: dict[str, object].
    """
    case = solution.case
    entry: dict[str, object] = {
        "id": case.id,
        "kind": case_kind_word(case.kind),
        "environment": case.environment,
        "status": case_status(solution),
    }
    if isinstance(solution, OrbitSolution):
        entry["orbits"] = solution.result.orbits
    elif isinstance(solution, TransientSolution):
        run = solution.run
        entry["orbits"] = run.orbits_run
        entry["stopped"] = run.stopped.value.lower()
        if run.settle_orbit_all is not None:
            settled = run.settle_orbit_all > 0 and run.settle_time_s is not None
            entry["settle_orbit"] = run.settle_orbit_all if settled else None
            hours = run.settle_time_s / SECONDS_PER_HOUR if run.settle_time_s else None
            entry["settle_time_h"] = hours if settled else None
    return entry


def bound_loads(solutions: Mapping[str, CaseSolution]) -> list[dict[str, object]]:
    """The two load totals of every hot bound and flux set (spec 3.1).

    Inputs: solutions (Mapping[str, CaseSolution]). Outputs: list[dict[str, object]]:
        ``case``, ``flux``, ``envelope_total_w``, ``instant_total_w``, in file order.
    """
    out: list[dict[str, object]] = []
    for solution in solutions.values():
        if not isinstance(solution, BoundSolution):
            continue
        for solve in solution.solves:
            env = solve.envelope
            if env is None:
                continue
            out.append({
                "case": solution.case.id, "flux": solve.flux,
                "envelope_total_w": env.envelope_total_w, "instant_total_w": env.instant_total_w,
            })  # fmt: skip
    return out


def _file(path: Path) -> dict[str, object]:
    """``{file, sha256}`` of a file. Inputs: path (Path). Outputs: dict."""
    return {"file": path.name, "sha256": file_sha256(path)}


def _solved(solutions: Mapping[str, CaseSolution]) -> dict[str, int]:
    """Cases with a solution by kind word. Inputs: solutions. Outputs: dict[str, int]."""
    counts = {case_kind_word(kind): 0 for kind in CaseKind}
    for solution in solutions.values():
        if not isinstance(solution, Failed):
            counts[case_kind_word(solution.case.kind)] += 1
    return counts


def run_json(
    src: RunSources, solutions: Mapping[str, CaseSolution], findings: Sequence[Finding]
) -> dict[str, object]:
    """Content of ``run.json`` (layout in the module notes).

    Inputs: src (RunSources); solutions (Mapping[str, CaseSolution]): in file order;
        findings (Sequence[Finding]): every finding of the run.
    Outputs: dict[str, object].
    """
    files = src.files
    counts = count_by_severity(unique_findings(list(findings)))
    sec = src.seconds
    places = SECONDS_DECIMALS
    config_files = {
        name: file_sha256(files.config_dir / name)
        for name in CONFIG_FILES
        if (files.config_dir / name).is_file()
    }
    return {
        "schema": RUN_SCHEMA,
        "graph": {"name": src.graph_name, **_file(files.graph)},
        "cases": {"name": src.cases_name, **_file(files.cases)},
        "study": _file(files.study),
        "environments": {name: _file(path) for name, path in files.environments},
        "configs": {"folder": str(files.config_dir), "files": config_files},
        "tool_sha256": tool_sha256(),
        "workers": src.workers,
        "solve_processes": src.solve_processes,
        "kernels": {"solve": src.solve_kernel, "trace": src.trace_kernel},
        "started": src.started,
        "finished": src.finished,
        "seconds": {
            "total": round(sec.total, places), "trace": round(sec.trace, places),
            "solve": round(sec.solve, places), "report": round(sec.report, places),
        },
        "geometry": {"traced": src.traced, "from_cache": src.from_cache},
        "solved": _solved(solutions),
        "findings": {s.value: n for s, n in counts.items()},
        "case_results": [case_entry(s) for s in solutions.values()],
        "bound_loads": bound_loads(solutions),
        "charts_drawn": src.charts_drawn,
    }  # fmt: skip


def write_run_json(path: Path, data: Mapping[str, object]) -> None:
    """Write ``run.json``: two-space indentation, ASCII, final line end.

    Inputs: path (Path); data (Mapping[str, object]). Outputs: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
