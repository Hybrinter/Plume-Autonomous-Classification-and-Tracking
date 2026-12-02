"""Trace jobs of one command: every row of every geometry on one thread pool.

Classes
-------
GeometryJob
    One placed geometry to trace and map: its cache key, surfaces and settings.
RowPart
    The two kinds of row: a view-factor row (``trace_row``) and a visibility row
    (``visibility_row``).

Functions
---------
make_job
    A job with its key (``geometry_key``).
compute_jobs
    The GeometryResult of every job, in job order. The rows of all jobs are tasks
    (job, part, surface index); they run with the most candidates first
    (``trace_candidates``, ``visibility_candidates``; ties by part, job and index).

Non-obvious behaviour:
- Order independence. The main thread stores each finished row at (job, part, index)
  and assembles a job with ``assemble_trace`` and ``assemble_visibility`` once every
  row is there, in index order. Rows share no mutable state and hold integer tallies,
  so the result is the same for any thread count and any completion order, and equal
  to that of one worker, where the rows run in the calling thread one after another.
- Threads. With ``workers`` above 1 and the compiled kernels (``accel.kernel_name()``),
  the rows run on one ``ThreadPoolExecutor(max_workers=workers)``; the kernels release
  the interpreter lock. ``rows.warm_up`` runs first in the calling thread, so no two
  threads compile a kernel at once. With ``workers`` equal to 1, or with the numpy
  kernels (they hold the interpreter lock and each row allocates large arrays), no pool
  starts: the rows run in the calling thread one after another, in the same task order.
- Errors. The ValueErrors of ``prepare_trace`` and ``prepare_visibility`` are raised
  before any row runs. The first exception of a row is raised in the calling thread;
  the rows not yet started are cancelled and the running ones are waited for. Nothing
  is written here: the caller saves the results to the cache afterwards, so a failed
  command leaves no cache file.

Satisfies: speed-up spec 4.2 items 7 and 8 (one pool for the rows of all geometries,
deduplication by key in the caller), 4.1 item 3 (result independent of threads).
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum

from .. import accel
from .cache import GeometryResult, GeometrySettings, geometry_key
from .rows import warm_up
from .shapes import Surface
from .trace import (
    TracePlan,
    TraceRow,
    TraceSettings,
    assemble_trace,
    prepare_trace,
    trace_candidates,
    trace_row,
)
from .visibility import (
    VisibilityPlan,
    VisibilityRow,
    assemble_visibility,
    prepare_visibility,
    visibility_candidates,
    visibility_row,
)


class RowPart(Enum):
    """Kind of a row task. Visibility sorts before trace at equal cost (more rays)."""

    VISIBILITY = "VISIBILITY"
    TRACE = "TRACE"


_PART_ORDER: dict[RowPart, int] = {RowPart.VISIBILITY: 0, RowPart.TRACE: 1}


@dataclass(frozen=True, slots=True)
class GeometryJob:
    """One placed geometry to compute.

    Fields: key (str), ``geometry_key(surfaces, settings)``; surfaces (tuple[Surface,
    ...]); settings (GeometrySettings).
    """

    key: str
    surfaces: tuple[Surface, ...]
    settings: GeometrySettings


@dataclass(frozen=True, slots=True)
class _Task:
    """One row of one job.

    Fields: job (int), index in the job list; part (RowPart); index (int), surface
    index; cost (int), candidate count.
    """

    job: int
    part: RowPart
    index: int
    cost: int


@dataclass(frozen=True, slots=True, eq=False)
class _Plans:
    """The plans of every job, in job order.

    Fields: trace (tuple[TracePlan, ...]); visibility (tuple[VisibilityPlan, ...]).
    """

    trace: tuple[TracePlan, ...]
    visibility: tuple[VisibilityPlan, ...]


@dataclass(slots=True)
class _Rows:
    """Finished rows by job and surface index; None until stored.

    Fields: trace (list[list[TraceRow | None]]); visibility
    (list[list[VisibilityRow | None]]).
    """

    trace: list[list[TraceRow | None]]
    visibility: list[list[VisibilityRow | None]]


def make_job(surfaces: tuple[Surface, ...], settings: GeometrySettings) -> GeometryJob:
    """Build the job of a placed geometry.

    Inputs: surfaces (tuple[Surface, ...]); settings (GeometrySettings).
    Outputs: GeometryJob with its cache key.
    """
    return GeometryJob(geometry_key(surfaces, settings), surfaces, settings)


def _plans(jobs: Sequence[GeometryJob]) -> _Plans:
    """Prepare the trace and the map of every job (raises their ValueErrors).

    Inputs: jobs (Sequence[GeometryJob]).
    Outputs: _Plans.
    """
    trace_plans: list[TracePlan] = []
    vis_plans: list[VisibilityPlan] = []
    for job in jobs:
        s = job.settings
        trace_plans.append(
            prepare_trace(job.surfaces, TraceSettings(s.rays_per_surface, s.seed, s.chunk_rays))
        )
        vis_plans.append(
            prepare_visibility(
                job.surfaces, s.visibility_directions, s.visibility_points, s.chunk_rays
            )
        )
    return _Plans(tuple(trace_plans), tuple(vis_plans))


def _tasks(plans: _Plans) -> list[_Task]:
    """Every row of every job, most candidates first.

    Inputs: plans (_Plans).
    Outputs: list[_Task], sorted by (-cost, part, job, index), a total order.
    """
    tasks: list[_Task] = []
    for j, (tp, vp) in enumerate(zip(plans.trace, plans.visibility, strict=True)):
        for i in range(len(tp.surfaces)):
            tasks.append(_Task(j, RowPart.TRACE, i, trace_candidates(tp, i)))
            tasks.append(_Task(j, RowPart.VISIBILITY, i, visibility_candidates(vp, i)))
    tasks.sort(key=lambda t: (-t.cost, _PART_ORDER[t.part], t.job, t.index))
    return tasks


def _run(plans: _Plans, task: _Task) -> TraceRow | VisibilityRow:
    """Compute one row (in a pool thread or the calling thread).

    Inputs: plans (_Plans); task (_Task).
    Outputs: TraceRow or VisibilityRow, by ``task.part``.
    """
    if task.part is RowPart.TRACE:
        return trace_row(plans.trace[task.job], task.index)
    return visibility_row(plans.visibility[task.job], task.index)


def _store(rows: _Rows, task: _Task, row: TraceRow | VisibilityRow) -> None:
    """Store a finished row at its (job, part, index).

    Inputs: rows (_Rows), changed in place; task (_Task); row (TraceRow |
    VisibilityRow). Outputs: None.
    """
    if isinstance(row, TraceRow):
        rows.trace[task.job][task.index] = row
    else:
        rows.visibility[task.job][task.index] = row


def _assemble(jobs: Sequence[GeometryJob], plans: _Plans, rows: _Rows) -> list[GeometryResult]:
    """Assemble every job from its stored rows.

    Inputs: jobs (Sequence[GeometryJob]); plans (_Plans); rows (_Rows), complete.
    Outputs: list[GeometryResult], in job order.
    """
    out: list[GeometryResult] = []
    for j, job in enumerate(jobs):
        trows = [r for r in rows.trace[j] if r is not None]
        vrows = [r for r in rows.visibility[j] if r is not None]
        n_s = len(job.surfaces)
        if len(trows) != n_s or len(vrows) != n_s:
            raise RuntimeError(f"geometry {job.key}: rows missing after the trace")
        tr = assemble_trace(plans.trace[j], trows)
        vm = assemble_visibility(plans.visibility[j], vrows)
        out.append(GeometryResult(key=job.key, trace=tr, visibility=vm))
    return out


def compute_jobs(jobs: Sequence[GeometryJob], workers: int) -> list[GeometryResult]:
    """Trace and map every job with the rows of all jobs on one pool (module notes).

    Inputs: jobs (Sequence[GeometryJob]), distinct keys expected (a repeated key is
        computed twice); workers (int), trace threads, values below 1 count as 1.
    Outputs: list[GeometryResult], one per job in job order, each equal
        (``numpy.array_equal`` in every array) for any ``workers``.
    Notes: no pool for one worker or the numpy kernels; raises the first exception of a
        row after cancelling the rows not yet started.
    """
    if not jobs:
        return []
    plans = _plans(jobs)
    tasks = _tasks(plans)
    rows = _Rows(
        trace=[[None] * len(job.surfaces) for job in jobs],
        visibility=[[None] * len(job.surfaces) for job in jobs],
    )
    compiled = accel.kernel_name() == accel.KERNEL_COMPILED
    if compiled:
        warm_up()
    if workers <= 1 or not compiled:
        for task in tasks:
            _store(rows, task, _run(plans, task))
        return _assemble(jobs, plans, rows)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tcs-trace")
    try:
        futures = {pool.submit(_run, plans, task): task for task in tasks}
        for future in as_completed(futures):
            _store(rows, futures[future], future.result())
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return _assemble(jobs, plans, rows)
