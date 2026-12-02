"""Shared test helpers: a geometry, a trace or a visibility map computed in this thread.

``geometry_of`` is one job of ``compute_jobs`` with one worker. ``trace_of`` and
``visibility_of`` run the plan, every row in index order and the assembly; together they
are the sequential reference that ``compute_jobs`` must equal.
"""

from tcs.geometry.cache import GeometryResult, GeometrySettings, geometry_key
from tcs.geometry.jobs import compute_jobs, make_job
from tcs.geometry.sampling import POINTS_PER_SURFACE
from tcs.geometry.shapes import Surface
from tcs.geometry.trace import (
    TraceResult,
    TraceSettings,
    assemble_trace,
    prepare_trace,
    trace_row,
)
from tcs.geometry.visibility import (
    VisibilityMap,
    assemble_visibility,
    prepare_visibility,
    visibility_row,
)


def geometry_of(surfaces: tuple[Surface, ...], settings: GeometrySettings) -> GeometryResult:
    """Trace and map one geometry: one job on one worker."""
    return compute_jobs([make_job(surfaces, settings)], 1)[0]


def trace_of(surfaces: tuple[Surface, ...], settings: TraceSettings) -> TraceResult:
    """Trace one geometry: the plan, every row in index order, the assembly."""
    plan = prepare_trace(surfaces, settings)
    return assemble_trace(plan, [trace_row(plan, i) for i in range(len(surfaces))])


def visibility_of(
    surfaces: tuple[Surface, ...],
    n_directions: int,
    points_per_surface: int = POINTS_PER_SURFACE,
    chunk_rays: int = 8192,
) -> VisibilityMap:
    """Map one geometry: the plan, every row in index order, the assembly."""
    plan = prepare_visibility(surfaces, n_directions, points_per_surface, chunk_rays)
    return assemble_visibility(plan, [visibility_row(plan, i) for i in range(len(surfaces))])


def rows_geometry(surfaces: tuple[Surface, ...], settings: GeometrySettings) -> GeometryResult:
    """The sequential reference of one job: ``trace_of`` and ``visibility_of``."""
    s = settings
    tr = trace_of(surfaces, TraceSettings(s.rays_per_surface, s.seed, s.chunk_rays))
    vm = visibility_of(surfaces, s.visibility_directions, s.visibility_points, s.chunk_rays)
    return GeometryResult(key=geometry_key(surfaces, settings), trace=tr, visibility=vm)
