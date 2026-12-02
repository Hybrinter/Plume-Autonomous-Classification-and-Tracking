"""Tests of tcs.geometry.jobs: one and four threads give equal results, equal to the
plan, rows and assembly run in this thread, with both kernels; no pool for one worker or
the numpy kernels; the task order; a row that raises ends the call."""

import numpy as np
import pytest
from tcs.geometry import jobs as jobs_mod
from tcs.geometry.cache import GeometryResult, GeometrySettings, geometry_key
from tcs.geometry.jobs import GeometryJob, RowPart, compute_jobs, make_job
from tcs.geometry.shapes import Surface
from tcs.geometry.trace import TracePlan, TraceRow, trace_row
from tests.geometry import ray_scenes
from tests.geometry.serial import rows_geometry

SET = GeometrySettings(rays_per_surface=3000, seed=7, visibility_directions=120, chunk_rays=999)


def _jobs() -> list[GeometryJob]:
    """Two geometries with holes, cylinders of both sides and parts in holes."""
    return [make_job(ray_scenes.box_with_parts(), SET), make_job(ray_scenes.cylinders(), SET)]


def _equal(a: GeometryResult, b: GeometryResult) -> bool:
    """Every array and number of two results is equal."""
    ta, tb, va, vb = a.trace, b.trace, a.visibility, b.visibility
    arrays = [
        (ta.areas_m2, tb.areas_m2), (ta.receive_only, tb.receive_only), (ta.raw, tb.raw),
        (ta.final, tb.final), (ta.back_hit_pairs, tb.back_hit_pairs),
        (ta.back_hit, tb.back_hit), (ta.worst_back_hit, tb.worst_back_hit),
        (va.directions, vb.directions), (va.facet_start, vb.facet_start),
        (va.facet_normals, vb.facet_normals), (va.facet_shares, vb.facet_shares),
        (va.vis, vb.vis), (va.points_used, vb.points_used),
    ]  # fmt: skip
    scalars = [
        (ta.largest_move_from_raw, tb.largest_move_from_raw),
        (ta.row_sum_error, tb.row_sum_error),
        (ta.reciprocity_error, tb.reciprocity_error),
    ]
    return (
        a.key == b.key
        and ta.ids == tb.ids
        and va.ids == vb.ids
        and all(np.array_equal(x, y) for x, y in arrays)
        and np.array_equal(ta.near_escape_raw, tb.near_escape_raw, equal_nan=True)
        and all(x == y for x, y in scalars)
    )


def test_one_and_four_threads_are_equal(kernel: str) -> None:
    """1 and 4 threads give equal arrays, equal to the rows of each job in this thread."""
    jobs = _jobs()
    one = compute_jobs(jobs, 1)
    four = compute_jobs(jobs, 4)
    assert [r.key for r in four] == [j.key for j in jobs]
    for job, a, b in zip(jobs, one, four, strict=True):
        assert _equal(a, b)
        assert _equal(a, rows_geometry(job.surfaces, job.settings))


def test_no_pool_for_one_worker_or_numpy(kernel: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """One worker never starts a pool; the numpy kernels never do either."""

    def no_pool(max_workers: int, thread_name_prefix: str) -> None:
        """Fail if a pool is made."""
        raise AssertionError("pool started")

    jobs = [make_job(ray_scenes.back_to_back(), SET)]
    expected = rows_geometry(jobs[0].surfaces, SET)
    monkeypatch.setattr(jobs_mod, "ThreadPoolExecutor", no_pool)
    assert _equal(compute_jobs(jobs, 1)[0], expected)
    if kernel == "numpy":
        assert _equal(compute_jobs(jobs, 4)[0], expected)
    else:
        with pytest.raises(AssertionError, match="pool started"):
            compute_jobs(jobs, 4)


def test_tasks_most_candidates_first() -> None:
    """Every row of every job is a task once; the costs do not increase."""
    jobs = _jobs()
    tasks = jobs_mod._tasks(jobs_mod._plans(jobs))
    n_rows = sum(len(j.surfaces) for j in jobs)
    assert len(tasks) == 2 * n_rows
    assert len({(t.job, t.part, t.index) for t in tasks}) == 2 * n_rows
    assert {t.part for t in tasks} == {RowPart.TRACE, RowPart.VISIBILITY}
    costs = [t.cost for t in tasks]
    assert costs == sorted(costs, reverse=True)


def test_no_job_gives_no_result() -> None:
    """An empty job list gives an empty list."""
    assert compute_jobs([], 4) == []


@pytest.mark.parametrize("workers", [1, 4])
def test_a_row_that_raises_ends_the_call(workers: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The exception of one row reaches the caller."""
    real = trace_row

    def failing(plan: TracePlan, i: int) -> TraceRow:
        """Fail on surface 2."""
        if i == 2:
            raise RuntimeError("row failed")
        return real(plan, i)

    monkeypatch.setattr(jobs_mod, "trace_row", failing)
    with pytest.raises(RuntimeError, match="row failed"):
        compute_jobs(_jobs(), workers)


def test_make_job_key() -> None:
    """make_job carries the cache key of its geometry."""
    surfaces: tuple[Surface, ...] = ray_scenes.tiles()
    job = make_job(surfaces, SET)
    assert job.key == geometry_key(surfaces, SET)
