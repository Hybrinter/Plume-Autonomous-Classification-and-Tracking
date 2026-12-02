"""Tests of tcs.geometry.cache: key, round trip, corrupted files, unique temporary names,
the retried replace and the removal of files of an older trace version."""

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tcs.geometry import cache
from tcs.geometry.cache import (
    GeometryResult,
    GeometrySettings,
    cache_path,
    geometry_key,
    load_geometry,
    remove_old_versions,
    save_geometry,
)
from tcs.geometry.shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect
from tcs.geometry.trace import TRACE_VERSION
from tests.geometry.serial import geometry_of

SET = GeometrySettings(rays_per_surface=2000, seed=1, visibility_directions=200)


def _geom(dz: float = 0.0, receive_only: bool = True) -> tuple[Surface, ...]:
    """A plate with a hole, the part in it, a bore and a receive-only plate."""
    hole = make_disc(np.array([0.5, 0.5, 0.0]), np.array([0, 0, 1.0]), 0.1)
    plate = make_rect(np.zeros(3), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    far = make_rect(np.array([0, 0, 1.0 + dz]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    bore = make_cylinder(np.array([2.0, 0, 0]), np.array([0, 0, 1.0]), 0.1, 0.3, CylinderSide.IN)
    return (
        Surface("plate", plate, holes=(hole,)),
        Surface("part", hole),
        Surface("bore", bore),
        Surface("far", far, receive_only=receive_only),
    )


def test_key_changes_with_what_matters() -> None:
    """Geometry, flags, rays, seed, directions and version change the key; chunk does not."""
    k0 = geometry_key(_geom(), SET)
    assert geometry_key(_geom(dz=1e-6), SET) != k0
    assert geometry_key(_geom(receive_only=False), SET) != k0
    assert geometry_key(_geom(), replace(SET, rays_per_surface=2001)) != k0
    assert geometry_key(_geom(), replace(SET, seed=2)) != k0
    assert geometry_key(_geom(), replace(SET, visibility_directions=201)) != k0
    assert geometry_key(_geom(), replace(SET, chunk_rays=17)) == k0
    assert geometry_key(_geom(dz=1e-13), SET) == k0
    assert geometry_key(tuple(reversed(_geom())), SET) != k0


def test_key_of_36_points_is_unchanged() -> None:
    """36 points give the pinned key of trace version 3; 144 do not."""
    assert SET.visibility_points == 36 and TRACE_VERSION == 3
    k0 = geometry_key(_geom(), SET)
    assert k0 == "57c4e35d730f495356f5d215f421e7e9943cd9a3dc89a9c6d1df70e19a6413c2"
    assert geometry_key(_geom(), replace(SET, visibility_points=144)) != k0


def test_key_changes_with_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new trace version gives a new key."""
    k0 = geometry_key(_geom(), SET)
    monkeypatch.setattr(cache, "TRACE_VERSION", cache.TRACE_VERSION + 1)
    assert geometry_key(_geom(), SET) != k0


def _load(tmp_path: Path) -> GeometryResult | None:
    """The cached result of _geom() with SET, or None."""
    surfaces = _geom()
    return load_geometry(geometry_key(surfaces, SET), tuple(s.id for s in surfaces), tmp_path)


def test_round_trip(tmp_path: Path) -> None:
    """A saved result loads back with identical arrays."""
    assert _load(tmp_path) is None
    res = geometry_of(_geom(), SET)
    save_geometry(res, tmp_path)
    again = _load(tmp_path)
    assert again is not None
    assert again.trace.ids == res.trace.ids
    assert np.array_equal(again.trace.final, res.trace.final)
    assert np.array_equal(again.trace.raw, res.trace.raw)
    assert np.array_equal(again.trace.worst_back_hit, res.trace.worst_back_hit)
    assert again.trace.largest_move_from_raw == res.trace.largest_move_from_raw
    assert np.array_equal(again.visibility.vis, res.visibility.vis)
    assert np.array_equal(again.visibility.facet_start, res.visibility.facet_start)
    assert list(tmp_path.iterdir()) == [cache_path(tmp_path, res.key)]


def test_corrupted_or_mismatching_file_is_recomputed(tmp_path: Path) -> None:
    """Garbage, a truncated file and a wrong key are not trusted."""
    res = geometry_of(_geom(), SET)
    save_geometry(res, tmp_path)
    path = cache_path(tmp_path, res.key)
    good = path.read_bytes()
    path.write_bytes(good[: len(good) // 2])
    assert load_geometry(res.key, res.trace.ids, tmp_path) is None
    path.write_bytes(b"not a zip file")
    assert _load(tmp_path) is None
    again = geometry_of(_geom(), SET)
    save_geometry(again, tmp_path)
    loaded = _load(tmp_path)
    assert loaded is not None and np.array_equal(loaded.trace.final, res.trace.final)
    assert load_geometry(res.key, ("a", "b", "c", "d"), tmp_path) is None
    other = replace(res, key="0" * 64)
    save_geometry(other, tmp_path)
    cache_path(tmp_path, "0" * 64).replace(path)
    assert load_geometry(res.key, res.trace.ids, tmp_path) is None


def _flaky_replace(monkeypatch: pytest.MonkeyPatch, failures: int | None) -> list[tuple[str, str]]:
    """Make os.replace raise PermissionError ``failures`` times (None: always); returns the
    calls."""
    real: Callable[[str, str], None] = os.replace
    calls: list[tuple[str, str]] = []

    def replace_(src: str, dst: str) -> None:
        """Fail like a Windows replace under a reader, then succeed."""
        calls.append((str(src), str(dst)))
        if failures is None or len(calls) <= failures:
            raise PermissionError(13, "Access is denied", str(dst))
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace_)
    monkeypatch.setattr(cache, "REPLACE_WAIT_S", 0.2)
    monkeypatch.setattr(cache, "REPLACE_PAUSE_S", 0.01)
    return calls


@pytest.mark.parametrize("failures", [1, 2])
def test_replace_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int) -> None:
    """A replace that fails once or twice is retried; the file loads; no temporary stays."""
    res = geometry_of(_geom(), SET)
    calls = _flaky_replace(monkeypatch, failures)
    path = save_geometry(res, tmp_path)
    assert len(calls) == failures + 1 and len({src for src, _ in calls}) == 1
    assert load_geometry(res.key, res.trace.ids, tmp_path) is not None
    assert list(tmp_path.iterdir()) == [path]


def test_replace_failing_with_a_loadable_file_is_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replace that always fails while another writer's final file loads is success."""
    res = geometry_of(_geom(), SET)
    path = save_geometry(res, tmp_path)
    calls = _flaky_replace(monkeypatch, None)
    assert save_geometry(res, tmp_path) == path
    assert len(calls) > 1
    assert list(tmp_path.iterdir()) == [path]


def test_replace_failing_without_a_final_file_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replace that always fails with no final file raises; no temporary stays."""
    res = geometry_of(_geom(), SET)
    _flaky_replace(monkeypatch, None)
    with pytest.raises(PermissionError):
        save_geometry(res, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_temporary_names_are_unique(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two saves of one key use different temporary names that carry the pid."""
    res = geometry_of(_geom(), SET)
    calls = _flaky_replace(monkeypatch, 0)
    save_geometry(res, tmp_path)
    save_geometry(res, tmp_path)
    sources = [Path(src).name for src, _ in calls]
    assert len(set(sources)) == 2
    assert all(f".tmp-{os.getpid()}-" in name for name in sources)


def test_saved_file_holds_the_trace_version(tmp_path: Path) -> None:
    """save_geometry stores TRACE_VERSION as an integer entry."""
    path = save_geometry(geometry_of(_geom(), SET), tmp_path)
    with np.load(path) as z:
        assert int(z["version"]) == TRACE_VERSION and z["version"].dtype.kind == "i"


def _old_file(res: GeometryResult, key: str, cache_dir: Path, mp: pytest.MonkeyPatch) -> Path:
    """Save a result under another key with the trace version before the current one."""
    with mp.context() as m:
        m.setattr(cache, "TRACE_VERSION", TRACE_VERSION - 1)
        path = save_geometry(replace(res, key=key), cache_dir)
    with np.load(path) as z:
        assert int(z["version"]) == TRACE_VERSION - 1
    return path


def test_old_versions_are_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files of an older version or without the entry go; every other file stays."""
    res = geometry_of(_geom(), SET)
    current = save_geometry(res, tmp_path)
    old = _old_file(res, "1" * 64, tmp_path, monkeypatch)
    old_bytes = old.read_bytes()
    no_entry = cache_path(tmp_path, "2" * 64)
    np.savez(no_entry, key=np.array("2" * 64))
    temporary = tmp_path / f"geometry_{'3' * 64}.tmp-123-abcd1234.npz"
    other = tmp_path / "other.npz"
    upper = tmp_path / f"geometry_{'A' * 64}.npz"
    unreadable = cache_path(tmp_path, "4" * 64)
    folder = tmp_path / f"geometry_{'5' * 64}.npz"
    numba = tmp_path / "numba"
    for path in (temporary, other, upper):
        path.write_bytes(old_bytes)
    unreadable.write_bytes(b"not a zip file")
    folder.mkdir()
    numba.mkdir()
    (numba / old.name).write_bytes(old_bytes)
    assert remove_old_versions(tmp_path) == sorted([old, no_entry])
    assert not old.exists() and not no_entry.exists()
    kept = (current, temporary, other, upper, unreadable, numba / old.name)
    assert all(path.is_file() for path in kept) and folder.is_dir()
    assert load_geometry(res.key, res.trace.ids, tmp_path) is not None
    assert remove_old_versions(tmp_path) == []
    assert remove_old_versions(tmp_path / "missing") == []


def test_a_file_that_cannot_be_deleted_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError of the delete leaves the file and is not raised."""
    res = geometry_of(_geom(), SET)
    locked = _old_file(res, "1" * 64, tmp_path, monkeypatch)
    old = _old_file(res, "2" * 64, tmp_path, monkeypatch)
    real = Path.unlink

    def unlink(self: Path, missing_ok: bool = False) -> None:
        """Fail like a file that another process reads on Windows."""
        if self == locked:
            raise PermissionError(13, "Access is denied", str(self))
        real(self, missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert remove_old_versions(tmp_path) == [old]
    assert locked.is_file() and not old.exists()
