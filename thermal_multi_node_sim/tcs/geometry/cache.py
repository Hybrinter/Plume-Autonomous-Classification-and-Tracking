"""Geometry cache: one ``.npz`` per placed geometry with the trace result and the
visibility map.

Key: SHA-256 (hex) over the canonical text of the placed geometry and the settings that
change the numbers. Per surface, in order: id, shape kind, every shape number rounded to
1e-9 m (as an integer count of nanometres; unit vectors as integers of 1e-9), cylinder
side, holes in order with the same rounding, the ``receive_only`` flag. Then rays per
surface, seed, direction count, visibility points per surface (the setting; 36 gives the
same text, and so the same key, as before it was a setting), sectors per cylinder and
``TRACE_VERSION`` (3 since the compiled row kernels: a new version changes every key, so
files of an older version are never read).
The kernel set (compiled or numpy) is not in the key: the tests hold the two equal.
``chunk_rays`` is not in the key (the result does not depend on it),
nor is anything that is not geometry (masses, finishes, sky regions).

Files are written to ``geometry_<key>.tmp-<pid>-<random>.npz`` (a name no other writer,
process or thread, can have) and renamed into place (``os.replace``), so a crash never
leaves a half-written file under the final name. There is no lock: two writers of one
key write the same content. On Windows the replace raises ``PermissionError`` while
another process reads the final file: it is tried again every ``REPLACE_PAUSE_S`` for
``REPLACE_WAIT_S``; if it still fails and the final file exists and loads
(``load_geometry``), that file is taken as the result and the temporary file is removed;
else the error is raised (the temporary file removed). A file that cannot be read,
holds another key or other ids, or has inconsistent array shapes is treated as missing
and recomputed (and overwritten).

Each file also holds its trace version (entry ``version``). ``remove_old_versions``
deletes the files of the cache folder whose version is not ``TRACE_VERSION``, or that
have no version entry. It looks only at files directly in the folder named
``geometry_<64 lowercase hex digits>.npz``: never a temporary file, a subfolder (such
as ``numba/``) or any other file. A file that cannot be read as an npz archive, or
cannot be deleted (``OSError``, for example while another process reads it on Windows),
is left in place; it never raises. ``load_geometry`` does not read the entry: the key
already holds the version.

Functions
---------
canonical_text, geometry_key, cache_path, save_geometry, load_geometry,
remove_old_versions
"""

import contextlib
import hashlib
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..types import FloatArray
from .sampling import N_SECTORS, POINTS_PER_SURFACE
from .shapes import Shape, ShapeKind, Surface
from .trace import TRACE_VERSION, TraceResult
from .visibility import VisibilityMap

REPLACE_WAIT_S: float = 2.0
REPLACE_PAUSE_S: float = 0.05
_FINAL_NAME = re.compile(r"geometry_[0-9a-f]{64}\.npz")


@dataclass(frozen=True, slots=True)
class GeometrySettings:
    """Settings of one geometry computation.

    Fields: rays_per_surface (int); seed (int); visibility_directions (int);
    visibility_points (int), ``36 k^2`` sample points per surface; chunk_rays (int), not
    part of the key.
    """

    rays_per_surface: int
    seed: int
    visibility_directions: int
    visibility_points: int = POINTS_PER_SURFACE
    chunk_rays: int = 8192


@dataclass(frozen=True, slots=True, eq=False)
class GeometryResult:
    """Trace result and visibility map of one placed geometry.

    Fields: key (str); trace (TraceResult); visibility (VisibilityMap).
    """

    key: str
    trace: TraceResult
    visibility: VisibilityMap


def _nm(values: FloatArray | float) -> str:
    """Format numbers as integer counts of 1e-9, comma separated.

    Inputs: values (array or float).
    Outputs: str.
    """
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64)) * 1e9
    return ",".join(str(int(v)) for v in np.rint(arr))


def _shape_text(shape: Shape) -> str:
    """Return the canonical text of one shape.

    Inputs: shape (Shape).
    Outputs: str.
    """
    if shape.kind is ShapeKind.RECT:
        return f"RECT;{_nm(shape.corner)};{_nm(shape.edge_u)};{_nm(shape.edge_v)}"
    if shape.kind is ShapeKind.DISC:
        return f"DISC;{_nm(shape.center)};{_nm(shape.normal)};{_nm(shape.radius_m)}"
    return (
        f"CYLINDER;{_nm(shape.center)};{_nm(shape.axis)};{_nm(shape.radius_m)};"
        f"{_nm(shape.length_m)};{shape.side.value}"
    )


def canonical_text(surfaces: tuple[Surface, ...], settings: GeometrySettings) -> str:
    """Return the canonical text the cache key is computed from.

    Inputs: surfaces (tuple[Surface, ...]); settings (GeometrySettings).
    Outputs: str, one line per surface plus one settings line.
    """
    lines: list[str] = []
    for s in surfaces:
        holes = "|".join(_shape_text(h) for h in s.holes)
        lines.append(f"{s.id}|{_shape_text(s.shape)}|holes[{holes}]|ro={int(s.receive_only)}")
    lines.append(
        f"rays={settings.rays_per_surface};seed={settings.seed};"
        f"dirs={settings.visibility_directions};points={settings.visibility_points};"
        f"sectors={N_SECTORS};version={TRACE_VERSION}"
    )
    return "\n".join(lines)


def geometry_key(surfaces: tuple[Surface, ...], settings: GeometrySettings) -> str:
    """Return the cache key of a placed geometry and its settings.

    Inputs: surfaces (tuple[Surface, ...]); settings (GeometrySettings).
    Outputs: str, 64 hex characters.
    """
    return hashlib.sha256(canonical_text(surfaces, settings).encode("utf-8")).hexdigest()


def cache_path(cache_dir: Path, key: str) -> Path:
    """Return the cache file of a key.

    Inputs: cache_dir (Path); key (str).
    Outputs: Path, ``cache_dir / geometry_<key>.npz``.
    """
    return cache_dir / f"geometry_{key}.npz"


def save_geometry(result: GeometryResult, cache_dir: Path) -> Path:
    """Write a result to the cache (atomic rename, retried; module notes).

    Inputs: result (GeometryResult); cache_dir (Path), created if missing.
    Outputs: Path of the written file.
    Notes: stores ``TRACE_VERSION`` as the entry ``version`` (read by
        ``remove_old_versions``). Raises the ``PermissionError`` of ``os.replace`` when it
        lasts beyond ``REPLACE_WAIT_S`` and no loadable final file exists; other OSErrors
        at once.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    final = cache_path(cache_dir, result.key)
    tmp = cache_dir / f"geometry_{result.key}.tmp-{os.getpid()}-{secrets.token_hex(4)}.npz"
    tr, vm = result.trace, result.visibility
    np.savez(
        tmp,
        key=np.array(result.key),
        version=np.array(TRACE_VERSION, dtype=np.int64),
        ids=np.array(tr.ids, dtype=np.str_),
        areas_m2=tr.areas_m2,
        receive_only=tr.receive_only,
        raw=tr.raw,
        final=tr.final,
        back_hit_pairs=tr.back_hit_pairs,
        back_hit=tr.back_hit,
        worst_back_hit=tr.worst_back_hit,
        near_escape_raw=tr.near_escape_raw,
        scalars=np.array(
            [tr.largest_move_from_raw, tr.row_sum_error, tr.reciprocity_error], dtype=np.float64
        ),
        ints=np.array([tr.rays_per_surface, tr.seed], dtype=np.int64),
        directions=vm.directions,
        facet_start=vm.facet_start,
        facet_normals=vm.facet_normals,
        facet_shares=vm.facet_shares,
        vis=vm.vis,
        points_used=vm.points_used,
    )
    _replace_into(tmp, final, result)
    return final


def _replace_into(tmp: Path, final: Path, result: GeometryResult) -> None:
    """Rename the temporary file to the final one, retrying a ``PermissionError``.

    Inputs: tmp (Path): the written temporary file; final (Path); result
        (GeometryResult): its key and ids test a final file written by another writer.
    Outputs: None.
    Notes: see the module notes; the temporary file never stays behind on a
        ``PermissionError``.
    """
    deadline = time.monotonic() + REPLACE_WAIT_S
    while True:
        try:
            os.replace(tmp, final)
            return
        except PermissionError:
            if time.monotonic() < deadline:
                time.sleep(REPLACE_PAUSE_S)
                continue
            loaded = load_geometry(result.key, result.trace.ids, final.parent)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            if loaded is not None:
                return
            raise


def load_geometry(key: str, ids: tuple[str, ...], cache_dir: Path) -> GeometryResult | None:
    """Read a cached result, or return None if it is missing or not trustworthy.

    Inputs: key (str); ids (tuple[str, ...]), the expected surface ids in order;
    cache_dir (Path).
    Outputs: GeometryResult or None.
    Notes: any read error (truncated or corrupted file, missing array) counts as missing;
    so do a key or id mismatch and inconsistent shapes.
    """
    path = cache_path(cache_dir, key)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) != key or tuple(str(i) for i in z["ids"]) != ids:
                return None
            n_s = len(ids)
            scalars, ints = z["scalars"], z["ints"]
            tr = TraceResult(
                ids=ids,
                areas_m2=z["areas_m2"],
                receive_only=z["receive_only"],
                raw=z["raw"],
                final=z["final"],
                back_hit_pairs=z["back_hit_pairs"],
                back_hit=z["back_hit"],
                worst_back_hit=z["worst_back_hit"],
                near_escape_raw=z["near_escape_raw"],
                largest_move_from_raw=float(scalars[0]),
                row_sum_error=float(scalars[1]),
                reciprocity_error=float(scalars[2]),
                rays_per_surface=int(ints[0]),
                seed=int(ints[1]),
            )
            vm = VisibilityMap(
                ids=ids,
                directions=z["directions"],
                facet_start=z["facet_start"],
                facet_normals=z["facet_normals"],
                facet_shares=z["facet_shares"],
                vis=z["vis"],
                points_used=z["points_used"],
            )
    except Exception:  # any unreadable file is recomputed, never trusted
        return None
    n_f = vm.facet_normals.shape[0]
    shapes_ok = (
        tr.final.shape == (n_s, n_s + 1)
        and tr.raw.shape == (n_s, n_s + 1)
        and tr.back_hit_pairs.shape == (n_s, n_s)
        and tr.areas_m2.shape == (n_s,)
        and vm.facet_start.shape == (n_s + 1,)
        and int(vm.facet_start[-1]) == n_f
        and vm.vis.shape == (n_f, vm.directions.shape[0])
        and bool(np.all(np.isfinite(tr.final)))
    )
    if not shapes_ok:
        return None
    return GeometryResult(key=key, trace=tr, visibility=vm)


def _stored_version(path: Path) -> int | None:
    """The trace version a cache file holds.

    Inputs: path (Path): a cache file.
    Outputs: int | None: the ``version`` entry; None when the archive has no such entry
        or it is not a single integer.
    Notes: raises what ``numpy.load`` raises for a file that is not an npz archive (the
        caller keeps such a file).
    """
    with np.load(path, allow_pickle=False) as z:
        if "version" not in z.files:
            return None
        value = z["version"]
        if value.shape != () or value.dtype.kind not in "iu":
            return None
        return int(value)


def remove_old_versions(cache_dir: Path) -> list[Path]:
    """Delete the cache files of an older trace version (module notes).

    Inputs: cache_dir (Path): the cache folder; a missing folder deletes nothing.
    Outputs: list[Path]: the deleted files, sorted.
    Notes: deletes a ``geometry_<key>.npz`` directly in the folder whose ``version``
        entry is missing or is not ``TRACE_VERSION`` (read at call time). Temporary
        files, subfolders and other names are never looked at; a file that is not an npz
        archive or that cannot be deleted stays. Never raises.
    """
    try:
        entries = sorted(cache_dir.iterdir())
    except OSError:
        return []
    removed: list[Path] = []
    for path in entries:
        if _FINAL_NAME.fullmatch(path.name) is None or not path.is_file():
            continue
        try:
            version = _stored_version(path)
        except Exception:  # not an npz archive: left alone, never trusted or deleted
            continue
        if version == TRACE_VERSION:
            continue
        try:
            path.unlink()
        except OSError:
            continue
        removed.append(path)
    return removed
