"""Tests of tcs.geometry.kernels and tcs.geometry.packed: ray-by-ray equality with ``cast``.

The per-ray entry points (``cast_rays``, ``cast_any``, ``built_directions``) run the
production kernels with their optional per-ray outputs switched on.
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from tcs import accel
from tcs.geometry import kernels
from tcs.geometry.packed import candidate_lists, pack_scene
from tcs.geometry.raycast import build_scene, cast, hit_distances
from tcs.geometry.rows import warm_up
from tcs.geometry.sampling import cosine_directions, visibility_points
from tcs.geometry.shapes import Surface
from tcs.geometry.trace import (
    TraceSettings,
    prepare_trace,
    trace_row_compiled,
    trace_row_numpy,
)
from tcs.geometry.visibility import (
    emitter_corners,
    fibonacci_directions,
    prepare_visibility,
    visibility_row_compiled,
    visibility_row_numpy,
)
from tests.geometry import ray_scenes

NEEDS_NUMBA = pytest.mark.skipif(
    not accel.numba_available(), reason=f"Numba is not available: {accel.fallback_reason()}"
)
SCENES = ray_scenes.all_scenes()
PRUNE_SCENES = ray_scenes.prune_scenes()
TOOL_DIR = Path(__file__).resolve().parents[2]


def _reference_keys(
    scene_surfs: tuple[Surface, ...], p: np.ndarray, d: np.ndarray, i: int
) -> np.ndarray:
    """Smallest key of every ray, as ``cast`` forms it."""
    scene = build_scene(scene_surfs)
    t, back = hit_distances(scene, p, d)
    if i >= 0 and not bool(scene.self_hit[i]):
        t[:, i] = np.inf
    out: np.ndarray = np.min(t + np.where(back, scene.t_min, 0.0), axis=1)
    return out


@NEEDS_NUMBA
@pytest.mark.parametrize(("name", "surfs"), SCENES, ids=[n for n, _ in SCENES])
def test_first_hit_equals_cast_per_ray(name: str, surfs: tuple[Surface, ...]) -> None:
    """For every ray: same struck surface, same side and the same key as cast."""
    scene = build_scene(surfs)
    packed = pack_scene(scene)
    every = np.arange(len(surfs), dtype=np.int64)
    for i in range(-1, len(surfs)):
        if i < 0:
            p, d = ray_scenes.free_rays(surfs, 4000, 5)
        else:
            p, d = ray_scenes.emitter_rays(surfs, i, 4000, 5)
        hit, front = cast(scene, p, d, i)
        k_hit, k_front, k_key = kernels.cast_rays(packed, p, d, every, i, None)
        assert np.array_equal(hit, k_hit), (name, i)
        assert np.array_equal(front, k_front), (name, i)
        assert np.array_equal(_reference_keys(surfs, p, d, i), k_key), (name, i)
        prior = np.random.default_rng(i + 2).integers(0, 50, len(surfs))
        o_hit, o_front, _ = kernels.cast_rays(packed, p, d, every, i, prior)
        assert np.array_equal(hit, o_hit) and np.array_equal(front, o_front), (name, i)


@NEEDS_NUMBA
def test_ties_do_not_depend_on_the_test_order() -> None:
    """Coincident faces (equal keys) give cast's lower index in every test order."""
    surfs = ray_scenes.back_to_back()
    twin = (*surfs, Surface("mid_up_twin", surfs[2].shape))
    scene = build_scene(twin)
    packed = pack_scene(scene)
    every = np.arange(len(twin), dtype=np.int64)
    p, d = ray_scenes.free_rays(twin, 4000, 3)
    hit, front = cast(scene, p, d, -1)
    assert np.any(hit == 2)
    for prior in (np.zeros(len(twin), dtype=np.int64), np.arange(len(twin))[::-1].copy()):
        k_hit, k_front, _ = kernels.cast_rays(packed, p, d, every, -1, prior)
        assert np.array_equal(hit, k_hit) and np.array_equal(front, k_front)


@NEEDS_NUMBA
def test_first_hit_on_edges_and_in_planes() -> None:
    """Rays in a tile plane, on shared edges and on a hole rim give cast's results."""
    surfs, p, d = ray_scenes.edge_rays()
    scene = build_scene(surfs)
    packed = pack_scene(scene)
    every = np.arange(len(surfs), dtype=np.int64)
    hit, front = cast(scene, p, d, -1)
    k_hit, k_front, k_key = kernels.cast_rays(packed, p, d, every, -1, None)
    assert np.array_equal(hit, k_hit) and np.array_equal(front, k_front)
    assert np.array_equal(_reference_keys(surfs, p, d, -1), k_key)
    assert np.any(hit < 0) and np.any(hit >= 0)


@NEEDS_NUMBA
@pytest.mark.parametrize(("name", "surfs"), SCENES, ids=[n for n, _ in SCENES])
def test_production_tallies_equal_cast(name: str, surfs: tuple[Surface, ...]) -> None:
    """Built directions equal cosine_directions bit for bit; tallies over the candidate
    lists equal the tallies of cast over all surfaces."""
    scene = build_scene(surfs)
    packed = pack_scene(scene)
    cands = candidate_lists(surfs)
    n_s = len(surfs)
    for i in range(n_s):
        p, normals, uniforms = ray_scenes.diffuse_rays(surfs, i, 4000, 9)
        d = cosine_directions(normals, uniforms)
        assert np.array_equal(kernels.built_directions(packed, normals, uniforms), d), (name, i)
        hit, front = cast(scene, p, d, i)
        counts = np.zeros(n_s + 1, dtype=np.int64)
        backs = np.zeros(n_s, dtype=np.int64)
        kernels.run_trace_rays(packed, p, normals, uniforms, cands[i], i, counts, backs)
        expect = np.bincount(np.where(front, hit, n_s)[(hit < 0) | front], minlength=n_s + 1)
        assert np.array_equal(counts, expect), (name, i)
        assert np.array_equal(backs, np.bincount(hit[(hit >= 0) & ~front], minlength=n_s))
        assert set(hit[hit >= 0].tolist()) <= set(cands[i].tolist()), (name, i)


@NEEDS_NUMBA
@pytest.mark.parametrize(("name", "surfs"), SCENES, ids=[n for n, _ in SCENES])
def test_any_hit_equals_cast_escapes(name: str, surfs: tuple[Surface, ...]) -> None:
    """The visibility kernel's escapes equal those of cast, with all surfaces and with
    the candidate lists (rays above the start surface's horizon)."""
    scene = build_scene(surfs)
    packed = pack_scene(scene)
    cands = candidate_lists(surfs)
    every = np.arange(len(surfs), dtype=np.int64)
    g = np.random.default_rng(3).normal(size=(150, 3))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    for i in range(len(surfs)):
        p, normals, _ = ray_scenes.diffuse_rays(surfs, i, 80, 7)
        esc = kernels.cast_any(packed, p, g, every, i, kernels.NO_CORNERS)
        hit, _ = cast(scene, np.repeat(p, g.shape[0], axis=0), np.tile(g, (p.shape[0], 1)), i)
        assert np.array_equal(esc, (hit < 0).reshape(esc.shape)), (name, i)
        up = (normals @ g.T) > 0.0
        esc_c = kernels.cast_any(packed, p, g, cands[i], i, kernels.NO_CORNERS)
        assert np.array_equal(esc_c[up], esc[up]), (name, i)


@NEEDS_NUMBA
@pytest.mark.parametrize(("name", "surfs"), PRUNE_SCENES, ids=[n for n, _ in PRUNE_SCENES])
def test_pruned_escapes_equal_unpruned_escapes(name: str, surfs: tuple[Surface, ...]) -> None:
    """Per ray, the visibility kernel gives the same escapes with and without pruning,
    over all surfaces and over the candidate lists, in every direction (also below the
    horizon and on the threshold directions)."""
    packed = pack_scene(build_scene(surfs))
    cands = candidate_lists(surfs)
    every = np.arange(len(surfs), dtype=np.int64)
    dirs = np.concatenate([fibonacci_directions(400), ray_scenes.threshold_directions()])
    for i, surf in enumerate(surfs):
        pts = visibility_points(surf, 2).points
        corners = emitter_corners(surf)
        for cand in (every, cands[i]):
            plain = kernels.cast_any(packed, pts, dirs, cand, i, kernels.NO_CORNERS)
            pruned = kernels.cast_any(packed, pts, dirs, cand, i, corners)
            assert np.array_equal(plain, pruned), (name, i)


@NEEDS_NUMBA
def test_pruning_decides_cells() -> None:
    """The pruning is used: in the closed box whole directions of the inner plate and
    disc are decided blocked; a plate facing away from the only other plate is left with
    no target in some directions; a cylinder gets no corners."""

    def stats(surfs: tuple[Surface, ...], i: int) -> np.ndarray:
        packed = pack_scene(build_scene(surfs))
        dirs = fibonacci_directions(300)
        tally = np.zeros(300, dtype=np.int64)
        pts = visibility_points(surfs[i], 1).points
        up = np.ones(300, dtype=np.bool_)
        cand = candidate_lists(surfs)[i]
        out: np.ndarray = kernels.run_visibility_facet(
            packed, pts, dirs, up, cand, i, emitter_corners(surfs[i]), tally
        )
        return out

    box = ray_scenes.closed_box()
    assert stats(box, 6)[2] > 0 and stats(box, 7)[2] > 0
    lone = (*ray_scenes.back_to_back()[:1], ray_scenes.back_to_back()[3])
    assert stats(lone, 1)[3] > 0
    assert emitter_corners(ray_scenes.cylinders()[0]).shape == (0, 3)


def test_candidate_lists() -> None:
    """Ascending; a flat surface drops itself and the surfaces behind it; a bore keeps
    itself and a barrel drops itself."""
    surfs = ray_scenes.cylinders()
    cands = candidate_lists(surfs)
    for c in cands:
        assert np.all(np.diff(c) > 0)
    assert 0 in cands[0].tolist() and 3 not in cands[3].tolist()
    assert len(cands[3]) == len(surfs) - 1
    assert 1 not in cands[1].tolist() and 4 not in cands[1].tolist()
    lo, hi = cands[1].tolist(), cands[2].tolist()
    assert 2 in lo and 1 in hi


@NEEDS_NUMBA
def test_far_scenes_within_bounds() -> None:
    """Scenes moved 5 m from the origin: compiled and numpy rows differ by at most 5 rays
    per geometry and by at most one point per visibility cell."""
    for name, surfs in SCENES[:5]:
        far = ray_scenes.moved(surfs, 0.0, (3.0, 4.0, 0.0))
        plan = prepare_trace(far, TraceSettings(rays_per_surface=6000, seed=4))
        moved_rays = 0
        for i in range(len(far)):
            a, b = trace_row_numpy(plan, i), trace_row_compiled(plan, i)
            moved_rays += int(np.abs(a.counts - b.counts).sum() + np.abs(a.backs - b.backs).sum())
        assert moved_rays <= 2 * 5, name
        vplan = prepare_visibility(far, 300, 36)
        for i in range(len(far)):
            va, vb = visibility_row_numpy(vplan, i), visibility_row_compiled(vplan, i)
            assert int(np.max(np.abs(va.tally - vb.tally))) <= 1, (name, i)


@NEEDS_NUMBA
def test_throughput_guard() -> None:
    """The compiled view-factor kernel casts at least 1 million rays per second on one
    thread (fixed small scene, after warm-up, best of three)."""
    assert warm_up()
    surfs = ray_scenes.box_with_parts()
    packed = pack_scene(build_scene(surfs))
    cands = candidate_lists(surfs)
    n = 400_000
    p, normals, uniforms = ray_scenes.diffuse_rays(surfs, 0, n, 1)
    best = np.inf
    for _ in range(3):
        counts = np.zeros(len(surfs) + 1, dtype=np.int64)
        backs = np.zeros(len(surfs), dtype=np.int64)
        start = time.perf_counter()
        kernels.run_trace_rays(packed, p, normals, uniforms, cands[0], 0, counts, backs)
        best = min(best, time.perf_counter() - start)
    assert n / best >= 1e6, f"{n / best:.3g} rays per second"


def test_import_does_not_load_numba(tmp_path: Path) -> None:
    """Importing the trace and the map modules imports neither Numba nor the kernels."""
    code = (
        "import sys\n"
        "import tcs.geometry.trace, tcs.geometry.visibility, tcs.geometry.cache\n"
        "assert 'numba' not in sys.modules\n"
        "assert 'tcs.geometry.kernels' not in sys.modules\n"
    )
    script = tmp_path / "probe.py"
    script.write_text(code, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={"PYTHONPATH": str(TOOL_DIR), "PATH": ""},
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr


def test_warm_up_without_numba(kernel: str) -> None:
    """warm_up reports whether it compiled: False under the numpy kernel set."""
    assert warm_up() == (kernel == "compiled")
