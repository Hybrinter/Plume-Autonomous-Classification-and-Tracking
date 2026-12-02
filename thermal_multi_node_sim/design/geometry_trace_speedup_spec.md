# Geometry trace speed-up: specification

Status: draft for review, revision 2 (review comments of 2026-12-01 worked in). No code is
changed by this document.
Date: 2026-12-01.
Scope: `thermal_multi_node_sim/tcs/geometry/` and the commands that call it.
Companion: `thermal_sim_redesign_spec.md` (the solves, the inputs and the outputs).

This document is written so that a later change can be made from it. Step 1 is the work
to do now. Steps 2 to 4 are later options with the facts known today; the owner decides
on them after step 1 has been measured on the owner's machine.

Sources: statements marked (code) were read in the code. Statements marked (README)
are measurements recorded in `README.md`. Statements marked (estimate) are not
measured. Nothing in this document was run.

## 1. Why

Agents will change the placement of parts. Every change of a surface, a pose or a
geometry setting needs a new trace. The solves reuse a cached trace, so after the
redesign of the solves the trace is the cost of a placement change: about 550 s for the
three environments on a 4-core machine (README).

## 2. What the trace does today

One placed geometry is the payload in one pose in one environment. The baseline has 38
payload surfaces (36 rectangles, 2 discs); an environment adds 2 receive-only
rectangles: S = 40 (code). A full `check` computes about 3 placed geometries: `transfer`
and `worksite` have the same near surfaces and the same cache key, and share one result
in memory (code, estimate of the count).

| Part | Function | Work per geometry |
|---|---|---|
| View factors | `trace()` in `tcs/geometry/trace.py` | Each of the 38 emitting surfaces casts 800,000 random rays: about 30 million rays, each tested against all 40 surfaces. |
| Visibility map | `compute_visibility()` in `tcs/geometry/visibility.py` | Each of the 40 surfaces casts one ray from each of 576 points in each direction above its horizon (about 4000 of 8000): about 92 million rays. No random numbers. |

- Both loop over the surfaces; inside the loop the rays go to `cast()`
  (`tcs/geometry/raycast.py`) in chunks of `chunk_rays` = 8192 (code).
- `cast()` is vectorised numpy in 64-bit floats with temporary arrays of shape
  (rays, surfaces). One such array is 8192 x 40 x 8 bytes = 2.6 MB; about a dozen are
  alive at a time, about 30 MB per chunk (estimate from the code). The docstring of
  `TraceSettings` says "about 1 kB per ray and surface column", which would be 330 MB;
  that figure is too high and is to be corrected with step 1.
- Random numbers: one generator per emitting surface, seeded with the run seed and a
  hash of the surface id (`np.random.default_rng([seed, surface_seed_word(id)])`). The
  rays of a surface do not depend on any other surface, on the order of the surfaces, or
  on the chunk size (code).
- The row of a surface in the view-factor counts and in the back-hit counts, and the
  block of a surface in the visibility map, depend only on that surface's rays and on
  the whole scene. The rows are independent of each other (code).
- Split of the time: 550 s at 576 visibility points and 270 s at 144 points (README)
  give about 370 s for the visibility map and about 180 s for the view factors
  (estimate from a linear fit).

Parallelism today (code):

- The trace runs in the main process, one surface after the other. `check` does not read
  `--workers`.
- In `run`, the process pool (`Executor` in `tcs/cases/work.py`) starts after `check`
  has finished. It runs the solves and draws the charts. `--workers` has no effect on
  the trace.
- `diff` runs its check with one worker and ignores `--workers`
  (`tcs/resolve/diff_cmd.py`).
- The thread counts of the numerical libraries are set to 1 only when the solve pool
  starts, and only in the environment its workers inherit. numpy is already imported in
  the main process by then, so the trace in the main process is not affected and can use
  a multi-threaded matrix library on small products, which can cost time on a laptop
  (estimate).

Cache (code): one file `.cache/geometry_<key>.npz` per placed geometry. The key is a
hash of every surface of the geometry, the ray count, the seed, the visibility settings
and `TRACE_VERSION`. `chunk_rays` and `max_back_hit` are not in the key. A move of one
part changes the key of every geometry that contains the part, and each is traced again
in full.

## 3. Step 0: measure

The owner's full run took 1349 s with 16 workers and nothing cached. `run.json` records
only the total. Before any change, measure on the owner's laptop:

1. The trace alone, one thread:
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python thermal_multi_node_sim/thermal.py check thermal_multi_node_sim/graphs/baseline.json --no-cache`
2. The trace alone, default threads: the same command without the three variables.
3. The solves alone, with the cache filled:
   `uv run python thermal_multi_node_sim/thermal.py run thermal_multi_node_sim/graphs/baseline.json --workers 8`

In PowerShell the variables are set with `$env:NAME = "1"` before the command.

Record the three wall times, the largest memory of the process during the trace, the
processor model and the number of physical cores in the README table "Run times". Add
the seconds of each phase (trace, solve, report) to `run.json` and to the terminal
output; the redesign specification asks for the same field.

## 4. Step 1: a process pool over surfaces (the work to do now)

### 4.1 Requirement

The result of a trace with N workers is bit-identical to the result with 1 worker: every
array of `TraceResult` and `VisibilityMap` is equal with `numpy.array_equal`. The cache
key and `TRACE_VERSION` do not change. A cache file written by one is valid for the
other.

This is possible because of the independence of the rows (section 2). No accuracy
setting changes.

### 4.2 Design

1. Row functions. Split each loop body into a function of one surface index:
   - `trace_row(scene, surfaces, settings, i)` returns the count row and the back-hit
     row of surface `i` (the body of the loop in `trace()`).
   - `visibility_row(scene, surfaces, dirs, refine, chunk_rays, i)` returns the facet
     normals, facet shares, visibility block and points used of surface `i` (the body of
     the loop in `compute_visibility()`).
   `trace()` and `compute_visibility()` keep their signatures. They call the row
   functions in index order and assemble the rows; the code after the loops (the closure
   of the view factors, the concatenation of the map) does not change.
2. One pooled entry. A new function
   `compute_geometries(jobs, workers) -> list[GeometryResult]` in
   `tcs/geometry/cache.py`, where `jobs` is a sequence of (surfaces, settings).
   `workers == 1` computes each job with `compute_geometry()` in the main process, as
   today. `workers > 1` runs the rows of every job in one pool and assembles each job
   with the same assembly code. This is the only place that starts a trace pool;
   `trace()` and `compute_visibility()` take no `workers` argument.
3. Collect, deduplicate, compute. `check` first places every pose of every environment
   and computes the cache key of each geometry (today `_check_env` and `_geometry` in
   `tcs/check_cmd.py` do this one geometry at a time). It keeps one job per key that is
   neither in memory nor in the cache: `transfer` and `worksite` share a key and must
   give one job, not two. It calls `compute_geometries` once, stores the results in the
   memo and the cache, then continues as today.
4. Tasks. One task is (job index, part, surface index), where part is view factors or
   visibility. For three geometries that is about 3 x (38 + 40) = 234 tasks. Send the
   visibility tasks first; they are longer.
5. Workers. A `ProcessPoolExecutor` with the `spawn` start method, as in
   `tcs/cases/work.py`. The initializer receives the surfaces and settings of every job
   once and builds each scene once per worker. A task carries only its three indices.
   Functions are module-level and arguments are frozen dataclasses of tuples and
   arrays, so the pool works on Windows.
6. Assembly. The main process stores each result at its surface index. The result does
   not depend on the order in which tasks finish.
7. Threads. Set the thread variables of the numerical libraries (`THREAD_VARIABLES` of
   `tcs/cases/work.py`) with `setdefault` at the top of `thermal.py`, before numpy is
   imported. The variables are read when the library loads, so a later assignment
   changes only the workers that are spawned afterwards and not a `--workers 1` trace in
   the main process. With this, step 0 and step 1 behave the same at one worker, and
   spawned workers inherit the values.
8. Two pools in a `run`. The solve pool is initialized with the `EnvSetup` of every
   environment, and an `EnvSetup` holds the finished `GeometryResult`. The solve pool
   therefore cannot exist before the trace has finished. The trace pool closes, then
   the solve pool starts.
9. `--workers`. It applies to the trace in `check`, `run`, `heatflow` and `diff`. `diff`
   passes it on to its check (today it passes 1). `--workers 1` runs in the main process
   without a pool, as today.

### 4.3 Memory

Estimates from the code; step 0 and the acceptance measurements replace them.

- A trace-row task draws the starts and directions of all 800,000 rays of its surface
  before it casts: about 130 MB to 160 MB at the peak. A visibility-row task needs much
  less. The chunk work arrays add about 30 MB.
- A spawned worker with numpy and scipy loaded is about 80 MB to 100 MB.
- Sixteen workers: about 3 GB to 4 GB.
- `chunk_rays` is a key of `configs/geometry.json` (redesign specification, section 4.4).
  It does not change the result. The README states the measured memory per worker.

### 4.4 Tests

- A small geometry (a few rectangles, one disc, one hole):
  `compute_geometries(jobs, 1)` and `compute_geometries(jobs, 2)` return equal arrays
  (`numpy.array_equal` on every array of the trace and of the map), in the fast test
  set.
- Two jobs with the same key are computed once by `check` (count the jobs).
- The row functions in index order give the result of the code before the change for
  the same geometry and seed (compare with arrays produced by the old loop kept in the
  test, not with stored numbers).
- A cache file written with 1 worker loads in a run with N workers with the same key.
- The existing tests of determinism and of independence from `chunk_rays` pass unchanged
  (`tests/geometry/test_trace.py`, `tests/geometry/test_visibility.py`).
- The gates of the folder pass.

### 4.5 Acceptance

- The requirement of 4.1 is shown by the tests of 4.4.
- The measurements of step 0 are repeated with 1, 4, 8 and 16 workers and written to
  the README, with the memory per worker.
- Expected gain: 4 to 7 times on 8 physical cores (estimate). It is not a requirement;
  the trace is limited by memory traffic, and a laptop with performance and efficiency
  cores, shared memory and thermal limits can give less. If the gain is below 2 times,
  record the measurements and stop for a decision before step 2.

### 4.6 Risks

- Start of a `spawn` worker imports numpy and scipy: about a second each (estimate).
- Logical processors are not cores: 16 logical processors are about 8 physical cores.
- Memory traffic: all workers share the memory bandwidth of the laptop.

## 5. Later steps (not part of the change to make now)

### 5.1 Step 2: incremental trace for a placement change

Idea: an emitter that did not move draws the same rays as before (its seed depends only
on its id). Only the rays that pass near the moved surfaces, at their old or new place,
can have a different result.

1. Keep the integer counts of the previous geometry. They are recovered exactly:
   view-factor counts = raw x rays, back-hit counts = `back_hit_pairs` x rays,
   visibility tallies = visibility x points used. The back-hit counts are needed for
   rule G5 and are updated in the same way as the view-factor counts.
2. Mark the rays whose path crosses a bounding volume of a moved surface, old or new.
   Holes that refer to a moved surface count as moved.
3. Cast only the marked rays against the old scene and against the new scene.
   New counts = old counts - old result + new result.
4. Compute the rows of the moved surfaces in full.
5. Guard. The smallest accepted hit distance of a scene is
   `t_min = 1e-9 x the largest surface size` (`build_scene` in
   `tcs/geometry/raycast.py`). A change that alters the largest surface size changes
   `t_min` for every ray. In that case the incremental update is not valid and a full
   trace is run.

With a conservative mark and the guard the result is bit-identical to a full trace, and
a test can show it. Gain: 3 to 20 times for one change, depending on how many rays pass
near the moved part (estimate). Size: about 300 lines; the cache needs a lookup of the
previous geometry.

### 5.2 Step 3: a compiled kernel on the processor

A fused loop over the rays (Numba `@njit(parallel=True)`), without temporary arrays.
Gain: about 10 times per core over the numpy kernel (estimate). The result is not
bit-identical (different order of operations for a few rays at edges): `TRACE_VERSION`
changes, and the result needs a statistical comparison with the numpy kernel. A new
dependency.

### 5.3 Step 4: the graphics processor (RTX 3070 Ti, 8 GB)

Findings of the investigation of 2026-12-01:

- Double precision. NVIDIA's CUDA programming guide gives this class of processor a
  64-bit to 32-bit throughput ratio of 1 to 64. In 64-bit arithmetic its raw throughput
  is about that of an 8-core laptop processor (estimate). Confirm the ratio in the
  current guide before any work.
- Single precision is not a drop-in. The intersection tolerances are about 1e-9 m
  (`t_min`, the edge slack and the tie-break of coplanar faces in
  `tcs/geometry/raycast.py`). A 32-bit float resolves about 6e-8 m at 1 m. Touching
  surfaces and plates of zero thickness would give false hits and back hits (rule G5).
  This is an error of topology, not of sampling. Single precision needs new tolerances
  and a new validation.
- Options: CuPy in place of numpy for the present kernel, 3 to 8 times over the serial
  numpy trace (estimate), with chunks sized for 8 GB; a kernel written for the graphics
  processor in 64-bit, 2 to 5 times over step 3 (estimate). A ray-tracing library of the
  OptiX kind is single precision and built for triangles; it is not suited to 40
  analytic shapes.
- The random rays stay generated on the processor with the present seeds, so the ray set
  does not change.

The graphics processor comes last because steps 1 and 2 need no new dependency and no
trade of accuracy, and they can be checked bit for bit.

### 5.4 Not recommended now

- Low-discrepancy (Sobol) rays: fewer rays for the same error, but only for the
  view-factor part (about one third of the time), and the ray count is not the largest
  error (README, "Numerical accuracy").
- Analytic view factors for unobstructed pairs: obstruction still needs rays, and the
  visibility map does not gain.

## 6. Open points

1. Target. What retrace time for one placement change is good enough? It decides
   whether steps 2 to 4 are needed.
2. Default of `--workers` for the trace: the number of logical processors (as for the
   solves today) or the number of physical cores.
3. Search at low accuracy. Agents could search placements with fewer visibility points
   and confirm the candidates at full accuracy. The owner has asked for full accuracy
   only; this is listed for completeness.
