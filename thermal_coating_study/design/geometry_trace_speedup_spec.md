# Geometry trace speed-up: specification

Status: draft for review. No code is changed by this document.
Date: 2026-12-01.
Scope: `thermal_coating_study/tcs/geometry/` and the commands that call it.
Companion: `thermal_sim_redesign_spec.md` (the solves, the inputs and the outputs).

This document is written so that a later change can be made from it. Step 1 is the work
to do now. Steps 2 to 4 are later options with the facts known today; each needs a
decision after the step before it has been measured.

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
and `worksite` have the same near surfaces and share one result in memory (code,
estimate of the count).

| Part | Function | Work per geometry |
|---|---|---|
| View factors | `trace()` in `tcs/geometry/trace.py` | Each of the 38 emitting surfaces casts 800,000 random rays: about 30 million rays, each tested against all 40 surfaces. |
| Visibility map | `compute_visibility()` in `tcs/geometry/visibility.py` | Each of the 40 surfaces casts one ray from each of 576 points in each direction above its horizon (about 4000 of 8000): about 92 million rays. No random numbers. |

- Both loop over the surfaces; inside the loop the rays go to `cast()`
  (`tcs/geometry/raycast.py`) in chunks of `chunk_rays` = 8192 (code).
- `cast()` is vectorised numpy in 64-bit floats with temporary arrays of shape
  (rays, surfaces): about 1 kB per ray and surface column, about 330 MB per chunk at
  S = 40 (code, docstring of `TraceSettings`).
- Random numbers: one generator per emitting surface, seeded with the run seed and a
  hash of the surface id (`np.random.default_rng([seed, surface_seed_word(id)])`). The
  rays of a surface do not depend on any other surface, on the order of the surfaces, or
  on the chunk size (code).
- The row of a surface in the view-factor counts, and the block of a surface in the
  visibility map, depend only on that surface's rays and on the whole scene. The rows
  are independent of each other (code).
- Split of the time: 550 s at 576 visibility points and 270 s at 144 points (README)
  give about 370 s for the visibility map and about 180 s for the view factors
  (estimate from a linear fit).

Parallelism today (code):

- The trace runs in the main process, one surface after the other. `check` does not read
  `--workers`.
- In `run`, the process pool (`Executor` in `tcs/cases/work.py`) starts after `check`
  has finished. It runs the solves and draws the charts. `--workers` has no effect on
  the trace.
- The thread counts of the numerical libraries are set to 1 only when that pool starts.
  During the trace the main process can use a multi-threaded matrix library on small
  products, which can cost time on a laptop (estimate).

Cache (code): one file `.cache/geometry_<key>.npz` per placed geometry. The key is a
hash of every surface of the geometry, the trace settings and `TRACE_VERSION`. A move of
one part changes the key of every geometry that contains the part, and each is traced
again in full.

## 3. Step 0: measure

The owner's full run took 1349 s with 16 workers and nothing cached. `run.json` records
only the total. Before any change, measure on the owner's laptop:

1. The trace alone, one thread:
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python thermal_coating_study/thermal.py check thermal_coating_study/graphs/baseline.json --no-cache`
2. The trace alone, default threads: the same command without the three variables.
3. The solves alone, with the cache filled:
   `uv run python thermal_coating_study/thermal.py run thermal_coating_study/graphs/baseline.json --workers 8`

In PowerShell the variables are set with `$env:NAME = "1"` before the command.

Record the three wall times, the processor model and the number of physical cores in the
README table "Run times". Add the seconds of each phase (trace, solve, report) to
`run.json` and to the terminal output; the redesign specification asks for the same
field.

## 4. Step 1: a process pool over surfaces (the work to do now)

### 4.1 Requirement

The result of a trace with N workers is bit-identical to the result with 1 worker: every
array of `TraceResult` and `VisibilityMap` is equal with `numpy.array_equal`. The cache
key and `TRACE_VERSION` do not change. A cache file written by one is valid for the
other.

This is possible because of the independence of the rows (section 2). No accuracy
setting changes.

### 4.2 Design

1. Split each loop body into a function of one surface index:
   - `trace_row(scene, surfaces, settings, i)` returns the count row and the back-hit
     row of surface `i` (the body of the loop in `trace()`).
   - `visibility_row(scene, surfaces, dirs, refine, chunk_rays, i)` returns the facet
     normals, facet shares, visibility block and points used of surface `i` (the body of
     the loop in `compute_visibility()`).
   The serial path calls the same two functions in index order. The code that follows
   the loops (the closure of the view factors, the concatenation of the map) does not
   change.
2. Collect before computing. `check` first places every pose of every environment and
   finds the geometries that are neither in memory nor in the cache (today
   `_check_env` and `_geometry` in `tcs/check_cmd.py` do this one geometry at a time).
   Then it computes all missing geometries with one pool, then continues as today.
3. Tasks. One task is (geometry key, part, surface index), where part is view factors or
   visibility. For three geometries that is about 3 x (38 + 40) = 234 tasks. Send the
   visibility tasks first; they are longer.
4. Workers. A `ProcessPoolExecutor` with the `spawn` start method, as in
   `tcs/cases/work.py`. The initializer receives the surfaces of every missing geometry
   once and builds each scene once per worker. A task carries only its key, part and
   index. Functions are module-level and arguments are frozen dataclasses of tuples
   and arrays, so the pool works on Windows.
5. Assembly. The main process stores each result at its surface index. The result does
   not depend on the order in which tasks finish.
6. Threads. Set the thread variables of the numerical libraries to 1 before the pool
   starts (`THREAD_VARIABLES` of `tcs/cases/work.py`), unless the user has set them.
7. `--workers`. It applies to the trace in `check`, `run`, `heatflow` and `diff`.
   `--workers 1` runs in the main process without a pool, as today.
8. One pool for a `run`. If it is simple, the trace and the solves share one pool;
   otherwise the trace pool closes before the solve pool starts. The requirement of
   4.1 holds in both cases.

### 4.3 Memory

Each worker holds one chunk of work arrays (about 330 MB at `chunk_rays` 8192 and
S = 40) and the ray starts and directions of one surface (about 40 MB to 200 MB;
estimate). Sixteen workers need about 6 GB to 8 GB (estimate). `chunk_rays` is a key of
the solver configuration (redesign specification, section 4.4); a smaller value lowers
the memory and does not change the result. The README states the memory per worker.

### 4.4 Tests

- A small geometry (a few rectangles, one disc, one hole): `trace()` and
  `compute_visibility()` with 1 worker and with 2 or more workers return equal arrays
  (`numpy.array_equal`), in the fast test set.
- The serial result is equal to the result of the code before the change for the same
  geometry and seed (compare with arrays written by the old code in the same test run,
  not with stored numbers).
- A cache file written with 1 worker loads in a run with N workers with the same key.
- The existing tests of determinism and of independence from `chunk_rays` pass unchanged
  (`tests/geometry/test_trace.py`, `tests/geometry/test_visibility.py`).
- The gates of the folder pass.

### 4.5 Acceptance

- The requirement of 4.1 is shown by the tests of 4.4.
- The measurements of step 0 are repeated with 1, 4, 8 and 16 workers and written to
  the README.
- Expected gain: 4 to 7 times on 8 physical cores (estimate). It is not a requirement;
  the trace is limited by memory traffic, and a laptop with performance and efficiency
  cores, shared memory and thermal limits can give less. If the gain is below 2 times,
  record the measurements and stop for a decision before step 2.

### 4.6 Risks

- Memory per worker (4.3) on a laptop with 16 logical processors.
- Start of a `spawn` worker imports numpy and scipy: about a second each (estimate).
- Logical processors are not cores: 16 logical processors are about 8 physical cores.

## 5. Later steps (not part of the change to make now)

### 5.1 Step 2: incremental trace for a placement change

Idea: an emitter that did not move draws the same rays as before (its seed depends only
on its id). Only the rays that pass near the moved surfaces, at their old or new place,
can have a different result.

1. Keep the integer counts of the previous geometry (they are recovered exactly:
   counts = raw x rays, visibility x points used).
2. Mark the rays whose path crosses a bounding volume of a moved surface, old or new.
   Holes that refer to a moved surface count as moved.
3. Cast only the marked rays against the old scene and against the new scene.
   New counts = old counts - old result + new result.
4. Compute the rows of the moved surfaces in full.

With a conservative mark the result is bit-identical to a full trace, and a test can
show it. Gain: 3 to 20 times for one change, depending on how many rays pass near the
moved part (estimate). Size: about 300 lines; the cache needs a lookup of the previous
geometry.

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
2. One pool or two for a `run` (4.2 item 8).
3. Default of `--workers` for the trace: the number of logical processors (as for the
   solves today) or the number of physical cores.
4. Search at low accuracy. Agents could search placements with fewer visibility points
   and confirm the candidates at full accuracy. The owner has asked for full accuracy
   only; this is listed for completeness.
