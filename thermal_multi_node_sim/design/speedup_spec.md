# Speed-up of the trace, the solves and the run: specification

Status: draft for review, revision 3. It replaces revision 2, which was the file
`geometry_trace_speedup_spec.md` and covered the geometry trace only. No code is changed
by this document.
Date: 2026-12-02.
Scope: `thermal_multi_node_sim/` (the tool `thermal.py`, package `tcs/`).
Companion: `thermal_sim_redesign_spec.md` (the solves, the inputs and the outputs).

This document is written so that an implementation plan can be made from it. It gives six
steps in the order to make them. Each step has its requirement, its design, its tests and
its acceptance. The names of new modules and functions are proposals; the plan can change
them. The requirements and the acceptance values are not proposals.

Sources. Statements marked (measured) were measured on 2026-12-01 and 2026-12-02 on a
Ryzen 9 3900X (12 cores, 24 logical processors, 31 GB, Linux, Python 3.14, numpy 2.4,
scipy 1.17) with prototypes outside the repository. Timings have a spread of about 20
percent. Statements marked (code) were read in the code. Statements marked (estimate) are
not measured. No measurement exists on Windows or on a laptop.

## 1. Purpose and target

One agent changes the design, mostly the placement of parts, and runs the tool after each
change. It can also run many cases. Every second of a run is paid at each change.

Target: one placement change (a surface moved, resized, added or removed, or a pose
changed), from the saved graph to the margins on the terminal, in less than 60 s at full
accuracy, on the Linux desktop and on a Windows laptop. With all six steps the expected
time on the desktop is about 10 s (estimate from measured parts, section 3).

## 2. Decisions of the owner

1. Machines: the Linux desktop and a Windows laptop. No code for a graphics processor.
2. Full accuracy only. There is no search mode at lower settings.
3. The estimators stay: the same ray counts, random numbers, sample points, directions,
   integrator, settings and convergence rule. A step can remove work that cannot change a
   result. It cannot change what is computed.
4. Numba is allowed as a dependency. numpy stays as the fallback when Numba cannot be
   imported.
5. A result can differ from the result of today when the difference is bounded and shown
   by a test. The bounds are in each step.
6. All six steps are to be made. Step 6 is kept only if it passes its gate (section 9.4).

## 3. Measured cost of today and the plan

Cold `run` of the baseline (graph `baseline`, 19 cases, 12 workers) (measured): 395 s =
trace 370 s + solve 19 s + report 6 s. With the geometry cache filled, a `run` that
changes nothing takes 31 s to 36 s. One core solves the 19 cases in 50 s.

Where the time goes (measured):

| Part | Seconds | Cause |
|---|---|---|
| Visibility map | 288 of 423 (one core) | 90 million rays per geometry, each tested against all 40 surfaces in numpy arrays |
| View factors | 130 of 423 (one core) | 30.4 million rays per geometry, the same kernel |
| Hot bounds | 3.5 to 6.2 each | 33 incident-load evaluations per bound (11 betas x 3 flux sets); the steady solves take 3 to 9 ms |
| Orbits and transients | 33 (one core) | about 185 microseconds of Python and numpy call cost per time step; the matrix is 17 x 17 |
| Charts | 6 | 14 charts, one after the other |
| Resolve | 2.6 | `prepare_view` runs 8 times where 4 are needed |

The baseline has 3 different placed geometries (`transfer` and `worksite` share a cache
key), each with 40 surfaces (38 rectangles, 2 discs, no cylinder, 5 holes). A change of
one payload surface gives 3 new keys and a full trace of each (code).

The steps and the expected time of one placement change on the desktop, one run at a
time, with `--no-charts` from step 3 on (estimate, added from measured parts; no
integrated build was run):

| Step | Change | Seconds to margins | Core-seconds |
|---|---|---|---|
| 0 | Today | 395 | 460 |
| 1 | Compiled trace kernels on a thread pool | 34 | 125 |
| 2 | Safe run folders, limits on workers and threads | 34 | 125 |
| 3 | Margins on the terminal, `--no-charts` | 28 | 119 |
| 4 | Incident loads once per view and beta | 23 | 90 |
| 5 | Compiled time-step kernel, solve in the main process | 11 | 40 |
| 6 | Exact pruning of the visibility map | 10 | 32 |

The target of 60 s is met after step 1. Laptop (estimate, no measurement): 45 s to 60 s
after step 1, about 15 s after step 6.

## 4. Step 1: compiled trace kernels

### 4.1 Requirement

1. The trace of a geometry computes the same estimators as today: the same rays (the same
   generator per surface, the same numbers in the same order), the same sample points and
   directions, the same hit rules.
2. On the three baseline geometries the compiled kernels give the same integer counts as
   the numpy kernel: view-factor counts, back-hit counts and visibility tallies. Measured
   with the prototype: no difference in any of them. Accepted: at most 5 rays that differ
   per geometry, and no visibility cell that differs by more than one point.
3. The result does not depend on the number of threads (`numpy.array_equal` for 1 and N).
4. Without Numba the tool computes the trace with the numpy kernel of today and prints
   one warning line.

### 4.2 Design

1. Row functions. The work of one surface is a function of the scene and the surface
   index. `trace_row` gives the count row and the back-hit row of an emitting surface.
   `visibility_row` gives the facet normals, facet shares, visibility block and points
   used of a surface. Each has two implementations with the same signature: the numpy one
   (the loop bodies of `trace()` and `compute_visibility()` of today, unchanged) and the
   compiled one. Rows do not depend on each other (code), so the order in which they are
   computed does not change the result.
2. Packed scene. One function builds, from `Scene`, a few contiguous float64 and int64
   arrays for the kernels: per surface the kind, the anchor, the edges or axis, the unit
   normal and the dot products that today's kernel computes per call; the holes grouped by
   owner (start index per surface); `t_min`.
3. Candidate lists. For each flat emitter, the surfaces that have a point in front of the
   emitter plane, with a slack of 1e-9 times the largest surface size. The other surfaces
   cannot be hit and are not tested (measured: 22 of 39 surfaces remain; the numpy
   prototype of this cull was bit-identical). A cylinder emitter takes every surface, and
   itself when its side is IN. Lists are in ascending surface index.
4. View-factor kernel. numpy draws the uniform numbers exactly as today (`sample_starts`,
   then `rng.random((n, 2))`, from `default_rng([seed, surface_seed_word(id)])`). The
   kernel builds each direction, tests the candidates and tallies. It makes no
   (rays x surfaces) array. First hit, as in `cast()`: the hit distance must be above
   `t_min`; a back-side hit takes `t_min` more before the comparison; the candidates are
   tested in ascending index and a later one replaces the best only when it is strictly
   nearer. This gives the tie rule of `numpy.argmin`. The edge slack (1e-12), the disc
   test, the cylinder roots and the strict hole test are those of `raycast.py`.
5. Visibility kernel. One call per facet: the sample points of the facet, the map
   directions and the horizon mask of the facet. The mask is computed in numpy as today
   (`facet_normals @ dirs.T > 0`) and passed in; the kernel does not compute it again.
   The kernel loops over directions and points, stops at the first surface that is hit
   (any hit, front or back) and counts the escapes as integers. It makes no ray array and
   no `bincount`. The order of the candidates is free here, because any hit ends the test.
   The visibility is `tally / max(points used, 1)` as today.
6. Cylinders. The kernels cover cylinder targets and cylinder emitters with the formulas
   of `_cyl_hits`, the self hit of a side-IN cylinder included, and the 12 facets of a
   cylinder in the visibility map. The prototypes did not cover cylinders; this part is
   new work and the baseline does not exercise it.
7. Thread pool. One `ThreadPoolExecutor` runs the rows of all geometries of a command.
   A task is (geometry, part, surface index). Tasks with the most candidates go first.
   The main thread stores each row at its index. The kernels release the interpreter lock
   (`nogil=True`); the random draws in numpy release it too.
8. Collect, deduplicate, compute. `check` first places every pose of every environment and
   computes each cache key. It keeps one job per key that is neither in memory nor in the
   cache (`transfer` and `worksite` give one job). It computes all jobs in the one pool,
   stores the results, then continues as today.
9. Fallback. `import numba` is tried once, lazily. When it fails, the numpy row functions
   run in the main thread and the tool prints one line that names the cause and the
   expected time. `run.json` records the kernel (`compiled` or `numpy`).
10. Cache. `TRACE_VERSION` goes from 2 to 3. The kernel is not part of the key: the two
    kernels are held equal by the tests of 4.4. A full trace now costs seconds, so the old
    cache files have no value.
11. `--workers`. It gives the number of trace threads in `check`, `run`, `heatflow` and
    `diff` (`diff` passes it on to its check; today it passes 1). The default is in
    section 5.
12. Thread variables. `thermal.py` sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and
    `MKL_NUM_THREADS` to 1 with `setdefault` before numpy is imported. Six OpenBLAS
    threads gave no gain and three times the processor time (measured).
13. Numba files. `NUMBA_CACHE_DIR` is set with `setdefault` to `.cache/numba` of the tool
    folder before Numba is imported. The first use compiles for 2 s to 5 s; later
    processes load in about 0.1 s (measured).
14. Dependency. numba 0.68.1 runs on Python 3.14 here, and a `cp314 win_amd64` wheel
    exists (measured). The plan says where the dependency is declared.

### 4.3 Rules for the kernel code

These rules come from measurements. A kernel that breaks one is correct but slow.

1. `@njit(cache=True, nogil=True)`. No `parallel=True` and no `prange`: the threads come
   from the pool. A parallel kernel entered from two Python threads stops the process on
   the `workqueue` threading layer of Numba, which an install without another layer uses.
2. No `fastmath`. The order of the floating-point operations is that of the source.
3. The hit test is written in the loop of each kernel. A shared helper function cost
   3,574 ns per ray with `inline="always"` and 4,442 ns with `inline="never"`, against
   151 ns for the test written in place (measured).
4. No array is allocated per ray. The geometry arrives in the packed arrays of 4.2 item 2.

### 4.4 Tests

1. Per-ray equality. For synthetic scenes, the compiled first-hit test and `cast()` give
   the same (hit, front) for every ray, and the any-hit test gives the same escapes. The
   scenes hold every shape kind, holes on emitters and on targets, a part set into a
   hole, two faces in one plane back to back, tiles that share an edge, a cylinder of
   each side, sizes from 1e-3 m to 30 m.
2. Row equality. On a small geometry, the compiled rows and the numpy rows give equal
   integer counts and tallies.
3. The numpy row functions in index order give the result of `trace()` and
   `compute_visibility()` before the change (arrays from the old loops kept in the test,
   not stored numbers).
4. Threads: 1 and 2 threads give `numpy.array_equal` results.
5. Deduplication: two jobs with one key are computed once (count the jobs).
6. Fallback: with the import of Numba blocked, `check` passes and prints the warning.
7. Throughput guard: the compiled view-factor kernel casts at least 1 million rays per
   second on one thread, on a fixed small scene. The test catches a helper function that
   is no longer written in place. Today's kernel casts about 1 million rays per second
   with 40 surfaces; the prototype about 5 million.
8. The existing tests of the trace and of the map pass with both kernels.
9. Known limit. On one synthetic scene moved 1000 m from the origin, 8 of 28,000
   visibility cells differed between the compiled and the numpy kernel (measured; read as
   rounding against `t_min`). Rule G4 warns beyond 5 m. The plan decides if a test fixes
   a bound for far scenes.

### 4.5 Acceptance

- Requirement 2 of 4.1 is shown on the three baseline geometries against the numpy rows.
- `margins.csv` of the baseline is equal to that of today, or every temperature is within
  0.01 K.
- Trace of the three baseline geometries with 6 threads: at most 8 s (measured with the
  prototype: 4.1 s to 4.2 s, 22 core-seconds, 546 MB peak; on one thread 6.8 s per
  geometry).
- The times with 1, 6, 12 and 24 threads, and the peak memory, are written to the README.

## 5. Step 2: safe run folders, limits on workers and threads

Step 1 makes runs short, so two runs at once become likely (one agent can start several).
Today two runs with the same graph name and case-file name collide: `clean_leftovers`
removes the temporary folder of the other run. A forced race gave exit code 0 and a run
folder with 3 of 14 charts (measured).

Design:

1. The temporary folder of a run has a name that no other run can have (process id and a
   random part).
2. `clean_leftovers` removes a leftover only when the process that made it is not alive.
   The test of this must be safe on Windows: `os.kill(pid, 0)` ends the process there and
   must not be used. A leftover whose owner cannot be tested is kept and reported.
3. Two runs of the same graph and case file both end complete; the run that swaps last is
   the one in the folder.
4. The cache write stays as it is (temporary file, then `os.replace`). On Windows the
   replace can fail with `PermissionError` when another process reads the file: retry for
   a short time, and take a final file that exists and loads as success. There is no lock:
   a second trace of one key costs seconds and gives the same result.
5. Default of `--workers`: the variable `TCS_WORKERS` when it is set, else half of the
   logical processors, at least 1 (an estimate of the physical cores; today the default
   is all logical processors, 24 on the desktop).

Tests: the forced race gives two complete runs, or one of them ends with a non-zero exit
code; no run ends with exit code 0 and an incomplete folder. A leftover of a dead process
is removed; one of a live process is kept.

Acceptance: the tests pass on Linux. The plan names what is to be checked by hand on
Windows (the replace under a reader, the liveness test).

## 6. Step 3: margins on the terminal, `--no-charts`

Today `run` prints 6 lines and no margin; the agent must read `margins.csv`. The 14 charts
take 6 s of every run (measured).

Design:

1. After the solves, `run` prints a block of at most 12 lines: per environment and regime
   the smallest hot margin and the smallest cold margin, each with its node and its case.
   The values are those of `margins.csv`. The block is printed and flushed before the
   heat-flow pages and the charts are written.
2. `run --no-charts` writes every table, state and finding and no chart. `run.json`
   records that the charts were not drawn. `plot` draws them later from the tables, as it
   does today.
3. `margins.csv` is not written early: the run folder is still swapped in as one unit.

Tests: every file of a run with `--no-charts` except the charts and `run.json` is
byte-identical to the same file of a run with charts. `plot` on that run gives the 14
charts. The printed margins are equal to the rows of `margins.csv`.

Acceptance: the report phase of the baseline with `--no-charts` takes less than 1 s.

## 7. Step 4: incident loads once per view and beta

A hot bound takes 3.5 s to 6.2 s; more than 95 percent of that is 33 calls of
`incident_loads`. The call goes to `face_fluxes`, which computes the albedo product over
the Earth cap (14,400 elements x time steps) for every flux set. That product depends on
the view and on beta only; the flux set gives three scale factors (code).

Design:

1. Unit loads. Split the incident loads into a unit part (per view, beta, steps per orbit
   and the `clear` flag: the unit direct solar, the unit albedo and the Earth view of
   every facet, already summed to surfaces) and a scale part (the solar flux, the albedo
   with its correction and the OLR of the flux set). `Assembler` caches the unit part in
   its LRU and applies the scale per flux set.
2. Memory. The (cap x time) array is computed in time chunks as today and is never
   stored. The peak memory of a run stays below 400 MB (today 308 MB). The prototype that
   stored the array reached 2.2 GB and is not to be copied.
3. Per view, computed once: the unit normals, the Earth view factors and the cap weight
   matrix. Per altitude, computed once: the Earth cap and its sub-points (`face_fluxes`
   calls the uncached `_earth_cap` today).
4. Resolve. In `build_resolved` the test `point is ref` is never true, because
   `reference_points` builds a new object; `prepare_view` and `exchange_for` therefore
   run twice for the reference point. `point == ref` does not correct this (`Frames`
   compares by identity). Reuse the view and the exchange of the first point by its index.
5. One `LoadView` per geometry, frame pair and region set in a process: the resolve and
   the `Assembler` of a main-process solve (step 5) share it.
6. Keep the order of the floating-point operations where it costs nothing, so that the
   bound results stay bit-identical. An order that changes is allowed within the bounds
   below.

Tests: the bound temperatures and loads of the baseline equal those of today, or differ by
at most 1e-10 K and 1e-12 relative (prototype: 5.7e-14 K). The incident loads of one view
and beta for two flux sets come from one unit part (count the products). The reference
loads of the resolved files do not change.

Acceptance: the 8 bound cases of the baseline take at most 4 s on one core (today 16.5 s
to 20 s; prototypes 2.1 s to 7 s). Resolve takes at most 2 s (today 2.6 s; prototype
1.65 s). Peak memory as in item 2.

## 8. Step 5: compiled time-step kernel, solve in the main process

Every time step converges in one Newton iteration and costs about 185 microseconds, nearly
all of it Python and numpy call cost. An orbit has 1,314 to 1,440 steps, set by the 1,440
flux samples (measured).

### 8.1 Design

1. Kernel. For a network without switches, `_integrate` passes the grid to a compiled
   kernel (`@njit(cache=True, nogil=True)`, the rules of 4.3). The kernel does what
   `_try_step` and `_newton` do for one step, for all steps of the grid: the choice of
   BDF2 or backward Euler and their coefficients, the start guess, the residual with the
   soft power limit, the convergence test (`residual_tol_w` plus the round-off allowance
   with the Jacobian diagonal), the update test (`step_tol_k`), the step limit
   (`max_step_k`) and the positivity limit.
2. One residual per converged step. Today a converged step evaluates the residual and the
   full Jacobian twice, and the second Jacobian is not used. The kernel evaluates the
   residual and the Jacobian diagonal for the convergence test, and the full Jacobian only
   when it must solve. The convergence decisions do not change.
3. Linear solve. LU with partial pivoting in the kernel, or `numpy.linalg.solve` inside
   Numba. The plan chooses; the bounds of 8.2 hold for both.
4. Return to Python. When a step does not converge in the iteration limit, or the matrix
   is singular, the kernel returns the index of that step. The Python `_advance` makes the
   step (with its splits and its least-squares fallback), and the kernel continues after
   it. The history (`temps_prev`, `h_prev`) is the same as if Python had made every step.
   A network with a switch uses the Python path for the whole grid.
5. The kernel is a pure function of its inputs, as the solvers are today. Without Numba
   the Python path runs, with the warning of step 1.
6. `link_flows` in `tcs/cases/energy.py` calls `cond_flows_c` once per time row (60,000
   calls and 0.67 s in the 72 h case, measured). Compute all rows of one switch state in
   one array expression.
7. Solve in the main process. After steps 4 and 5 the 19 cases take 3.1 s to 4.3 s on one
   core, and the process pool costs 1.4 s to start (measured). `run` solves in the main
   process when the case file has fewer than 40 cases (estimate; the plan measures the
   crossover and sets the number). Above that, and with `--workers` above 1, it uses the
   existing spawn pool without change. The results do not depend on which is used, as
   today.

### 8.2 Tests

1. Every case of the baseline: temperatures within 1e-11 K of the Python path (prototype:
   1.36e-12 K at most), and equal orbit counts, stop reasons, selected betas and finding
   lists.
2. The repeating orbit and the `until_settled` transient from the same start stay
   bit-identical to each other, since both use the same kernel.
3. Synthetic networks that the baseline does not have: a step that needs a split, a
   singular matrix, a switch, a soft power limit near its knee, a step ratio above
   `bdf2_max_step_ratio`. Each gives the result of the Python path within 1e-11 K, and the
   return to Python is taken where expected.
4. `link_flows`: equal arrays before and after, with and without switches.
5. The tests that compare a compiled result with stored Python numbers use 1e-11 K. The
   Python path keeps its bit-identity tests.

### 8.3 Acceptance

- The 19 cases of the baseline on one core: at most 6 s (today 50 s; prototype 3.1 s to
  4.3 s with step 4).
- The 72 h transient: at most 1 s (today 9.7 s; prototype 0.38 s).
- `margins.csv` of the baseline: every temperature within 0.01 K of today, steps 1 to 5
  together.

## 9. Step 6: exact pruning of the visibility map

### 9.1 Idea

For one direction, the hit distance on a flat target and its two in-plane coordinates are
affine functions of the start point. Over a flat emitter their extremes are at the four
corners of the emitter (for a disc: of its bounding square). Two tests per (direction,
target) follow:

- All miss: at the corners, the distance is never above `t_min`, or one coordinate is
  outside the target on the same side for all corners (for a disc target: the distance
  test only). No point of the emitter can hit the target in this direction; the target is
  skipped.
- All hit: the target is a rectangle without holes, and at all corners the distance is
  above `t_min` and both coordinates are inside. Every point is blocked; the cell is 0
  without a ray.

Both tests keep a margin of 1e-9 on every comparison, so a case within rounding of a
threshold is not pruned and goes to the ray test of step 1. The sample points, the
directions and the hit rule do not change. 70 to 79 percent of the cells of the baseline
are all clear or all blocked (measured).

### 9.2 Design

1. The pruning is a part of the compiled visibility kernel with a switch (on or off), so
   that a test can compare the two.
2. It applies to a flat emitter facet and a flat target. A cylinder emitter and a cylinder
   target go to the ray test without pruning. The all-hit test is not used for a target
   with holes or for a disc target.
3. After the pruning, the points test the remaining targets, starting with the target
   that blocked the point before.

### 9.3 Tests

- Pruning on and off give equal tallies (`numpy.array_equal`) on the three baseline
  geometries and on the synthetic scenes of 4.4 item 1, with a closed box and scenes
  scaled from 1e-3 to 30 added. Prototype: no cell of 518,000 differed on 21 synthetic
  scenes, and none on the baseline.
- A scene with a cylinder gives equal tallies (the pruning is not used there).

### 9.4 Gate

Step 6 is kept only when all three hold. Else it is removed and steps 1 to 5 stand.

1. No accuracy lost: the tests of 9.3 show equal tallies.
2. Size: at most about 100 lines in the kernel and its call, tests not counted. That is
   the size of step 3 (the prototype: about 60 lines).
3. Gain: the visibility part of a baseline geometry takes at most 60 percent of its time
   without pruning, at 1 thread and at 6 threads (prototype: 0.80 s to 0.36 s on 6 cores,
   4.5 s to 1.85 s on one; about 1.3 s and 8 core-seconds per placement change).

## 10. Acceptance of the whole

1. All tests of the steps and the gates of the folder pass.
2. A cold `run` of the baseline with `--no-charts` on the desktop: at most 20 s (expected
   about 10 s). The same on the Windows laptop: at most 60 s.
3. `margins.csv` of the baseline against that of today: every temperature within 0.01 K.
4. The README "Run times" holds the measured seconds of each phase on both machines, cold
   and with the cache filled, and the peak memory. `run.json` records the trace kernel,
   the solve kernel and whether the charts were drawn.
5. Documents to correct in the same change:
   - README "Run times" and "Known limits" (the trace is no longer the slow part);
   - `thermal_sim_redesign_spec.md` section 10: "a bound case milliseconds" (measured
     3.5 s to 6.2 s for a hot bound today) and note 14 on `--workers`;
   - `DESIGN.md`: "one repeating-orbit solve: 0.35 s" (measured 1.35 s to 3.5 s today);
   - `tcs/solve.py`: "second order at the 15 s orbit step" (the steps are about 3.9 s);
   - `TraceSettings`: "about 1 kB per ray and surface column" (the compiled kernel has no
     such arrays; `chunk_rays` then acts on the numpy kernel only).

## 11. Not part of this change

| Item | Reason |
|---|---|
| A process pool over surfaces (revision 2, step 1) | Measured 1.48 times at 6 workers. 4.0 times needs a smaller chunk and glibc allocator settings that Windows does not have. One thread of the compiled kernel is faster than six pool workers. |
| An incremental trace, a cache per row (revision 2, step 2) | About 300 lines and a hard exactness argument, to save 1 s to 2 s of a 4 s trace. |
| 32-bit floats | 1.4 times; it changes hits, and the tolerances are below the 32-bit resolution. |
| A graphics processor | Decision 1. |
| A reduced-accuracy search mode | Decision 2. |
| Anderson acceleration, a modified Newton method | Decision 3. |
| A result cache per case | A placement change alters every case. |
| A thread pool for the solves | Saves 1.8 s for 5 more core-seconds; needs locks on the `Assembler` caches; a fault in a kernel would end every case. |
| A lock on the geometry cache | Section 5, item 4. |
| Charts drawn in parallel | `--no-charts` removes them from the loop. |
| A process that stays loaded between runs | 1 s to 2 s; a life cycle to manage on Windows. |
| `diff` staleness for config and study changes; `heatflow --flux` solving all flux sets; `heatflow` reuse of a run | Correctness tickets, not speed. `heatflow` re-solves in about 1 s after step 5. |

## 12. Risks and unknowns

1. Windows and the laptop are not measured: the load time of the Numba cache with a virus
   scanner, the scaling on a processor with fast and slow cores, the start of a spawn
   pool, `os.replace` under a reader. The first run of steps 1 and 5 there decides if the
   laptop target holds.
2. Cylinders: no prototype and no baseline surface. Step 1 item 6 and its tests are the
   only evidence.
3. Equality of the two kernels is shown by test, not by proof: the compiled kernel uses
   the scalar `cos` and `sin` of the C library, numpy its own vector versions. A new
   processor, numpy or Numba version can change single rays. The bounds of 4.1 and the
   fixed seed keep this small; the cache of a machine is local.
4. The return to Python in step 5 never happens in the baseline. Only the synthetic tests
   of 8.2 exercise it.
5. The time table of section 3 is a sum of measured parts. The prototypes of steps 4 and 5
   were measured together, those of steps 1 and 6 together; nothing was measured end to
   end.

## 13. Open points

1. Default of `--workers`: half of the logical processors is an estimate of the physical
   cores. The measurements of 4.5 (6, 12 and 24 threads) decide.
2. The case count from which the spawn pool is used (8.1 item 7).
3. Far scenes (4.4 item 9): a bound in a test, or none.
4. Linear solve in the kernel (8.1 item 3).
5. A filter to solve only some cases of a case file (`run --case`) is not specified. The
   owner expects many cases; after step 5 a case costs about 0.2 s (estimate), so the
   filter is left out unless the case files grow.

## 14. As built

Added after the implementation. The sections above are the specification as reviewed
and are not changed. `../README.md` describes the tool as it is.

Built as specified: steps 1 to 6 (compiled trace kernels on one thread pool, safe run
folders, the margins block and `--no-charts`, incident loads once per view and beta, the
compiled time-step kernel with the solve in the main process, the exact pruning of the
visibility map). Step 6 is kept. `TRACE_VERSION` is 3. `run.json` is `tcs-run/3` and
records `kernels.trace`, `kernels.solve`, `solve_processes` and `charts_drawn`.

Deviations:

1. Section 7 item 2 asks for a run peak below 400 MB. A run with the solve in the main
   process peaks at about 520 MB (the caches of all environments are in one process); a
   cold run with 12 trace threads at 700 MB to 780 MB. Not met. The owner dropped the
   limit on 2026-12-02: about 10 GB is available for the tool.
2. Section 9.2 item 3 (start with the target that blocked the point before) is not
   built. It was measured without gain.
3. Section 4.2 item 4: the flat candidates are tested in the order of how often they
   were struck in the earlier calls of the row, not in ascending index. The tie rule
   uses the surface index, so the results do not change.
4. The pool threshold (section 8.1 item 7, open point 2) is 20 cases, the measured
   crossover, not 40. `heatflow` applies it too.
5. The default of `--workers` (section 5 item 5, open point 1) is half the logical
   processors. All 24 threads trace 15 percent faster on the desktop (2.0 s against
   2.3 s), but the solve pool is slower with more processes, and the memory grows. The
   owner accepted this default on 2026-12-02.
6. The tool deletes the cache files of an older trace version (`check`, `run`,
   `heatflow` and `diff` with the cache in use).

On the owner's decision of 2026-12-02 the old entry points (`compute_geometry`,
`load_or_compute`, `solve_cases`, `trace`, `compute_visibility`) and the own message
of a `tcs-state/1` file were removed.

Measured against the acceptance values (the desktop of "Sources", Python 3.14, numpy
2.4, Numba 0.68, the baseline with the settings of `configs/`, medians of three runs):

| Acceptance | Value | Measured |
|---|---|---|
| 4.5: equal integer counts on the three baseline geometries | at most 5 rays; cells within one point | equal in every array, for 1, 6, 12 and 24 threads |
| 4.5: `margins.csv` of the baseline | equal, or within 0.01 K | byte-identical (also `summary.csv`) |
| 4.5: trace of the three geometries, 6 threads | at most 8 s | 4.2 s, 24.4 core-seconds, 336 MB |
| 4.5: times with 1, 6, 12, 24 threads and the peak memory in the README | written | written (README "Run times") |
| 5: tests pass on Linux; Windows checked by hand | pass; named checks | pass on Linux; the Windows checks are not made |
| 6: report phase with `--no-charts` | below 1 s | 0.2 s |
| 7: the 8 bound cases on one core | at most 4 s | 3.04 s |
| 7: resolve | at most 2 s | 1.76 s |
| 7: peak memory of a run | below 400 MB | 519 MB (geometry cached, `--no-charts`); not met, limit dropped by the owner |
| 8.3: the 19 cases on one core | at most 6 s | 4.56 s |
| 8.3: the 72 h transient | at most 1 s | 0.48 s |
| 8.3 and 10.3: `margins.csv` | within 0.01 K | byte-identical |
| 9.4 item 1: tallies with pruning on and off | equal | equal: the three baseline geometries (960,000 cells), 36 random scenes of 1e-3 m to 30 m with closed boxes, 39.5 million rays aimed from emitter corners at target edges |
| 9.4 item 2: size of the pruning | at most about 100 lines | about 87 added code lines |
| 9.4 item 3: visibility rows of the baseline with pruning | at most 60 percent of the time without | 31 percent on 1 thread (12.2 s to 3.7 s), 32 percent on 6 threads |
| 10.2: cold `run --no-charts` on the desktop | at most 20 s | 9.3 s; 19.3 s for the first run on a machine (the kernels compile) |
| 10.2: the same on the Windows laptop | at most 60 s | not measured; dropped by the owner |
| 10.4: README run times on both machines; `run.json` records the kernels and the charts | written | desktop only; `run.json` done |

Other results: with the compiled time-step kernel, 16 of 30,625 result arrays of the
baseline differ from those before, by at most 1.8e-12 (temperatures by at most
7.4e-13 K); with `TCS_NO_NUMBA=1` all are identical. `check` with `TCS_NO_NUMBA=1` and
the geometry not cached takes 394 s and writes the same resolved files, byte for byte.
The folder test suite: 1123 passed, 1 skipped, 110 s (before: 908 passed, 1 skipped).

Not measured: the Windows laptop; the Windows parts of the run-folder safety (the
liveness test through `ctypes`, the replace of a cache file that another process
reads). The owner said on 2026-12-02 that the tool will likely not run on the laptop, so
the acceptance values for it (sections 5 and 10 item 2) are dropped. The baseline has no cylinder; the compiled cylinder code is covered by the
synthetic tests only. `kernels.solve` in `run.json` is the kernel of the main process.
