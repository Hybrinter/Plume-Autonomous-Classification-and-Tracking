# Thermal simulation redesign: specification for review

Status: draft for review. No code is changed by this document.
Date: 2026-12-01.
Scope: the folder `thermal_coating_study/` (the tool `thermal.py`, package `tcs/`).
Companion: `geometry_trace_speedup_spec.md` (the speed of the geometry trace; a separate
change).

This document says what the owner wants to change and what the tool does today. A plan
of work comes after the review. Section 11 lists the points where the reviewer's
judgement is asked.

## 1. Summary

The tool was built as a coating trade study. It solves every point for four candidate
coatings and two coating lives, over grids of beta angle, duty and orientation: 4672
steady states, 712 repeating orbits and 40 transients in one run.

The owner wants a thermal simulation that an agent can call many times while it changes
the payload design. The goal of a design change is that the largest and smallest
temperature of every node stay inside the limits of that node.

The changes:

1. A workflow of three solves (section 3): bound cases, the repeating orbit, and a
   transient that runs until it reaches the repeating orbit.
2. One point per case. No sweeps. An agent writes the list of cases (section 4.1).
3. No coating axis. Silver Teflon 10 mil becomes an ordinary finish with a beginning-of-
   life and an end-of-life absorptance (section 4.3).
4. Six flux sets for the mission window January 2028 to July 2028 (section 4.2).
5. A solver configuration file in place of constants in the code (section 4.4).
6. The options `--quick`, `--steady`, `--only` and `--life` are removed (section 6).

## 2. Terms

| Term | Meaning |
|---|---|
| Bound case | A steady state with constant loads that cannot last in orbit: permanent Sun (hot) or permanent eclipse (cold). A check of the analysis, not a design criterion. |
| Orbit-mean state | The steady state for the loads and the power averaged over one orbit. One temperature per node, no variation in time. The tool has this today. |
| Repeating orbit | The temperature history over one orbit that repeats exactly on the next orbit. It is what any transient under the same periodic loads tends to. The tool has this today (`cyclic_sweep`). |
| Peak | The largest and the smallest temperature of a node over one orbit. |
| Settled | Every node's peaks of one orbit are within the settle tolerance of the peaks of the repeating orbit. |
| Flux set | Solar flux, albedo and Earth infrared (OLR) used together. |
| Finish | The optical properties of a surface: solar absorptance and infrared emittance. |
| Life | `bol` (beginning of life) or `eol` (end of life, 6 months). It selects the absorptance of a finish that ages. |

## 3. The three-solve workflow

### 3.1 Solve 1: bound cases

Purpose: a check that the analysis is sound, in the way a free-free modal check is used
for a finite-element mesh, and a result that can be compared with other spacecraft. The
payload never reaches these temperatures in orbit. They are not pass or fail criteria.

Today: not implemented. Every steady state uses orbit-mean loads. The loads at each
orbit sample exist before they are averaged (`tcs/cases/assemble.py`, `Assembler.problem`),
so the solver does not change.

Hot bound (`bound_hot`):

- Loads: direct Sun, albedo and Earth infrared frozen at one orbit position.
- The position is found by a search. For each beta of the list `beta_search_deg` and each
  flux sample of the orbit (1440 per orbit), the tool sums the absorbed environment load
  over the payload nodes. It takes the position with the largest sum. It is a real
  geometry, so the load is one that exists at one instant.
- Flux: solved once for each of the three high flux sets (section 4.2). The search is
  repeated for each set. The result of each set and the highest temperature per node over
  the three are reported.
- Finish life: `eol` (highest absorptance).
- Boundary temperatures: the `high` value of each boundary node.
- Power: constant, one power mode named by the case (for example `imaging`).
- The report gives the beta and the orbit angle that the search selected.

Cold bound (`bound_cold`):

- Loads: no direct Sun and no albedo. Earth infrared only.
- In this model the Earth infrared load on a surface does not change around the orbit
  for a fixed attitude, so there is no search and no beta.
- Flux: solved for each of the three low flux sets. Only OLR acts in eclipse, so the set
  with the smallest OLR always gives the coldest result. The other two are solved for
  symmetry; the cost is three Newton solves.
- Finish life: no effect (absorptance acts only on sunlight).
- Boundary temperatures: the `low` value of each boundary node.
- Power: constant, one power mode named by the case, or `off`.

Limit: the hot bound is not a strict upper bound for each node. Different faces see the
Sun at different orbit positions, and the search maximizes the total. Rule B1 (section 8)
reports any node of a repeating orbit that lies outside the bounds.

### 3.2 Solve 2: repeating orbit

Purpose: the design numbers. The peaks of the repeating orbit are the asymptotic
largest and smallest temperature of each node for one environment and one operating
condition.

Today: implemented and kept unchanged (`tcs/solve.py`, `solve_cyclic`):

1. The absorbed loads of each node and the power of the schedule are averaged over one
   orbit.
2. The steady energy balance is solved for those constant loads (Newton iteration,
   residual 1e-6 W). This is the orbit-mean state.
3. From that state the tool integrates whole orbits (variable-step BDF2) until the
   estimated distance from the repeating orbit is below 0.001 K. Because the start is
   already at the long-term mean, only the variation over the orbit has to build up.

Changes:

- One case is one point: environment, pose, attitude or orientation, beta, flux set,
  schedule, duty, life. No grids.
- Output per node: largest, smallest and mean temperature of the orbit, the orbit-mean
  state, the margins to the limits, the number of orbits run. The history of the last
  orbit and the end state are written.

Limit: with a thermostat-switched heater the repeating orbit can depend on the start
state. The baseline graph has no switches.

### 3.3 Solve 3: transient

Purpose: (a) the time a payload needs to reach the repeating orbit from a known state;
(b) a final check that a second, independent solve reaches the peaks of solve 2;
(c) chaining of runs through state files.

Today: a transient from a uniform temperature, a state file, the end of another case or
the steady state, for a set duration, exists. There is no stop rule other than the
duration, and the full history is always written.

Changes:

- Start: `uniform_c`, `state_file` (from any run), or `end_of` another case of the same
  case file.
- Stop, one of:
  - `duration_h` or `duration_orbits`: a set duration.
  - `until_settled`: the case names a repeating-orbit case with the same point. After
    each orbit the tool compares every node's peaks with the peaks of that case. The run
    stops when all are within the settle tolerance for the configured number of
    consecutive orbits, or at `max_orbits`.
- Settle tolerance: 0.1 K (owner decision; a value of the solver configuration). It is
  far above the solver tolerance (0.001 K) and below the largest geometry error
  (0.37 K).
- Output: for each orbit and node the largest and smallest temperature and the distance
  from the reference peaks; the settling time per node and for the whole payload (orbits
  and hours); the end state file. The full history is written only when the case asks
  for it.
- A run that does not settle before `max_orbits` gives a WARN finding with the remaining
  distance.

No extrapolation is used. Solve 2 gives the target; solve 3 measures the time to reach it.

### 3.4 What the designer reads

One table per run, one row per node: the hot and cold bounds, the highest peak and the
lowest peak over all repeating-orbit cases with the case that sets each, the limits of the
node and the two margins. An agent that changes the design works against this table.
The pass or fail criterion is the repeating-orbit peaks, not the bounds.

## 4. Inputs

### 4.1 Case file (new)

Today the cases are part of each environment file, with grids (`beta_deg` and `duty`
lists, 24 orientations) and references between cases (`at`, `pick`, `where`).

Proposed: the cases move to a file of their own, for example `cases/baseline.json`
(schema `tcs-cases/1`), given to `run` on the command line. An environment file then
describes only the place. An agent changes what is solved without an edit of the
physical data.

Each case is one point. Kinds: `bound_hot`, `bound_cold`, `orbit`, `transient`.

```json
{
  "schema": "tcs-cases/1",
  "name": "baseline",
  "cases": [
    {"id": "hot_bound", "kind": "bound_hot", "environment": "on_facility",
     "pose": "operating", "attitude": "XVV_POS", "mode": "imaging",
     "beta_search_deg": [-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75]},
    {"id": "cold_bound", "kind": "bound_cold", "environment": "on_facility",
     "pose": "stowed", "attitude": "XVV_POS", "mode": "off"},
    {"id": "imaging_b75", "kind": "orbit", "environment": "on_facility",
     "pose": "operating", "attitude": "XVV_POS", "beta_deg": 75.0,
     "flux": "high_olr", "schedule": "imaging", "duty": 0.5, "life": "eol"},
    {"id": "imaging_b75_settle", "kind": "transient", "like": "imaging_b75",
     "start": {"uniform_c": 20.0},
     "until_settled": {"reference": "imaging_b75", "max_orbits": 200}}
  ]
}
```

The values in this example are placeholders. The cases that govern the design are not
known until the new tool has run.

Removed with this: `steady_sweep` as a case kind, the grids, `pick`
(`min_hot_margin`, `min_cold_margin`), `where`, `time_charts`, `bars`, and the `cases`,
`bars` and `heatflow` keys of an environment file. The orbit-mean state stays as the
internal start of solve 2 and as a reported column.

### 4.2 Flux sets and the mission window

Today `study.json` has two flux sets, `hot` (1414 W/m2, albedo 0.31, OLR 274 W/m2) and
`cold` (1322, 0.16, 200). Three facts about them:

- The solar values are the perihelion and aphelion values for a solar constant of
  1367 W/m2 (NASA/TM-2001-211221 section 3.1). They are all-year extremes.
- Albedo and OLR are 0.04 and 99.96 percentile values of the ERBE record for orbits of
  30 to 60 deg inclination and 90 min averaging (the same report, Table 4.2.3-2). They
  are statistics. They cannot be predicted for a date, and the folder holds no seasonal
  data.
- Each set mixes the extremes of two different rows of the table (for `hot`: albedo 0.31
  from the pair 0.31 / 204 and OLR 274 from the pair 0.22 / 274). Cloud raises albedo and
  lowers OLR, so such a combination does not occur.
  `research/orbital_heating.md` section 3.3 recommends the physical pairs.

Proposed:

- `study.json` gets the mission window (2028-01-01 to 2028-07-31) and the solar
  constant. The tool computes the solar flux from the Earth-Sun distance over the
  window and takes the largest and the smallest value:

  ```
  n = days from 2000-01-01 12:00
  g = 357.529 deg + 0.98560028 deg * n
  r = 1.00014 - 0.01671 cos(g) - 0.00014 cos(2 g)      (astronomical units)
  S = S0 / r^2
  ```

  Perihelion (about 4 January 2028) and aphelion (about 4 July 2028) are both inside
  the window. With S0 = 1367 W/m2 the result is 1413.9 and 1322.4 W/m2, equal to the
  values of today. A different window changes the values without an edit of the code.
- Six flux sets, the three physical pairs of each side. Each set has a `side` (`high`
  or `low`); the side selects the solar value.

  | Id | Side | Solar | Albedo | OLR W/m2 | Row of the table |
  |---|---|---|---|---|---|
  | `high_albedo` | high | window maximum | 0.31 | 204 | maximum albedo |
  | `high_combined` | high | window maximum | 0.26 | 257 | combined maximum |
  | `high_olr` | high | window maximum | 0.22 | 274 | maximum OLR |
  | `low_albedo` | low | window minimum | 0.16 | 239 | minimum albedo |
  | `low_combined` | low | window minimum | 0.19 | 218 | combined minimum |
  | `low_olr` | low | window minimum | 0.30 | 200 | minimum OLR |

- The names `hot` and `cold` are no longer flux set names. They belong to the bound
  cases and to the limits.
- Boundary temperatures (`temp_c` of a boundary node in an environment file) are keyed
  by side (`high`, `low`), not by flux set id. Today they are keyed by flux set id.
- A bound case solves the three sets of its side. An `orbit` or `transient` case names
  one set.
- Beta is an input of each case. Over a window that contains the June solstice the
  limit is the inclination plus the solar declination: 51.6 + 23.4 = 75 deg. The tool
  does not compute a beta history; the phase of the orbit plane in 2028 is not an
  input.

Code effect: no code compares a flux set id with `hot` or `cold` today, so the rename
is data, documents and tests. The side key, the window and the solar equation are new
code.

### 4.3 Finishes: the coating axis is removed

Today a surface without a `finish` takes the "swept coating"; `study.json` lists four
coatings, and every case is solved for each coating and each life. A fixed finish has
one absorptance and no life.

Proposed:

- The concept of a coating is removed. `study.json` has no `coatings`. Every surface
  names a finish; a surface without one is an ERROR.
- A finish record can hold an absorptance that ages:
  `"absorptance": {"bol": 0.08, "eol": 0.10}`. A single number means no change with
  life. A finish can hold `min_temp_c`.
- `graphs/baseline.json` gets the finish `silver_teflon_10mil`: absorptance 0.08 (bol)
  and 0.10 (eol), emittance 0.81, minimum temperature -40 C. The values, tag and source
  are those of the `study.json` entry of today.
- The 28 surfaces that have no finish today name it:

  | Node | Surfaces |
  |---|---|
  | `vis_lens_barrel` | `vis_barrel_port`, `vis_barrel_xm`, `vis_barrel_xp` |
  | `swir_lens` | `swir_barrel_stbd`, `swir_barrel_xm`, `swir_barrel_xp` |
  | `camera_mount` | `asm_front`, `asm_back`, `asm_rear_port`, `asm_rear_stbd`, `asm_rear_xm`, `asm_rear_xp` |
  | `kick_stbd` | `stbd_outer`, `stbd_inner`, `stbd_edge_z`, `stbd_edge_xp`, `stbd_edge_xm` |
  | `kick_port_rest` | `port_outer`, `port_inner`, `port_edge_z`, `port_edge_xp`, `port_edge_xm` |
  | `backstop` | `backstop_outer`, `backstop_inner`, `backstop_edge_z` |
  | `plate` | `plate_floor` |
  | `cover` | `cover_inner`, `cover_outer` |

  The lens fronts, camera bodies, motor housing and Jetson keep their finishes.
- To change the finish, the owner edits the finish record, or adds a second finish and
  changes the `finish` of the surfaces.
- Life is a field of an `orbit` and a `transient` case (`bol` or `eol`). The option
  `--life` and the `<life>/` level of the run folder are removed.
- Rule E5 (a node below the minimum temperature of its coating) reads `min_temp_c` of
  the finish.
- The AZ-93, AZW/LA-II and Silver Teflon 5 mil values leave `study.json`. They stay in
  `INPUTS.md` and `research/`.

Size: the coating appears in about 40 of the source files and about 30 test files. The
table columns, the state file format (`temps_c[coating][node]`), the resolved files and
the `diff` keys change.

Limits that now apply to the main result: Silver Teflon is about 90 percent specular and
the tool treats it as diffuse; it is over the 10 percent specular limit and needs
agreement from NASA through Aegis; the adhesive is rated to -40 C.

### 4.4 Solver configuration (new)

Today `numerics` in `study.json` holds ten settings. The tolerances and limits of the
solver are constants in `tcs/solve.py` and in the check rules.

Proposed: a file `solver.json` (schema `tcs-solver/1`, option `--solver FILE`) holds
every numerical setting. `study.json` keeps the physical inputs only. The defaults are
the values of today, so the results do not change. The hash of the file goes into
`run.json`. Every key has a validation range and a line in the README.

| Section | Key | Default | Today |
|---|---|---|---|
| `geometry` | `rays_per_surface` | 800000 | `study.json` |
| | `ray_seed` | 20261125 | `study.json` |
| | `max_back_hit` | 0.001 | `study.json` |
| | `visibility_directions` | 8000 | `study.json` |
| | `visibility_points_per_surface` | 576 | `study.json` |
| | `chunk_rays` | 8192 | default argument in the code |
| | `check_tol` (rules G6, G7) | 0.01 | constant |
| `loads` | `flux_steps_per_orbit` | 1440 | `study.json` |
| `steady` | `residual_tol_w` | 1e-6 | constant |
| | `step_tol_k` | 1e-10 | constant |
| | `max_step_k` | 30 | constant |
| | `max_iterations` | 400 | constant |
| `integrator` | `max_iterations_per_step` | 40 | constant |
| | `max_split_depth` | 8 | constant |
| | `bdf2_max_step_ratio` | 2.0 | constant |
| `orbit` | `dt_s` | 5 | `study.json` (`cyclic_dt_s`) |
| | `tol_k` | 0.001 | `study.json` (`cyclic_tol_k`) |
| | `max_orbits` | 2000 | `study.json` |
| `transient` | `dt_s` | 15 | `study.json` |
| | `settle_tol_k` | 0.1 | new |
| | `settle_confirm_orbits` | 2 | new |
| `checks` | `energy_imbalance_max` (rule E1) | 1e-3 | constant |
| | `mean_vs_steady_warn_k` (rule E6) | 3 | constant |

The geometry cache key uses the `geometry` section only, as today (`chunk_rays` and
`check_tol` do not change the result and stay out of the key).

Note on the time steps: the integrator places a step on every flux sample where the
load changes (about 3.9 s at 1440 samples). `orbit.dt_s` and `transient.dt_s` therefore
limit the step mostly in eclipse. The README will say so.

## 5. Outputs

- `margins.csv`: the table of section 3.4.
- `summary.csv`: one row per case and node (kind, peaks, mean, limits, margins; for a
  bound case the flux set, the selected beta and orbit angle).
- For each `orbit` case: the history of the last orbit and the end state file.
- For each `transient` case: the per-orbit peak table, the settling times, the end
  state file; the full history on request.
- Charts: (a) per node, the bounds and the repeating-orbit range against the limits;
  (b) temperature against time over the repeating orbit; (c) per-orbit peaks against
  orbit number with the reference peaks and the tolerance band.
- Heat-flow pages stay, for a bound or an orbit case that asks for one.
- `validation.md` and `view.html` stay; the coating table and the coating selector are
  removed.
- `run.json` adds the hash of `solver.json` and the seconds of each phase (trace,
  solve, report). Today it records only the total, so a slow run cannot be attributed.
- The coating column and the life folder level are removed everywhere.

## 6. Removed

| Item | Reason |
|---|---|
| `--quick` | The owner wants full accuracy only. It also saved little: 192 s against 406 s. |
| `--steady` | Orbit-mean sweeps are no longer a case kind. |
| `--only` | A case file lists exactly what to solve. |
| `--life`, `--coating` | Life is a field of a case; there is no coating. |
| Sweeps over beta, duty and 24 orientations | One point per case. |
| `pick`, `where`, `at` | No grid to pick from. A transient names its reference case. |
| The coating comparison bar chart | No coatings to compare. |
| Three of the four coatings | Section 4.3. |

## 7. Not changed

- The physics: the radiation network, the Sun, albedo and Earth infrared loads, the
  eclipse model, the sky regions.
- The solver algorithms: Newton for a steady state, variable-step BDF2 in time, orbit
  after orbit for the repeating orbit. `tcs/solve.py` changes in two ways only: its
  constants become parameters, and the orbit loop gets the stop rule and the per-orbit
  peaks of section 3.3. The README of today lists "changes to the solver" as left out
  on purpose; this is a deliberate exception.
- The geometry trace, its accuracy settings and its cache. Its speed is the subject of
  the companion specification.
- The three environments, the graph file format apart from finishes, and the commands
  `check`, `plot`, `heatflow`, `diff`, `fmt`.

## 8. Verification

| Check | Criterion |
|---|---|
| Regression | Before the coating axis is removed, the results of `silver_teflon_10mil` are recorded for a few repeating-orbit points. After the change an `orbit` case at the same point with the paired flux values of today gives the same temperatures to 1e-6 K. |
| Frozen loads | The loads of a hot bound are equal to the per-sample loads at the selected sample. A cold bound has no solar and no albedo load on any node. |
| Search | The hot-bound search returns the sample with the largest summed load in a test with a known answer. |
| Solar equation | With S0 = 1367 W/m2 and the window of section 4.2 the tool gives 1413.9 and 1322.4 W/m2. |
| Settling | A transient that starts at the end state of its reference orbit settles in the first orbits. A transient from a uniform start settles to the same peaks within the tolerance. |
| Rule B1 (new, WARN) | A node whose repeating-orbit peak is above the hot bound or below the cold bound of the same environment and pose. It means the bound case is not the extreme (mode, boundary temperature or flux set). |
| Energy | Rules E1 to E4 as today. |
| Gates | `ruff check`, `ruff format --check`, `mypy` and `pytest` of this folder pass. |

## 9. Run time

Measured, README, 4-core machine: geometry trace about 550 s when not cached; all solves,
tables and charts 406 s with the trace cached. Measured, owner's laptop, 16 workers,
nothing cached: 1349 s in total; the file does not split it.

Estimates, not measured: one orbit of integration costs at most about 0.3 s on one core
(from the 406 s and the solve counts). One repeating-orbit case is then a few seconds;
a settling run of 50 orbits about 15 s; a bound case milliseconds. The solves of a case
file of ten to twenty cases are well under a minute. After this change the geometry
trace is the cost that remains for a design change that moves a surface. Changes of
finishes, conductances, masses, power, schedules, boundary temperatures and flux sets
reuse the cached trace.

## 10. Decisions made by the owner

| Decision | Value |
|---|---|
| Purpose of the tool | A thermal simulation for design work, not a coating trade. |
| Workflow | Bounds, then the repeating orbit, then a transient until the repeating orbit is reached. |
| Hot bound position | The worst physical instant, found by search (section 3.1). |
| Role of the bounds | Checks of the analysis and comparison with other spacecraft; not design criteria. |
| Flux sets | The three physical pairs per side; six sets. |
| Mission window | January 2028 to July 2028. |
| Finish | Silver Teflon 10 mil on the surfaces that take the coating today; the coating concept is removed; BOL and EOL stay. A backup finish is switched by hand. |
| Runs | Single points; agents decide what is run. |
| Accuracy | Full accuracy only; no quick mode. |
| Settle tolerance | 0.1 K. |
| Solver settings | In a configuration file. |
| Geometry speed | A separate change; first step a process pool over surfaces. |

## 11. Open points for the reviewer

1. Solar constant. 1367 W/m2 keeps the values of the NASA report (1414 / 1322). The
   current measured value is about 1361 W/m2, which gives 1407.7 / 1316.6. The report
   also allows +/- 5 W/m2 for the solar cycle; it is not included.
2. Window dates. The first and last day are taken as 2028-01-01 and 2028-07-31. The
   result is not sensitive to a few days at either end.
3. The pair 0.30 / 200. `research/reviews/orbital_heating_review.md` marks the 0.30 as
   a doubtful digit of a scanned table (effect about 1 K). It needs a check against a
   clean copy.
4. Averaging time of the pairs. All six sets are the 90 min rows. For a permanent
   (bound) case the 24 h rows are the consistent choice and are less extreme; the
   90 min rows are conservative.
5. Hot-bound search. The objective is the total absorbed load of the payload nodes.
   Alternatives: the load of one named node, or each node's own largest load (a strict
   bound, but not a real instant). In a free environment (transfer, worksite) the case
   names one orientation; a search over the 24 orientations is possible.
6. Interior surfaces. The 28 surfaces of section 4.3 include inner faces (`stbd_inner`,
   `port_inner`, `backstop_inner`, `cover_inner`, `plate_floor`). The owner said "most
   exterior surfaces". Which of these get a different finish?
7. Case file. Section 4.1 moves the cases out of the environment files. The
   alternative keeps them there.
8. Life of the bound cases. The hot bound uses `eol`. Is a `bol` hot bound of use for
   the comparison with other spacecraft?
9. Comparison quantities. Which quantities of a bound case are wanted for the
   comparison with other spacecraft, beyond the node temperatures (for example total
   absorbed and emitted power, or an equivalent sink temperature per face)?
10. Specular Silver Teflon. The diffuse treatment is now a limit of the main result,
    not of one candidate.
11. Documents. `design/DESIGN.md` (revision 5) specifies the coating trade. Options: a
    new revision of that file, or this document replaces the parts it changes.
