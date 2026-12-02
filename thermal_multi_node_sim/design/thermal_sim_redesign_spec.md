# Thermal simulation redesign: specification for review

Status: implemented; revision 3 records the points where the implementation differs
(section 13). Revision 2 worked in the review comments of 2026-12-01.
Date: 2026-12-01; revision 3: 2026-12-02.
Scope: the folder `thermal_multi_node_sim/` (the tool `thermal.py`, package `tcs/`).
Companion: `speedup_spec.md` (the speed of the trace, the solves and the run; a separate
change).

This document says what the owner wants to change and what the tool does today. A plan
of work comes after the review. Section 12 lists the points that are still open.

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
5. Configuration files for every numerical setting in place of constants in the code
   (section 4.4).
6. The options `--quick`, `--steady`, `--only`, `--life` and `--coating` are removed
   (section 7).

## 2. Terms

| Term | Meaning |
|---|---|
| Bound case | A steady state with constant loads that are at least (hot) or at most (cold) the loads of every instant. It brackets every repeating orbit of the same configuration. A check of the analysis, not a design criterion. |
| Envelope load | For one node, the largest absorbed environment load over every orbit sample, every beta of the search and both lives. The envelope loads of two nodes can come from different instants. |
| Orbit-mean state | The steady state for the loads and the power averaged over one orbit. One temperature per node, no variation in time. The tool has this today. |
| Repeating orbit | The temperature history over one orbit that repeats exactly on the next orbit. It is what any transient under the same periodic loads tends to. The tool has this today (`cyclic_sweep`). |
| Peak | The largest and the smallest temperature of a node over one orbit. |
| Settled | Every node's peaks of one orbit are within the settle tolerance of the peaks of the repeating orbit. |
| Flux set | Solar flux, albedo and Earth infrared (OLR) used together. |
| Side | `high` or `low`. A property of a flux set; it also selects the boundary temperatures. |
| Finish | The optical properties of a surface: solar absorptance and infrared emittance. |
| Life | `bol` (beginning of life) or `eol` (end of life, 6 months). It selects the absorptance of a finish that ages. |
| Regime | `operating` (the case has power) or `survival` (the schedule or mode is `off`). It selects the limits of a node. |

## 3. The three-solve workflow

### 3.1 Solve 1: bound cases

Purpose: a check that the analysis is sound, in the way a free-free modal check is used
for a finite-element mesh. The payload never reaches these temperatures in orbit. They
are not pass or fail criteria.

Today: not implemented. Every steady state uses orbit-mean loads. The loads at each
orbit sample exist before they are averaged (`tcs/cases/assemble.py`, `Assembler.problem`),
so the solver does not change.

Why a bound case is a strict bracket: the network has conduction and radiation links
only. A higher temperature of one node never lowers the heat flow into another node, so
the network is a monotone system: higher loads on any node and higher boundary
temperatures give temperatures that are higher or equal on every node. A steady state
whose loads are at least the loads of every instant is therefore at least the repeating
orbit on every node at every time. This holds while the network has no switches
(thermostats); the owner plans none. If switches are added, the bracket must be
re-examined.

Hot bound (`bound_hot`):

- Envelope. For each diffusion node, payload and environment (the tray of `transfer` and
  `worksite` included), the load is the largest absorbed environment load of that node
  over every flux sample of the orbit, every beta of `beta_search_deg` (or the single
  `beta_deg`), and both lives. The maximum is taken for each node on its own.
- Both lives are needed. The solar band includes diffuse reflection between surfaces. A
  surface with a lower absorptance reflects more sunlight onto its neighbours, so the
  end-of-life loads are not the largest on every node.
- Direct Sun weight at an eclipse-edge sample. The integrator weights the direct solar of
  a sample by the sunlit part of its interval (`sunlit_fraction` in `tcs/env.py`). The
  envelope uses weight 1 where the sample itself is sunlit (the true load of that
  instant) and the sunlit part elsewhere. This is never below the load the integrator
  uses, and it holds the largest load of a real instant.
- Flux: solved once for each of the three high flux sets (section 4.2), each with its own
  envelope. The result of each set and the highest temperature per node over the three
  are reported.
- Boundary temperatures: the `high` value of each boundary node.
- Power: constant, one power mode named by the case (the mode with the largest power,
  for example `imaging`).
- The report gives, for each flux set, the sum of the envelope loads and the largest
  total load of a single instant, so the reader sees how far the envelope is from a real
  state.

Cold bound (`bound_cold`):

- Loads: direct solar and albedo are set to zero on every node. Earth infrared only. The
  loads are not taken from an eclipse sample: at the edge of the eclipse the payload
  still sees sunlit Earth (up to a solar zenith angle of about 109 deg), so an eclipse
  sample can hold albedo.
- In this model the Earth infrared load on a surface does not change around the orbit
  for a fixed attitude, so there is no search and no beta.
- Flux: solved for each of the three low flux sets. Only OLR acts, so the set with the
  smallest OLR always gives the coldest result; the three results differ by OLR alone.
- Life: no effect (absorptance acts only on sunlight).
- Boundary temperatures: the `low` value of each boundary node.
- Power: constant, one power mode named by the case (`idle` or `off`).

Rule B1 (ERROR). A node of a repeating orbit whose peak is above the hot bound or below
the cold bound by more than `bound_tol_k` (section 4.4). It is applied when the bound
dominates the case, so a finding is a fault of the solver or of the configuration, not a
matter of judgement:

- the same environment, pose and attitude or orientation;
- hot: the beta of the case is one of the betas of the bound;
- the flux set of the bound is at least (hot) or at most (cold) the flux set of the case
  in each quantity the bound uses (solar, albedo and OLR for hot; OLR for cold). The same
  set always qualifies;
- the boundary temperatures of the bound are at least (hot) or at most (cold) those of
  the case;
- the power of the bound's mode is, on every node, at least (hot) or at most (cold) the
  power of every mode of the case's schedule.

Where a condition does not hold, the comparison is not made and an INFO finding says
which condition failed. For a transient, B1 is applied on each side only if the start
state is inside the bound on that side; a cooldown from 20 C can start above the hot
bound of its environment (see section 13, item 10).

Scope of the check: B1 shows that the solver and the model are consistent for the assumed
boundary temperatures (carrier, neighbours, station). It does not show that those
assumptions are right.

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

### 3.3 Solve 3: transient

Purpose: (a) the time a payload needs to reach the repeating orbit from a known state;
(b) a final check that a second, independent solve reaches the peaks of solve 2;
(c) chaining of runs through state files.

Today: a transient from a uniform temperature, a state file, the end of another case or
the steady state, for a set duration, exists. There is no stop rule other than the
duration, and the full history is always written.

Start, one of:

- `{"uniform_c": T}`;
- `{"state_file": PATH, "default_c": T}`: a state file of any run. Nodes are matched by
  name; a node that the file does not hold takes `default_c`. This is the way to chain
  across environments (see section 13, item 3);
- `{"end_of": CASE}`: the end state of an `orbit` or `transient` case of the same file
  and the same environment.

Stop, one of:

- `duration_h` or `duration_orbits`: a set duration. The time step limit is
  `transient.dt_s`.
- `until_settled`: `{"reference": CASE, "max_orbits": N}` (`max_orbits` defaults to
  `transient.default_max_orbits`).

Rules of `until_settled`:

- The reference is an `orbit` case with exactly the same point: environment, pose,
  attitude or orientation, beta, flux set, schedule, duty and life. Anything else is an
  input ERROR (rule S4).
- Time step. The run uses `orbit.dt_s`, not `transient.dt_s`, and starts at orbit noon,
  so it integrates on the time grid of the reference and tends to the same discrete
  repeating orbit. With the 15 s limit of a set-duration transient the repeating orbit
  differs by up to 0.04 K (README, "Numerical accuracy"), which is a large part of the
  tolerance, and the step from the sunlit samples (about 3.9 s apart) to 15 s in eclipse
  exceeds the step ratio of 2 at which the integrator falls back to backward Euler.
- Nodes in the test: every diffusion node of the network, the environment diffusion
  nodes (the tray) included. Boundary nodes are prescribed and are not tested.
- Test after each orbit: for every tested node, the largest and the smallest temperature
  of the orbit are within `transient.settle_tol_k` (0.1 K, owner decision) of the
  reference peaks.
- Stop: when the test has held for all nodes in `transient.settle_confirm_orbits`
  consecutive orbits, or at `max_orbits`.
- Settling orbit of a node: the first orbit from which that node stays within the
  tolerance to the end of the run. A node that leaves the tolerance and comes back (a
  node coupled to a slower one) takes the last entry. A node outside the tolerance in the
  last orbit is not settled. The settling orbit of the payload is the largest of the
  nodes. The settling time is the end time of that orbit.
- A run that reaches `max_orbits` gives a WARN finding with the remaining distance of
  each node that is not settled (see section 13, items 6 and 12).

Output without the full history. The solver integrates one orbit at a time and keeps
only that orbit in memory. From each orbit it takes:

- the peaks of every node, and their distance from the reference peaks;
- the terms of the energy balance of rule E1 (the time integrals of the loads and of the
  flows, and the stored energy at the start and the end), summed over the orbits;
- the largest rate of change of every node for rule E7 (`max_rate_c_per_min`), with the
  step across the boundary between two orbits included;
- the time integral and the largest value of the mount flow (`q_mount`).

The values of the whole run from these sums are equal to the values that
`tcs/cases/series.py` computes today from the full history; a test shows it. The full
history is written only when the case has `"history": true`.

Order and failures:

- Bound and `orbit` cases are solved first, then the transients in the order of their
  references (`end_of`, `until_settled.reference`).
- A reference to a case that does not exist, to a case of another environment, or a
  cycle of references is an input ERROR (rule S4); nothing is solved.
- If a referenced case fails or does not converge, the dependent case is not solved and
  an ERROR (rule E2) names both.

No extrapolation is used. Solve 2 gives the target; solve 3 measures the time to reach it.

### 3.4 What the designer reads

`margins.csv`, one row per environment, regime and node:

- Nodes have operating limits (with power) and survival limits (without power). For
  example the visible camera: -5 to +45 C operating, -25 to +60 C survival; the Jetson:
  -20 to +90 C operating and no survival limit. The two regimes are not merged.
- A case is in the `survival` regime when its schedule or mode is `off`, else in the
  `operating` regime. The limits that apply are selected as today
  (`tcs/report/limits.py`): survival limits in the survival regime; operating limits in
  the operating regime, with the survival limit where a node has no operating limit.
- Columns: the hot and the cold bound of that environment and regime; the highest and
  the lowest repeating-orbit peak with the case that sets each; the two limits; the two
  margins.

An agent that changes the design works against this table. The pass or fail criterion
is the repeating-orbit peaks, not the bounds.

## 4. Inputs

### 4.1 Case file (new)

Today the cases are part of each environment file, with grids (`beta_deg` and `duty`
lists, 24 orientations) and references between cases (`at`, `pick`, `where`).

Decided: the cases move to files of their own, `cases/<name>.json` (schema
`tcs-cases/1`). An environment file describes only the place. An agent changes what is
solved without an edit of the physical data.

Each case is one point. Kinds: `bound_hot`, `bound_cold`, `orbit`, `transient`.

| Field | Kinds | Content |
|---|---|---|
| `id`, `title`, `kind` | all | |
| `environment`, `pose` | all | names of an environment file and a graph pose |
| `attitude` | all, station environments | a station attitude (`XVV_POS`, ...) |
| `orientation` | all, free environments | see below |
| `mode` | bounds | a power mode of the graph, or `off` |
| `beta_search_deg` or `beta_deg` | `bound_hot` | a list, or one value |
| `beta_deg`, `flux`, `schedule`, `duty`, `life` | `orbit`, `transient` | one value each (see section 13, item 17) |
| `like` | `transient` | see below |
| `start`, stop fields, `history` | `transient` | section 3.3 |
| `heatflow` | bounds, `orbit` | `true` writes a heat-flow page |

`like`: the id of an `orbit` case of the same file. The transient takes from it every
point field it does not write itself: environment, pose, attitude or orientation, beta,
flux set, schedule, duty, life. A transient with a set duration can write any of these
except `environment` (for example the schedule `off` for a loss of power; see section
13, item 9). A transient with `until_settled` writes none of them, so its point is the
point of the reference.

Orientation in a free environment (`transfer`, `worksite`): one orientation per case; no
sweep of the 24. It is written so that a reader needs no table:

```json
"orientation": {"x": "ram", "z": "zenith"}
```

The value is the direction, in the local orbital frame, to which the +x and the +z axis
of the site frame point: one of `ram`, `wake`, `starboard`, `port`, `nadir`, `zenith`.
The two must be perpendicular; +y follows from the right-hand rule. These are the 24
orientations of today (`axis_aligned_rotations()` in `tcs/orbit.py`); the report prints
the index 0 to 23 beside the names for comparison with old results. Which orientations
govern `transfer` and `worksite` is work that follows this change.

Example:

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
     "until_settled": {"reference": "imaging_b75"}}
  ]
}
```

The values in this example are placeholders. The cases that govern the design are not
known until the new tool has run.

Removed with this: `steady_sweep` as a case kind, the grids, `pick`
(`min_hot_margin`, `min_cold_margin`), `where`, `at`, `time_charts`, `bars`, and the
`cases`, `bars` and `heatflow` keys of an environment file. The orbit-mean state stays
as the internal start of solve 2 and as a reported column.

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

Decided:

- `study.json` gets `mission_window` (`start` 2028-01-01, `end` 2028-07-31, both days
  included) and `solar_constant_w_per_m2`, default 1361 (the current measured value of
  the total solar irradiance). The tool computes the solar flux from the Earth-Sun
  distance at 12:00 UTC of each day of the window and takes the largest and the smallest
  value:

  ```
  n = days from 2000-01-01 12:00
  g = 357.529 deg + 0.98560028 deg * n
  r = 1.00014 - 0.01671 cos(g) - 0.00014 cos(2 g)      (astronomical units)
  S = S0 / r^2
  ```

  Perihelion (about 4 January 2028) and aphelion (about 4 July 2028) are both inside
  the window. With S0 = 1361 W/m2 the result is 1407.7 and 1316.6 W/m2 (today: 1414 and
  1322). The report's +/- 5 W/m2 for the solar cycle is not included.
- Six flux sets, the three physical pairs of each side, all from the 90 min rows. Each
  set has a `side` (`high` or `low`); the side selects the solar value.

  | Id | Side | Solar | Albedo | OLR W/m2 | Row of the table |
  |---|---|---|---|---|---|
  | `high_albedo` | high | window maximum | 0.31 | 204 | maximum albedo |
  | `high_combined` | high | window maximum | 0.26 | 257 | combined maximum |
  | `high_olr` | high | window maximum | 0.22 | 274 | maximum OLR |
  | `low_albedo` | low | window minimum | 0.16 | 239 | minimum albedo |
  | `low_combined` | low | window minimum | 0.19 | 218 | combined minimum |
  | `low_olr` | low | window minimum | 0.30 | 200 | minimum OLR |

- The 90 min rows are used for the bound cases too. The 24 h rows are less extreme
  (maximum OLR 245 against 274, minimum OLR 210 against 200); a bound solved with them
  would not bracket a repeating orbit solved with a 90 min set.
- A flux set can hold an explicit `solar_w_per_m2`. When it is present it is used in
  place of the computed value. This keeps a flux of zero for a bench case (allowed
  today) and lets a test use the exact values of today.
- The names `hot` and `cold` are no longer flux set names. They belong to the bound
  cases and to the limits.
- Boundary temperatures (`temp_c` of a boundary node in an environment file) are keyed
  by side (`high`, `low`), not by flux set id.
- A bound case solves the three sets of its side. An `orbit` or `transient` case names
  one set.
- Beta is an input of each case. Over a window that contains the June solstice the
  limit is the inclination plus the solar declination: 51.6 + 23.4 = 75 deg. The tool
  does not compute a beta history.

### 4.3 Finishes: the coating axis is removed

Today a surface without a `finish` takes the "swept coating"; `study.json` lists four
coatings, and every case is solved for each coating and each life. A fixed finish has
one absorptance and no life.

Decided:

- The concept of a coating is removed. `study.json` has no `coatings`. Every surface
  names a finish; a surface without one is an ERROR.
- A finish record can hold an absorptance that ages:
  `"absorptance": {"bol": 0.08, "eol": 0.10}`. Both keys are required when the value is
  a map (rule S5). A single number means no change with life. A finish can hold
  `min_temp_c`. The finishes of an environment file use the same record.
- `graphs/baseline.json` gets the finish `silver_teflon_10mil`: absorptance 0.08 (bol)
  and 0.10 (eol), emittance 0.81, minimum temperature -40 C. The values, tag and source
  are those of the `study.json` entry of today.
- All 28 surfaces that have no finish today name it, the faces of the inner cavity
  included (the owner counts them as exterior). The coverage is equal to the swept
  coating of today, which keeps the regression check of section 9 clean.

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
- Rule E5 (INFO) reads `min_temp_c` of the finish. A node with several finishes is
  compared with each of them that has a `min_temp_c`; a finding names the node and the
  finish. E5 is applied to `orbit` and `transient` cases, not to bound cases.
- The AZ-93, AZW/LA-II and Silver Teflon 5 mil values leave `study.json`. They stay in
  `INPUTS.md` and `research/`.

Size: the coating appears in about 40 of the source files and about 30 test files.

Limits that now apply to the main result: Silver Teflon is about 90 percent specular and
the tool treats it as diffuse; it is over the 10 percent specular limit and needs
agreement from NASA through Aegis; the adhesive is rated to -40 C.

### 4.4 Configuration files (new)

Today `numerics` in `study.json` holds ten settings. The tolerances and limits of the
solver are constants in `tcs/solve.py` and in the check rules.

Decided: a folder `thermal_multi_node_sim/configs/` with one file for each part of the
tool. `study.json` keeps the physical inputs only. The defaults are the values of today,
so the results do not change.

| File (schema) | Keys and defaults | Used by |
|---|---|---|
| `geometry.json` (`tcs-config-geometry/1`) | `rays_per_surface` 800000, `ray_seed` 20261125, `visibility_directions` 8000, `visibility_points_per_surface` 576, `chunk_rays` 8192 | The trace. The cache key takes the first four keys; `chunk_rays` does not change the result and is not in the key. `visibility_points_per_surface` must be `36 k^2`. |
| `loads.json` (`tcs-config-loads/1`) | `flux_steps_per_orbit` 1440 | Reference loads of `check`, the hot bound, `orbit`, `transient`. |
| `steady.json` (`tcs-config-steady/1`) | `residual_tol_w` 1e-6, `max_step_k` 30, `max_iterations` 400 | The bound cases and the orbit-mean state. |
| `integrator.json` (`tcs-config-integrator/1`) | `residual_tol_w` 1e-6, `step_tol_k` 1e-10, `max_step_k` 30, `max_iterations_per_step` 40, `max_split_depth` 8, `bdf2_max_step_ratio` 2.0 | The Newton iteration of a time step and BDF2, for `orbit` and `transient`. `bdf2_max_step_ratio` must be at least 1 and below `1 + sqrt(2)`, the stability limit of variable-step BDF2. |
| `orbit.json` (`tcs-config-orbit/1`) | `dt_s` 5, `tol_k` 0.001, `max_orbits` 2000 | The repeating orbit, and the time step of an `until_settled` transient. |
| `transient.json` (`tcs-config-transient/1`) | `dt_s` 15, `settle_tol_k` 0.1, `settle_confirm_orbits` 2, `default_max_orbits` 200 | The transient and its stop rule. |
| `checks.json` (`tcs-config-checks/1`) | `max_back_hit` 0.001 (G5), `geometry_check_tol` 0.01 (G6, G7), `energy_imbalance_max` 1e-3 (E1), `mean_vs_steady_warn_k` 3 (E6), `bound_tol_k` 0.01 (B1) | The check rules. None of these is in the cache key. |

Notes:

- Today one constant serves the steady solve and the time step for `residual_tol_w` and
  for `max_step_k`. `step_tol_k` acts in a time step only. The two files separate them.
- The constants for switches and for machine round-off stay in `tcs/solve.py`.
- Option `--config-dir DIR` on `check`, `run`, `heatflow` and `diff`; default the
  `configs/` folder of the tool. A different set of values is a copy of the folder.
- A run copies the files to `input/configs/` and records the SHA-256 of each in
  `run.json`. Every key has a validation range and a line in the README.
- The integrator places a step on every flux sample where the load changes (about 3.9 s
  at 1440 samples). `orbit.dt_s` and `transient.dt_s` therefore limit the step mostly in
  eclipse. The README will say so.

## 5. Commands and files that change

Every command and every input file changes. This section says how.

### 5.1 Environment files

- `cases`, `bars` and `heatflow` are removed (section 4.1).
- `temp_c` of a boundary node has the keys `high` and `low`. Rule S4
  (`tcs/inputs/validate_cross.py`) checks these two keys, not the flux set ids.
- `reference_loads.flux` names a flux set of the new list (today `hot` in
  `on_facility.json` and `cold` in `transfer.json` and `worksite.json`; with the old names
  `check` fails rule S4).
- New optional key `poses`: the graph poses that can occur in this place (for example
  `["stowed"]` for `transfer` and `worksite`). Left out: every pose of the graph. A case
  that names another pose is an ERROR.

### 5.2 `check`

- `check GRAPH [--cases FILE] [--env a,b] [--config-dir DIR]`.
- Today `poses_used()` (`tcs/resolve/build.py`) takes the poses from the cases of the
  environment and falls back to every graph pose. Without cases in the environment file
  it would trace the `operating` pose in `transfer` and `worksite`, which nothing uses:
  four geometries where three are needed. `check` now traces the poses the environment
  declares (`poses`); with `--cases` it traces only the environments and poses that the
  cases use.
- `resolved/<pose>.json` loses the coating keys of its radiation and reference-load
  parts. The absorbed reference loads keep `bol` and `eol`.

### 5.3 `run`

- `run GRAPH CASES [--config-dir DIR] [--workers N] [--no-cache] [--study FILE] [--out DIR]`.
- It traces and solves only the environments and poses that the cases use. `--env` is
  not an option of `run`.
- Output folder `runs/<graph name>/<cases name>/`, so two case files of one graph do
  not replace each other (section 6).

### 5.4 `heatflow`

- Today it needs `--env`, `--life`, `--case`, `--beta`, takes `--coating`, looks the case
  up in the environment file and writes into `<environment>/<life>/`.
- New: `heatflow GRAPH CASES --case ID [--flux SET]`. It solves that case and the cases
  it refers to, and writes the page into the folder of the case. For a bound case it
  writes one page for each of the three flux sets, or only `--flux`.
- `_bands()` in `tcs/cases/flows.py` uses the orbit-mean loads for every steady point.
  For a bound case it must use the envelope loads (hot) or the Earth infrared loads with
  zero solar and albedo (cold) and the constant power of the mode, or the node energy
  balance of the page does not close.

### 5.5 `plot`

- Today it reads `<environment>/<life>/tables/`, the `cases` and `bars` of the
  environment copies and `quick` of `run.json`; `_graph_copy()` in `tcs/report/plot.py`
  fails when `input/` holds more than one JSON file beside `study.json`.
- New: `plot RUN_DIR` with `RUN_DIR = runs/<graph>/<cases>/`. The inputs have fixed
  names (section 6), and the charts are the three of section 6.

### 5.6 `diff`

- `diff GRAPH_A GRAPH_B [CASES] [--config-dir DIR] [--workers N]`.
- The run variants (`""`, `__steady`, `__quick`) are removed. With `CASES` it compares
  `summary.csv` of `runs/<a>/<cases>/` and `runs/<b>/<cases>/` when both exist.
- `summary.csv` rows are matched by (environment, case, flux set, node), not by
  (environment, life, case, coating, node).
- The resolved files are compared without coating keys.
- Today `diff` runs its check with one worker and ignores `--workers`; it now passes
  `--workers` and `--config-dir` on.

### 5.7 `fmt`

- It knows the schemas `tcs-cases/1` and `tcs-config-*/1`.
- Key order `high`, `low` in place of `hot`, `cold`.
- The new keys: `side`, `mission_window`, `solar_constant_w_per_m2`, `poses`, `like`,
  `until_settled`, `beta_search_deg`, `orientation`, the absorptance map.

### 5.8 State files

- Schema `tcs-state/2`: `schema`, `graph`, `graph_sha256`, `environment`, `case`, `life`,
  and `temps_c` as a flat map node to temperature. `coating_life`, `point`, `at` and the
  coating level of `temps_c` are removed.
- Rule I1 checks the new schema. A `tcs-state/1` file is rejected with a message that
  says so.

### 5.9 Limits

- `tcs/report/limits.py` selects survival limits when the schedule is `off`. It must do
  the same for a bound case whose `mode` is `off`.

## 6. Outputs

```
runs/<graph>/
  validation.md  view.html              written by check
  <environment>/resolved/<pose>.json    written by check
  <cases>/
    run.json                            hashes of every input, seconds per phase
    input/graph.json  study.json  cases.json  environments/  configs/
    summary.csv  margins.csv
    cases/<case id>/
      history.csv        orbit: the last orbit; transient: only with "history": true
      peaks.csv          transient: per orbit and node
      state.json         orbit and transient: the end state
      flows.csv  heatflow*.html         when the case asks for a page
      charts/*.png
```

(See section 13, items 1, 5, 7, 11, 13 and 18 for the tree as built.)

- `summary.csv` (see section 13, item 2): one row per case, flux set and node. An
  `orbit` or `transient` case has one flux set. A bound case has three rows per node,
  one per flux set. For a hot bound each row also gives the envelope load of the node
  and the beta and orbit angle at which it occurs; the two load totals of section 3.1
  are in `run.json`.
- `margins.csv`: section 3.4. Its bound columns hold, per node, the highest (hot) or
  lowest (cold) of the three flux sets.
- Charts: (a) per node, the bounds and the repeating-orbit range against the limits, one
  panel per regime; (b) temperature against time over the repeating orbit; (c) per-orbit
  peaks against orbit number with the reference peaks and the tolerance band.
- `validation.md` and `view.html` stay; the coating table and the coating selector are
  removed.
- `run.json` adds the seconds of each phase (trace, solve, report; see section 13,
  item 7). Today it records
  only the total, so a slow run cannot be attributed.
- A run writes a temporary folder and swaps `<cases>/` in, as today for the run folder.

## 7. Removed

| Item | Reason |
|---|---|
| `--quick` | The owner wants full accuracy only. It also saved little: 192 s against 406 s. |
| `--steady` | Orbit-mean sweeps are no longer a case kind. |
| `--only`, `--env` on `run` | A case file lists exactly what to solve. |
| `--life`, `--coating` | Life is a field of a case; there is no coating. |
| Sweeps over beta, duty and 24 orientations | One point per case. |
| `pick`, `where`, `at` | No grid to pick from. A transient names its reference case. |
| The coating comparison bar chart | No coatings to compare. |
| Three of the four coatings | Section 4.3. |
| `numerics` of `study.json` | Section 4.4. |

## 8. Not changed

- The physics: the radiation network, the Sun, albedo and Earth infrared loads, the
  eclipse model, the sky regions.
- The solver algorithms: Newton for a steady state, variable-step BDF2 in time, orbit
  after orbit for the repeating orbit. `tcs/solve.py` changes in two ways only: its
  constants become parameters, and the orbit loop gets the stop rule and the per-orbit
  values of section 3.3. The README of today lists "changes to the solver" as left out
  on purpose; this is a deliberate exception.
- The geometry trace, its accuracy settings and its cache key. Its speed is the subject
  of the companion specification.
- The graph file format apart from finishes; the physical content of the three
  environment files.

## 9. Verification

| Check | Criterion |
|---|---|
| Regression | Before the coating axis is removed, the results of `silver_teflon_10mil` are recorded for a few repeating-orbit points. After the change an `orbit` case at the same point gives the same temperatures to 1e-6 K. The test uses a flux set with the explicit solar value and the albedo and OLR of today (1414, 0.31, 274; 1322, 0.16, 200). |
| Bracket | For a small network with random loads over an orbit, the hot bound is at or above and the cold bound at or below the repeating orbit on every node at every time. |
| Envelope | The envelope load of each node is equal to the largest per-sample load in a test with a known answer, with the eclipse-edge weight of section 3.1. A cold bound has no solar and no albedo load on any node. |
| Rule B1 | Section 3.1. A finding is an ERROR. |
| Solar equation | With S0 = 1361 W/m2 and the window of section 4.2 the tool gives 1407.7 and 1316.6 W/m2; with 1367, 1413.9 and 1322.4. |
| Settling | A transient that starts at the end state of its reference orbit settles in the first orbits. A transient from a uniform start settles to the same peaks within the tolerance. |
| Per-orbit values | The energy balance, the largest rates and the mount flow of a run without full history are equal to the values from its full history. |
| Energy | Rules E1 to E4 as today; the balance of a bound case uses the loads of the bound. |
| Gates | `ruff check`, `ruff format --check`, `mypy` and `pytest` of this folder pass. |

## 10. Run time

Measured, README, 4-core machine: geometry trace about 550 s when not cached; all solves,
tables and charts 406 s with the trace cached. Measured, owner's laptop, 16 workers,
nothing cached: 1349 s in total; the file does not split it.

Estimates made before the implementation, not measured: one orbit of integration costs
at most about 0.3 s on one core (from the 406 s and the solve counts). One
repeating-orbit case is then a few seconds; a settling run of 50 orbits about 15 s; a
bound case milliseconds. The solves of a case file of ten to twenty cases are well under
a minute. The estimate of a bound case was wrong: a hot bound needs the incident
loads at each beta of its search and for each flux set, and as first built it took
seconds, not milliseconds (`speedup_spec.md` section 3).

Measured with the tool as it is now, after the change of `speedup_spec.md` (desktop,
12 cores, Linux, compiled kernels; `../README.md` "Run times" has the full table): the
19 cases of `cases/baseline.json` take 4.56 s on one core; a hot bound 0.7 s to 0.8 s;
the 7 `orbit` cases 0.65 s together; the 72 h transient 0.48 s. A `run --no-charts` of
the baseline takes 9.3 s with the geometry not cached (trace phase 4.2 s, solve 4.1 s)
and 6.8 s with the geometry cached. The trace is no longer the cost that dominates a
design change that moves a surface. Changes of finishes, conductances, masses, power,
schedules, boundary temperatures and flux sets reuse the cached trace.

## 11. Decisions made by the owner

| Decision | Value |
|---|---|
| Purpose of the tool | A thermal simulation for design work, not a coating trade. |
| Workflow | Bounds, then the repeating orbit, then a transient until the repeating orbit is reached. |
| Bound cases | A strict bracket from per-node envelope loads (section 3.1). No switches are planned. |
| Role of the bounds | Checks of the analysis; not design criteria. |
| Margins | By environment and regime (operating, survival). |
| Flux sets | The three physical pairs per side, 90 min rows; six sets. |
| Solar constant | 1361 W/m2, a value of `study.json`. |
| Mission window | 2028-01-01 to 2028-07-31. |
| Finish | Silver Teflon 10 mil on all 28 surfaces that take the coating today; the coating concept is removed; BOL and EOL stay. A backup finish is switched by hand. |
| Runs | Single points in case files of their own; agents decide what is run. |
| Free environments | One explicit orientation per case; no sweep. |
| Accuracy | Full accuracy only; no quick mode. |
| Settle tolerance | 0.1 K. |
| Numerical settings | One configuration file per part of the tool, in `configs/`. |
| Geometry speed | A separate change; step 1 (a process pool over surfaces) now, later steps after a measurement. The later decisions are in `speedup_spec.md` section 2; the process pool over surfaces was not made (its section 11). |

## 12. Open points

1. The pair 0.30 / 200. `research/reviews/orbital_heating_review.md` marks the 0.30 as
   a doubtful digit of a scanned table (effect about 1 K). To check against a clean copy
   of NASA/TM-2001-211221 or the table in Gilmore. Tracked; it does not block the work.
2. Orientations that govern `transfer` and `worksite`. Work that follows this change.
3. Comparison with other spacecraft. A bound from envelope loads is not a state that
   other analyses report. Which quantities are wanted for a comparison (for example the
   load totals of section 3.1, or an equivalent sink temperature per face)? A fact for
   this point (section 13, item 16): the hot bound of the installed baseline is far
   above the repeating orbit (34 K or more on `on_facility` in the full-accuracy run).
4. Specular Silver Teflon. The diffuse treatment is now a limit of the main result,
   not of one candidate.
5. Documents. `design/DESIGN.md` (revision 5) specifies the coating trade. Options: a
   new revision of that file, or this document replaces the parts it changes.

## 13. Amendments made during implementation

The tool was built from revision 2 of this document. Where the implementation differs from
it, or settles a point that it left open, the entry below says what was built. The code
and `README.md` describe the result.

1. Chart (a). Section 6 had no place for it. It is one file per environment:
   `runs/<graph>/<cases>/charts/margins_<environment>.png`. Charts (b) and (c) are
   `cases/<case id>/charts/history.png` and `peaks.png`, drawn where the table exists.
2. `summary.csv`. Section 6 gave no column list. The file carries the point of each case
   (`pose`, `attitude`, `orientation`, `orientation_index`, `beta_deg`, `schedule`,
   `duty`, `mode`, `regime`, `life`). The columns: `environment, case, kind, regime,
   flux, life, pose, attitude, orientation, orientation_index, beta_deg, schedule, duty,
   mode, node, t_max_c, t_min_c, t_mean_c, t_orbit_mean_c, max_rate_c_per_min,
   limit_cold_c, limit_hot_c, margin_cold_k, margin_hot_k, converged, orbits,
   settle_orbit, settle_time_h, energy_imbalance, q_mount_mean_w, q_mount_max_w,
   envelope_load_w, envelope_beta_deg, envelope_angle_deg`. A cell that does not apply
   to a kind is empty. The margin cells of a bound row are empty: a bound is not a pass
   or fail criterion.
3. `state_file`. Section 3.3 did not say how a relative path is read. A relative path is
   relative to the folder of the case file.
4. Set-duration transient. Section 3.3 did not say how it is integrated. It is
   integrated orbit by orbit (whole orbits, then the part orbit that remains). The result
   is equal to one long integration to rounding when the load has a kink at orbit noon.
5. Findings of the cases. Section 6 did not name a file for them. They are written to
   `runs/<graph>/<cases>/findings.md` (rules I1, E1 to E8, B1). An I1 ERROR stops the run
   before the solve; it is then listed in `validation.md` of `runs/<graph>/`.
6. The WARN of section 3.3 for an `until_settled` run that reaches `max_orbits` has the
   rule id E8.
7. Schemas. The resolved file is `tcs-resolved/2`: it adds `totals.area_m2`, and its
   `numerics` block uses the key names of `geometry.json` (and the cache key). The view
   page data is `tcs-view/2`. `run.json` is `tcs-run/2` with the keys `schema, graph,
   cases, study, environments, configs, tool_sha256, workers, started, finished, seconds,
   geometry, solved, findings, case_results, bound_loads`. In it `cases` is the case file
   (name, file, SHA-256) and the list of case results is `case_results`. `seconds` holds
   `total`, `trace`, `solve` and `report`. `bound_loads` holds, for each hot bound and
   flux set, the two load totals of section 3.1 (`envelope_total_w`,
   `instant_total_w`). The change of `speedup_spec.md` made `run.json` `tcs-run/3`: it
   adds `solve_processes`, `kernels` (`solve`, `trace`) and `charts_drawn`.
8. Rules O2 and O4 of `DESIGN.md` 5.14 are removed. A surface without a finish is a
   missing key (S2), not O2. O4 (the coating table) has no subject.
9. `like`. Section 4.1 said that a transient takes every point field it does not write.
   A transient that writes its own `schedule` does not take `duty` from its `like` case:
   a duty belongs to the schedule it was written for.
10. Rule B1, details that section 3.1 left open. An INFO finding (a comparison not made)
    is given only for a bound and a case of the same environment and pose; another pair
    gives nothing. Each flux set of the bound that dominates the case is compared on its
    own. For a transient the peaks are the largest and the smallest temperature of the
    run, and each flux set is compared only when the start state is inside that bound;
    one INFO names the flux sets where it is not.
11. A case file whose `name` is the name of an environment is refused by `run` (exit code
    2): its run folder `runs/<graph>/<name>/` would be the folder of the resolved files of
    that environment.
12. A `max_orbits` below `transient.settle_confirm_orbits` can never settle. It is rule
    S5.
13. Heat-flow files. Of a bound case: one pair per flux set, `flows_<flux>.csv` and
    `heatflow_<flux>.html`. Of an `orbit` case: `flows.csv` and `heatflow.html`. Both in
    `cases/<case id>/`. `heatflow` takes a bound or an `orbit` case only. Its
    `--workers` defaulted to 1; since the change of `speedup_spec.md` it has the default
    of the other commands (item 14).
14. `--workers`. `check` first accepted `--workers` for a uniform command line only; the
    trace ran in one process. Since the change of `speedup_spec.md`, `--workers` is the
    number of trace threads in `check`, `run`, `heatflow` and `diff`; `run` and
    `heatflow` also use it as the size of the solve pool, which they start only when
    they solve 20 cases or more and `--workers` is above 1. The default is the
    environment variable `TCS_WORKERS`, else half the logical processors, at least 1.
15. Orientation. The orientation of a free environment in the installed case file
    `cases/baseline.json` is `{"x": "ram", "z": "nadir"}`, index 0, the identity, as a
    placeholder (open point 2). The LVLH convention of the tool is +x ram, +y starboard,
    +z nadir.
16. Hot bound of the installed baseline. In the full-accuracy run of the installed case
    file (2026-12-02, `margins.csv`), the hot bound of `on_facility` in the operating
    regime is 34 K to 48 K above the highest repeating-orbit peak of each node, and the
    cold bound is 5 K to 7 K below the lowest peak. The envelope loads sum to 36.4 W
    against 26.4 W for the largest total load of a single instant (flux set
    `high_combined`), and the bound has the constant power of the imaging mode. Rule B1
    reports no violation. The bracket holds, but the hot bound is loose. This bears on
    open point 3.
17. `duty`. Section 4.1 lists one value for each point field. `duty` is optional: left
    out, the case takes the duty of its schedule. A `constant` schedule takes no duty
    (S5).
18. Case folders of bound cases. The tree of section 6 shows the same folder for every
    case. A bound case writes no file of its own in `cases/<case id>/` except the
    heat-flow files; its results are rows of `summary.csv`.
19. Provenance and descriptions. A case may carry `tag`, `src` and `note`. A case file
    has an optional `description`; each configuration file has a `description`. The
    configuration files hold no other key than those of section 4.4.
20. Exit code of `run`. It is 1 when any ERROR finding exists; a run that has solved
    still writes its results, and `findings.md` lists the ERROR of a case. It is 2 when
    the new folder cannot be swapped in, or for the name clash of item 11.
21. Folder name. The owner renamed the folder from `thermal_coating_study/` to
    `thermal_multi_node_sim/` on 2026-12-02, after the implementation. The paths of this
    document use the new name. The package name `tcs` and the schema ids (`tcs-...`)
    are not changed.
