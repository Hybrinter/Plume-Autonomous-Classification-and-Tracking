# Thermal Simulation of the Payload

`thermal.py` is a lumped-parameter thermal simulation of the payload for design work. An
agent or the owner calls it many times while the design changes. It reads a graph file
(the payload: nodes, masses, power, limits, surfaces, finishes, conductors), environment
files (where the payload is: near surfaces, blocked sky regions, boundary temperatures,
the mount), `study.json` (orbit, solar constant, mission window, flux sets, schedules), a
case file (the points to solve) and the configuration files of `configs/` (every
numerical setting). It traces view factors and visibility, builds the radiation network,
solves the cases and writes tables, charts and HTML pages.

The goal of a design change is that the largest and the smallest temperature of every
node stay inside the limits of that node. The tool does not score, rank or choose designs.

The folder is standalone. It imports nothing from the rest of the repository and is not
part of the repository gates. Until 2026-12-02 the folder had the name
`thermal_coating_study`, from its first use, a coating trade study (closed on
2026-12-01). The package keeps its short name `tcs`, and the schema ids keep the prefix
`tcs-`.

## Read first

- `cases/README.md`: the case file format.
- `graphs/README.md`: the graph file format and the rules for an agent that edits a graph.
- `environments/README.md`: the environment file format.
- `INPUTS.md`: the record of every input that was stated or researched. Section 12 says
  which file and key now holds each value.
- `design/thermal_sim_redesign_spec.md`: the specification of the tool as it is now;
  section 13 lists where the implementation differs from it.
- `design/DESIGN.md`: the specification of the coating trade study. The redesign
  specification replaces the parts it changes (a notice at its top lists them).
- `research/`: research notes; `research/reviews/` holds independent checks of them.

## The three solves

1. Bound cases (`bound_hot`, `bound_cold`). A steady state with constant loads that are at
   least (hot) or at most (cold) the loads of every instant of the orbit. The network has
   conduction and radiation links only, so a hot bound is at or above, and a cold bound at
   or below, every repeating orbit of the same configuration. The bounds are checks of the
   analysis (rule B1), not design criteria. The payload never reaches them in orbit.
2. Repeating orbit (`orbit`). The temperature history over one orbit that repeats exactly
   on the next orbit. Its peaks are the design numbers.
3. Transient (`transient`). A run from a start state, orbit by orbit. It stops after a set
   duration or when it has settled on the peaks of an `orbit` case. It gives the time to
   reach the repeating orbit, a second check of its peaks, and end states for chained
   runs.

The designer reads `margins.csv` of a run: per environment, regime and node, the hot and
the cold bound, the highest and the lowest repeating-orbit peak with the case that sets
each, the two limits and the two margins. The pass or fail criterion is the
repeating-orbit peaks.

## Commands

Run every command from the repository root. In PowerShell, write the same commands on
one line.

| Command | Does | Writes |
|---|---|---|
| `check GRAPH` | load, validate, trace (cached), resolve | `runs/<graph>/validation.md`, `view.html`, `<environment>/resolved/`; exit code 1 on an ERROR |
| `run GRAPH CASES` | `check` for the environments and poses of the cases, then solve the cases, print the smallest margins, write tables, state files and charts | `runs/<graph>/<cases>/` |
| `plot RUN_DIR` | redraw the charts from the tables of a run; it does not solve | `charts/` of the run and of each case |
| `heatflow GRAPH CASES --case ID` | solve one case and the cases it refers to, and write its heat-flow page | the folder of the case |
| `diff GRAPH_A GRAPH_B [CASES]` | compare two graphs: records, resolved graphs, then `summary.csv` when both have run with `CASES` | terminal and `runs/<b>/diff_against_<a>.md` |
| `fmt FILE...` | rewrite graph, environment, study, case or configuration files in the canonical layout; `--check` only reports | the files |

One example each:

```
uv run python thermal_multi_node_sim/thermal.py check thermal_multi_node_sim/graphs/baseline.json
uv run python thermal_multi_node_sim/thermal.py run thermal_multi_node_sim/graphs/baseline.json thermal_multi_node_sim/cases/baseline.json
uv run python thermal_multi_node_sim/thermal.py plot thermal_multi_node_sim/runs/baseline/baseline
uv run python thermal_multi_node_sim/thermal.py heatflow thermal_multi_node_sim/graphs/baseline.json thermal_multi_node_sim/cases/baseline.json --case of_hot_bound --flux high_combined
uv run python thermal_multi_node_sim/thermal.py diff thermal_multi_node_sim/graphs/baseline.json thermal_multi_node_sim/graphs/<new name>.json thermal_multi_node_sim/cases/baseline.json
uv run python thermal_multi_node_sim/thermal.py fmt thermal_multi_node_sim/cases/baseline.json --check
```

The `diff` line needs a second graph (step 1 of "How to make a design change").

Options:

| Option | Commands | Effect |
|---|---|---|
| `--config-dir DIR` | `check`, `run`, `heatflow`, `diff` | the configuration folder (default `configs/` of this folder). A different set of values is a copy of the folder |
| `--study FILE` | `check`, `run`, `heatflow`, `diff` | the study file (default `study.json` of this folder) |
| `--out DIR` | `check`, `run`, `heatflow`, `diff` | the output folder (default `runs/` of this folder) |
| `--workers N` | `check`, `run`, `heatflow`, `diff` | trace threads; `run` and `heatflow` also use it as the size of the solve pool (see "Solve in this process or in a pool"). Default: `TCS_WORKERS`, else half the logical processors, at least 1 |
| `--no-cache` | `check`, `run`, `heatflow`, `diff` | do not read or write the geometry cache |
| `--no-charts` | `run` | write every table, state file and finding, and no chart; `plot` draws the charts later |
| `--cases FILE` | `check` | load only the environments the cases name and trace only the (environment, pose) pairs they use |
| `--env a,b` | `check` | only these environments (with `--cases`: only these of the traced pairs) |
| `--flux SET` | `heatflow` | one flux set of a bound case (default: each of the three) |
| `--all-nodes` | `plot` | a chart panel for every node, not only the nodes with a limit |
| `--check` | `fmt` | report only; exit code 1 when a file is not canonical |

Without `--cases`, `check` traces, per environment of `environments/` (or of `--env`),
the poses the environment declares (`poses`), else every pose of the graph. `run` traces
only the (environment, pose) pairs of its cases; it has no `--env`.

Environment variables:

- `TCS_WORKERS`: the default of `--workers`. It must be a whole number of at least 1;
  another value is ignored.
- `TCS_NO_NUMBA`: with the value `1` the tool does not import Numba and runs the numpy
  kernels (see "Compiled kernels").
- `thermal.py` sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to 1
  when they are not set. The tool makes its own threads and processes.

`run` exit codes: 1 when any ERROR finding exists (the results of a solved run are still
written), 2 when the new run folder cannot be swapped in or the case file has the name of
an environment of the run, else 0.

After the solves, `run` prints a block of at most 12 lines: per environment and regime,
the smallest hot margin and the smallest cold margin, each with its node and the case
that sets the peak. The values are the cells of `margins.csv`. When the groups do not fit
in 12 lines, the block shows the tightest groups, and its last line says how many more
are in `margins.csv`. The block is printed before the heat-flow pages and the charts are
written.

Solve in this process or in a pool: `run` solves the cases in its own process when the
case file has fewer than 20 cases or `--workers` is 1. Else it solves them in a pool of
`--workers` processes. `heatflow` applies the same rule to the cases it solves (the case
and the cases it refers to). The results do not depend on which is used. The threshold of
20 cases is where the pool became faster than one process on the desktop (see "Run
times").

`heatflow` takes a bound or an `orbit` case. It traces the (environment, pose) pairs of
that case and of the cases it refers to, solves them and writes into
`runs/<graph>/<cases>/cases/<id>/`: for an `orbit` case `flows.csv` and `heatflow.html`;
for a bound case one pair `flows_<flux>.csv`, `heatflow_<flux>.html` for each flux set
of its side, or only for `--flux`. Other files of the run folder stay as they are. Its
`--workers` has the same default as in the other commands. A case with
`"heatflow": true` gets the same files from `run`.

Gates of this folder:

```
uv run ruff check thermal_multi_node_sim/tcs thermal_multi_node_sim/tests thermal_multi_node_sim/thermal.py
uv run ruff format --check thermal_multi_node_sim/tcs thermal_multi_node_sim/tests thermal_multi_node_sim/thermal.py
uv run mypy thermal_multi_node_sim/tcs thermal_multi_node_sim/thermal.py
uv run pytest -c thermal_multi_node_sim/pytest.ini thermal_multi_node_sim/tests -q
```

## Inputs

### Graph and environments

A graph file is one configuration of the payload (`graphs/README.md`). Every surface
names a finish. A finish has a solar absorptance (one number, or `{"bol": x, "eol": y}`
for a finish that ages), an infrared emittance and an optional `min_temp_c`. In
`graphs/baseline.json` Silver Teflon tape 10 mil (`silver_teflon_10mil`) is the finish of
the radiating surfaces.

An environment file is one place: `on_facility` (station attitudes), `transfer` and
`worksite` (free orientation, pose `stowed` only). See `environments/README.md`.

### Study

`study.json` holds what is the same for every payload and environment:

- `orbit`: altitude and the albedo correction.
- `solar_constant_w_per_m2` (1361 W/m2) and `mission_window` (2028-01-01 to 2028-07-31,
  both days included). The tool computes the solar flux S at 12:00 UTC of each day of
  the window from the Earth-Sun distance:

  ```
  n = days from 2000-01-01 12:00
  g = 357.529 deg + 0.98560028 deg * n
  r = 1.00014 - 0.01671 cos(g) - 0.00014 cos(2 g)      (astronomical units)
  S = S0 / r^2
  ```

  The `high` side takes the largest and the `low` side the smallest value of the window:
  1407.7 and 1316.6 W/m2 for S0 = 1361 W/m2.
- `flux_sets`: six sets, each with a `side`, an `albedo` and an `olr_w_per_m2`:
  `high_albedo` (0.31, 204), `high_combined` (0.26, 257), `high_olr` (0.22, 274),
  `low_albedo` (0.16, 239), `low_combined` (0.19, 218), `low_olr` (0.30, 200). These are
  the physical pairs of the 90 min rows of NASA/TM-2001-211221 Table 4.2.3-2. A set can
  hold an explicit `solar_w_per_m2`, which replaces the computed value (0 for a bench
  case). The side also selects the boundary temperatures (`temp_c.high`, `temp_c.low`).
- `space_temp_k`, `guideline_c` (drawn on the charts) and the power `schedules`
  (`constant`, or `noon_window`: one imaging window per orbit centred on orbit noon,
  `duty` times the period long, clipped to the sunlit arc).

### Cases

A case file `cases/<name>.json` (schema `tcs-cases/1`) lists the cases; each case is one
point. `cases/README.md` gives every field. In short:

- Kinds: `bound_hot`, `bound_cold`, `orbit`, `transient`.
- Every case: `id`, `title`, `kind`, `environment`, `pose`, and `attitude` (station
  environments: `XVV_POS`, `XVV_NEG`, `YVV_POS`, `YVV_NEG`) or `orientation` (free
  environments).
- Bounds: `mode` (a power mode or `off`); a hot bound also `beta_search_deg` (a list) or
  `beta_deg`. A bound is solved for each of the three flux sets of its side.
- `orbit`: `beta_deg`, `flux`, `schedule`, `duty` (optional), `life` (`bol` or `eol`).
- `transient`: the point fields of an `orbit` case, or `like` (an `orbit` case whose
  point it takes); a `start` (`uniform_c`, `state_file` with `default_c`, or `end_of` a
  case); a stop (`duration_h`, `duration_orbits`, or `until_settled` with a `reference`
  `orbit` case and an optional `max_orbits`); `history` (`true` writes the full history).
- `heatflow: true` (bounds and `orbit`) asks for a heat-flow page.
- Orientation: `{"x": "ram", "z": "nadir"}` names the directions in the local orbital
  frame to which the +x and the +z axis of the site frame point: `ram`, `wake`,
  `starboard`, `port`, `nadir`, `zenith`. The LVLH frame of the tool is +x ram, +y
  starboard, +z nadir.

Order of the solves: the bound and `orbit` cases first, then the transients in the order
of their references (`end_of`, `until_settled.reference`).

### Configuration files

`configs/` holds seven files, one per part of the tool. Every key is required; the code
holds no defaults. A run copies the files to `input/configs/` and records the SHA-256 of
each in `run.json`. A value outside its range is rule S5.

| File | Key | Default | Allowed | What it does |
|---|---|---|---|---|
| `geometry.json` | `rays_per_surface` | 800000 | whole number >= 1 | rays of the view-factor trace per emitting surface |
| | `ray_seed` | 20261125 | whole number >= 0 | seed of the ray generator |
| | `visibility_directions` | 8000 | whole number >= 1 | directions of the sky visibility map |
| | `visibility_points_per_surface` | 576 | 36 k^2, k >= 1 (36, 144, 324, 576, ...) | sample points per surface of the visibility map |
| | `chunk_rays` | 8192 | whole number >= 1 | rays per batch; does not change the result |
| `loads.json` | `flux_steps_per_orbit` | 1440 | whole number >= 1 | flux samples per orbit (reference loads, bounds, `orbit`, `transient`) |
| `steady.json` | `residual_tol_w` | 1e-6 | above 0 | largest node residual of a converged steady state, W (bounds, orbit-mean state) |
| | `max_step_k` | 30 | above 0 | largest change of a node temperature per Newton iteration, K |
| | `max_iterations` | 400 | whole number >= 1 | Newton iteration limit |
| `integrator.json` | `residual_tol_w` | 1e-6 | above 0 | largest node residual of a converged time step, W |
| | `step_tol_k` | 1e-10 | above 0 | a Newton update below this ends a time step as converged, K |
| | `max_step_k` | 30 | above 0 | largest change of a node temperature per Newton iteration, K |
| | `max_iterations_per_step` | 40 | whole number >= 1 | Newton iteration limit of one time step |
| | `max_split_depth` | 8 | whole number >= 1 | how often a failed time step is halved before an error |
| | `bdf2_max_step_ratio` | 2.0 | >= 1 and < 1 + sqrt(2) | largest ratio of two time steps that still uses BDF2 (else backward Euler); 1 + sqrt(2) is the stability limit of variable-step BDF2 |
| `orbit.json` | `dt_s` | 5 | above 0 | largest time step of the repeating orbit and of an `until_settled` transient, s |
| | `tol_k` | 0.001 | above 0 | the repeating orbit stops when its estimated distance from the repeating state is below this, K |
| | `max_orbits` | 2000 | whole number >= 1 | orbit limit of the repeating orbit |
| `transient.json` | `dt_s` | 15 | above 0 | largest time step of a set-duration transient, s |
| | `settle_tol_k` | 0.1 | above 0 | settle tolerance on the peaks of each node, K |
| | `settle_confirm_orbits` | 2 | whole number >= 1 | consecutive orbits inside the tolerance before an `until_settled` run stops |
| | `default_max_orbits` | 200 | whole number >= 1 | `max_orbits` of an `until_settled` case that gives none |
| `checks.json` | `max_back_hit` | 0.001 | above 0, at most 1 | largest fraction of the rays of a surface that hit a back face (G5) |
| | `geometry_check_tol` | 0.01 | above 0, at most 1 | largest view-factor correction (G6) and escaped-fraction difference (G7) |
| | `energy_imbalance_max` | 0.001 | above 0, at most 1 | largest relative energy imbalance (E1) |
| | `mean_vs_steady_warn_k` | 3 | above 0 | largest difference of the orbit time mean from the orbit-mean state (E6), K |
| | `bound_tol_k` | 0.01 | above 0 | tolerance of the bound bracket (B1), K |

Notes:

- The integrator places a time step on every flux sample where the load changes (about
  3.9 s apart at 1440 samples). `orbit.dt_s` and `transient.dt_s` therefore limit the
  step mostly in eclipse.
- The geometry cache key takes the first four keys of `geometry.json` only. `chunk_rays`
  and the keys of the other six files are not in the key.

## Outputs

```
runs/<graph>/
  validation.md  view.html               written by check (and by run)
  <environment>/resolved/<pose>.json     resolved graph; <pose>.view_factors.csv
  <cases>/                               written by run
    run.json
    findings.md
    input/graph.json  study.json  cases.json  environments/<name>.json  configs/
    summary.csv  margins.csv
    charts/margins_<environment>.png
    cases/<case id>/
      history.csv       orbit: the last orbit; transient: only with "history": true
      peaks.csv         transient: per orbit and node
      state.json        orbit and transient: the end state
      flows*.csv  heatflow*.html          when the case asks for a page
      charts/history.png  charts/peaks.png
```

A bound case writes no file of its own in `cases/<case id>/` except the heat-flow
files; its rows are in `summary.csv`. `run --no-charts` writes the same folder without
the charts (`*.png`); `plot RUN_DIR` draws them later.

`summary.csv`: one row per case, flux set and node (a bound case has one row per flux
set of its side). Columns: `environment, case, kind, regime, flux, life, pose, attitude,
orientation, orientation_index, beta_deg, schedule, duty, mode, node, t_max_c, t_min_c,
t_mean_c, t_orbit_mean_c, max_rate_c_per_min, limit_cold_c, limit_hot_c, margin_cold_k,
margin_hot_k, converged, orbits, settle_orbit, settle_time_h, energy_imbalance,
q_mount_mean_w, q_mount_max_w, envelope_load_w, envelope_beta_deg, envelope_angle_deg`.
A cell that does not apply to a kind is empty. A bound row gives its temperature as
`t_max_c` and `t_min_c` and leaves the margins empty; a hot bound row gives the envelope
load of the node and the beta and orbit angle where it occurs. The regime is `survival`
when the schedule (or the mode of a bound) is `off`, else `operating`.

`margins.csv`: one row per environment, regime and node. Columns: `environment, regime,
node, bound_hot_c, bound_cold_c, peak_max_c, peak_max_case, peak_min_c, peak_min_case,
limit_cold_c, limit_hot_c, margin_cold_k, margin_hot_k`. The bound columns are the
highest hot and the lowest cold bound over the bound cases and their flux sets. The peaks
come from the `orbit` cases only. The limits are those of the regime: survival limits in
the `survival` regime; operating limits in the `operating` regime, with the survival
limit where a node has no operating limit. `margin_hot_k = limit_hot_c - peak_max_c`,
`margin_cold_k = peak_min_c - limit_cold_c`.

`peaks.csv` (transient): `orbit, node, t_max_c, t_min_c, d_max_k, d_min_k, settled`. One
row per orbit and node; a last part orbit is a row. The distances to the reference peaks
and `settled` are written for `until_settled` only.

`history.csv`: `t_s, sunlit, mode`, then one column per node in deg C (payload nodes,
then environment diffusion nodes). For an orbit `t_s` runs from orbit noon over one
period.

`run.json` (`tcs-run/3`): the name, file and SHA-256 of the graph, the case file
(`cases`), the study, each environment and each configuration file; the SHA-256 of the
tool sources; the workers; `solve_processes` (1 when the cases were solved in the main
process, else the size of the pool); `kernels` with `solve` and `trace`, each `compiled`
or `numpy` (`solve` is the kernel of the main process); start and end time; the seconds
of each phase (`total`, `trace`, `solve`, `report`; `trace` covers the trace, the
resolve and the check pages); whether the geometry was traced or read from the cache;
the number of solved cases per kind; the finding counts; `case_results` (per case:
status, orbits, how a transient stopped, its settling orbit and time); `bound_loads` (per
hot bound and flux set: the sum of the envelope loads and the largest total load of a
single instant); `charts_drawn` (false for `run --no-charts`).

Charts: `charts/margins_<environment>.png` (per node the bounds and the repeating-orbit
range against the limits, one panel per regime); in each case folder with a
`history.csv`, `charts/history.png` (temperature against time; for an `orbit` case over
the repeating orbit); in each case folder with a `peaks.csv`, `charts/peaks.png` (peaks
against orbit number, with the reference peaks and the tolerance band of an
`until_settled` run).

`findings.md`: the findings of the cases (rules I1, E1 to E8, B1), ERROR first. The
input and geometry findings are in `validation.md` of `runs/<graph>/`. An I1 ERROR stops
the run before the solve and is listed in `validation.md`.

State files (`state.json`, schema `tcs-state/2`): `schema, graph, graph_sha256,
environment, case, life, temps_c`; `temps_c` maps every diffusion node to deg C. To chain
runs, start a transient of another case file with
`{"state_file": "../runs/baseline/baseline/cases/tr_off_cold/state.json", "default_c": 20.0}`.
A relative path is relative to the folder of the case file. Nodes are matched by name; a
node the file does not hold takes `default_c`. A file of any other schema is refused.

A run writes a temporary folder and then swaps it in. If a file of the old run is locked
(for example a CSV open in a spreadsheet), the swap stops and the old run stays as it was.

Two runs of one graph and case file at the same time are safe. Each run writes its own
temporary folder; its name holds the process id and a random part. Both runs end
complete, and the run that swaps in last is the one in the folder. A swap that fails
(another run moved the folder, or a file is locked) is tried again for up to 3 s; a run
whose swap still fails ends with exit code 2. At its start a run removes the temporary
and moved-aside folders that crashed runs left. It keeps a folder of a process that is
alive, and a folder whose process it cannot test; it reports the folders that it keeps.

## Check rules

Each finding has a rule id, a severity (ERROR, WARN, INFO), the object and a sentence that
says what to do. `run` does not solve with an input, geometry or I1 ERROR.

Inputs (every command that loads files):

| Id | Rule | Severity |
|---|---|---|
| S1 | The file reads and is valid JSON; no key twice in one object | ERROR |
| S2 | No unknown key; required keys present (every surface has a `finish`); types right | ERROR |
| S3 | Ids well formed and unique; reserved names not used | ERROR |
| S4 | Every reference resolves: nodes, materials, finishes, `masked_by`, poses, modes, schedules, flux sets, `temp_c` keys `high` and `low`, the cases named by `like`, `end_of` and `until_settled` (same point, same environment, no cycle) | ERROR |
| S5 | Ranges: positive masses, conductances and lengths; absorptance and emittance in [0, 1]; both lives of an absorptance map; limit order; beta, duty, durations; `max_orbits` not below `settle_confirm_orbits`; the configuration values | ERROR |
| S6 | Tags present and valid where required | ERROR |
| S7 | Conductance above 100 W/K; two conductors between the same pair | WARN |
| S8 | File not in canonical layout (run `fmt`) | WARN |
| S9 | `name` differs from the file stem | ERROR |
| T1 | Node with no conductor and no surface | ERROR |
| T2 | Diffusion node with no mass | ERROR |
| T3 | A diffusion node does not reach space or a boundary node through links that carry heat | ERROR |
| T4 | Node with no surface; node tied to the rest by radiation only | INFO |
| M1 | Sum of masses more than 1 percent off `totals.mass_kg` | WARN |
| M2 | Sum of power per mode more than 1 percent off `totals.power_w` | WARN |
| M3 | A `size_m` mass item whose two largest dimensions match no surface of its node | WARN |
| K1 | Sky region not well formed | ERROR |
| K2 | The node of a sky region is not a boundary node | ERROR |
| K3 | Sky regions overlap by more than 1 percent of the sphere | INFO |
| O1 | Table of every payload surface with its finish, absorptances, emittance and area share | INFO |
| O3 | A finish that no surface uses | INFO |
| P1 | Count of values by tag; every ASSUMED and OPEN value; those that wait for Aegis | INFO |
| P2 | `src` names an `INPUTS.md` section that does not exist | WARN |

Geometry (`check`, and `run` before the solve):

| Id | Rule | Severity |
|---|---|---|
| G1 | A shape does not build (plane, spans, edges, radius, unit normal) | ERROR |
| G2 | A hole is not in the plane of its surface and inside it, in every pose used; holes of one surface overlap | ERROR |
| G3 | Two surfaces in one plane, facing the same way, overlap after holes | ERROR |
| G4 | Payload coordinate beyond +/- 5 m; area below 1e-6 m^2 (ERROR at 0 or less) | WARN |
| K4 | A near surface farther than 5 m from the payload | WARN |
| G5 | Back-hit fraction of a surface above `max_back_hit` | ERROR |
| G6 | View-factor rows do not sum to 1 or are not reciprocal (ERROR); the correction moved a factor by more than `geometry_check_tol` (WARN) | ERROR / WARN |
| G7 | Escaped fraction from the visibility map and from the trace differ by more than `geometry_check_tol` | WARN |
| G8 | A reference load `incident` above its `incident_clear` | ERROR |
| K5 | A near surface that no payload surface sees in any pose used | INFO |
| E3 | Load bookkeeping: absorbed plus lost is not equal to incident, per band | ERROR |

Cases (`run`):

| Id | Rule | Severity |
|---|---|---|
| I1 | A `state_file` start: the file is missing, not JSON or not `tcs-state/2` (ERROR); written for another graph, and its nodes the network lacks (WARN) | ERROR / WARN |
| E1 | Relative energy imbalance above `energy_imbalance_max` (a bound with its bound loads, the last orbit of an `orbit`, the whole run of a transient) | ERROR |
| E2 | A case failed, was blocked by a case it refers to, or did not converge | ERROR |
| E3 | Relative load bookkeeping error of a case above 1e-9 | ERROR |
| E4 | A diffusion-node temperature outside 3 K to 1000 K | ERROR |
| E5 | The smallest temperature of a node is below `min_temp_c` of a finish on its surfaces (`orbit`, `transient`) | INFO |
| E6 | The time mean of a repeating orbit differs from the orbit-mean state by more than `mean_vs_steady_warn_k` | WARN |
| E7 | The largest rate of change of a node is above its `max_rate_c_per_min` | INFO |
| E8 | An `until_settled` transient stopped at `max_orbits`; the message gives the distance of each node that is not settled | WARN |
| B1 | A peak of an `orbit` or `transient` case is above the hot bound or below the cold bound by more than `bound_tol_k` | ERROR |

Rule B1 compares a case with a bound case only when the bound dominates the case. The
two must have the same environment and pose (else nothing is reported). Then each of
these conditions must hold, else an INFO finding names the first that fails and no
comparison is made:

1. The same attitude or orientation.
2. Hot bound: the beta of the case is one of the betas of the bound.
3. At least one flux set of the bound is at least (hot) or at most (cold) the flux set of
   the case in each quantity the bound uses (solar, albedo and OLR for hot; OLR for
   cold). The same set always qualifies.
4. The boundary temperatures of the bound's side are at least (hot) or at most (cold)
   those of the case, on every boundary node.
5. The power of the bound's mode is, on every node, at least (hot) or at most (cold) the
   power of every mode of the case's schedule.

Each flux set of the bound that dominates is compared on its own. For a transient the
peaks are the largest and the smallest temperature of the run, and a flux set is
compared only when the start state is inside that bound; an INFO names the flux sets
where it is not. B1 shows that the solver and the model agree for the assumed boundary
temperatures. It does not show that those assumptions are right.

## Numerical accuracy

These figures were measured with the coating trade version of the tool (2026-11-30, the
on-facility geometry of that date). The trace, the solver algorithms and the settings
are the same now; the settings are now in `configs/`. Each line is the largest and the
root mean square change of a steady node temperature of the example (39,296 values) when
one setting is refined, and the last two lines the same for the repeating orbits of
`on_facility`.

| Setting | Value | Compared with | Largest | RMS |
|---|---|---|---|---|
| `geometry.visibility_points_per_surface` | 576 | 1296 | 0.37 K | 0.09 K |
| `geometry.visibility_directions` | 8000 | 16,000 (at 144 points) | 0.20 K | 0.04 K |
| `loads.flux_steps_per_orbit` | 1440 | 5760 | 0.06 K | 0.01 K |
| `geometry.rays_per_surface` | 200,000 | 800,000 | 0.13 K | 0.03 K |
| `geometry.ray_seed` | another seed at 200,000 rays | | 0.07 K | 0.01 K |
| `orbit.dt_s` | 5 s | 1 s | 0.008 K | |
| `orbit.tol_k` | 0.02 K | 0.0001 K | 0.03 K | |

The visibility points per surface are the largest of these errors. Against 1296 points
the largest and the RMS change are 3.3 K and 0.73 K with 36 points, 0.50 K and 0.12 K with
144, 0.38 K and 0.14 K with 324, 0.37 K and 0.09 K with 576. The error falls slowly and
not evenly above 144 points. With 2000 directions the largest change was 1.1 K, with 360
flux samples 0.29 K, with a 15 s step 0.04 K. These are errors of the numerical method
only. The assumed inputs (station temperatures, attachment conductances, sky regions) move
the temperatures by far more.

The steady solve is a Newton iteration on the node energy balance; it stops at a residual
of `steady.residual_tol_w` (1e-6 W). The `energy_imbalance` column was at most 3e-7 for a
steady state. For a repeating orbit and a transient it measures the time-step error of
the integration: at most 7e-5 with the settings above (3e-4 at a 15 s step). A value near
1e-6 needs a step of 1 s and a run about four times as long. Rule E1 gives an ERROR above
`checks.energy_imbalance_max` (1e-3).

The geometry cache is `.cache/geometry_<key>.npz`. Its key is the placed geometry, the
first four keys of `geometry.json`, the facets per cylinder and the version of the trace
code (now 3). Masses, conductors, power, limits, finishes, boundary temperatures, sky
regions, flux sets, schedules and cases are not in the key, so an edit of these reuses
the cache. Each file holds its trace version. Before the trace, `check`, `run`,
`heatflow` and `diff` delete the files of `.cache/` of an older trace version, and the
files without a version, and print one line with their number. A file that cannot be
read or deleted stays. `.cache/numba` and other files stay. With `--no-cache` nothing
is deleted. Two commands that trace the same geometry at the same time write the same
content; there is no lock.

## Compiled kernels

The rays of the trace and the time steps of the solves run in kernels that Numba
compiles. Numba is in the `thermal` extra and in the `dev` extra of `pyproject.toml` at
the repository root; `uv sync --extra dev` or `uv sync --extra thermal` installs it.

Without Numba, or with `TCS_NO_NUMBA=1`, the tool prints one line on stderr and runs the
numpy kernels. The results are the same (see below), but the trace of a new geometry
takes minutes, not seconds. Without Numba the trace runs in one thread, and `--workers`
sets only the size of the solve pool.

The first command on a machine compiles the kernels once and stores them in
`.cache/numba` of this folder (a `NUMBA_CACHE_DIR` that is set already is kept). Later
commands load them.

The trace of a geometry is made of rows: a row of view factors or a row of the
visibility map, of one surface. A command places every pose first and traces each
geometry key that the cache does not hold once (in the baseline, `transfer` and
`worksite` share a key). The rows of all these geometries run on one pool of `--workers`
threads. The result does not depend on the number of threads.

The two kernel sets agree. On the baseline the trace results (view factors, back hits,
visibility map) of the compiled kernels are equal in every array to those of the numpy
kernels, for 1, 6, 12 and 24 threads. The compiled time-step kernel changes 16 of the
30,625 result arrays of the baseline, by at most 1.8e-12 (temperatures by at most
7.4e-13 K). `margins.csv` and `summary.csv` of the baseline are byte-identical to those
of the tool before the compiled kernels. With `TCS_NO_NUMBA=1` every result is identical
to the tool before the compiled kernels.

## Run times

Measured on the desktop: AMD Ryzen 9 3900X (12 cores, 24 logical processors), Linux,
Python 3.14, numpy 2.4, Numba 0.68. The run is `graphs/baseline.json` with
`cases/baseline.json` (19 cases, 3 different placed geometries) and the settings of
`configs/`. Each time is the median of three runs on a quiet machine. "Before" is the
tool before the compiled kernels, on the same machine. The tool is not measured on the
Windows laptop; the owner does not plan to run it there.

`run` of the baseline (default workers: 12 trace threads):

| Run | Before | Now |
|---|---|---|
| `--no-charts`, geometry not cached | 395 s (trace 370, solve 19, report 6, with charts) | 9.3 s (trace phase 4.2 s, solve 4.1 s, report 0.2 s) |
| the same, first run on a machine (the kernels compile) | - | 19.3 s (trace phase 12.1 s, solve 5.9 s) |
| `--no-charts`, geometry cached | 34 s with 6 workers, 61 s with 1 | 6.8 s (trace phase 1.8 s, solve 4.1 s, report 0.2 s) |
| with charts, geometry cached | - | 12.8 s (report 5.8 s) |
| with charts, geometry not cached | - | 14.9 s |

The trace phase is `seconds.trace` of `run.json`. With the geometry cached it is the load
of the cache files and the resolve. `check` of the baseline with `TCS_NO_NUMBA=1` and the
geometry not cached took 394 s and wrote the same resolved files, byte for byte.

Trace of the three geometries alone (the rows on the pool, without the placing and the
resolve):

| Threads | Wall | Core-seconds | Peak memory of the process |
|---|---|---|---|
| 1 | 23.7 s | 23.6 | 209 MB |
| 6 | 4.2 s | 24.4 | 336 MB |
| 12 | 2.3 s | 26.2 | 452 MB |
| 24 | 2.0 s | 38.2 | 656 MB |

Solve on one core (main process): the 19 cases take 4.56 s. The 8 bound cases take
3.04 s, of which the 4 hot bounds take 2.97 s (0.7 s to 0.8 s each). The 7 `orbit` cases
take 0.65 s. The 4 transients take 0.84 s; the 72 h transient takes 0.48 s. The resolve
of the 4 (environment, pose) pairs takes 1.76 s.

Solve in the main process against a pool of 6 processes, seconds:

| Cases | Main process | Pool of 6 |
|---|---|---|
| 9 | 2.3 | 3.1 |
| 19 | 4.2 | 4.1 |
| 38 | 7.6 | 5.0 |
| 76 | 14.2 | 7.1 |
| 152 | 27.9 | 9.6 |

The pool does not get faster above about 6 processes. With 152 cases the solve took
11.1 s with 4 processes, 9.6 s with 6, 10.4 s with 8, 11.9 s with 12 and 13.2 s with 24.

Peak memory of a whole `run` (the largest process): 519 MB with the geometry cached and
`--no-charts`; 700 MB to 780 MB with the geometry not cached, 12 trace threads and
`--no-charts`; 930 MB with the geometry not cached and charts. A pool run of 19 cases
(the threshold forced down for the test) used about 350 MB per process.

`run.json` records the seconds of each phase (`trace`, `solve`, `report`, `total`) of
every run.

## Layout

```
thermal_multi_node_sim/
  thermal.py          entry script
  study.json          orbit, solar constant, mission window, flux sets, schedules
  graphs/             payload graph files (baseline.json is the example)
  environments/       on_facility.json, transfer.json, worksite.json
  cases/              case files (baseline.json is the installed set)
  configs/            the seven configuration files
  tcs/                the code
    types.py settings.py solar.py orbit.py env.py radiation.py network.py solve.py
                      core: types, settings, solar flux, orbit, loads, network, solver
    solve_kernel.py   compiled time-step kernel
    accel.py          the import of Numba and the numpy fallback
    inputs/           file schemas, loaders, fmt, validation of the inputs and cases
    geometry/         shapes, placement, ray trace, visibility map, sky regions, rules G
    resolve/          resolved graph, radiation exchange, diff
    cases/            assembly, bounds, repeating orbit, transient, checks, run, heatflow
    report/           tables, limits, charts, view.html, heat-flow pages, validation.md
    check_cmd.py      the check command
    cli.py            the six commands
  tests/              tests of the modules, test_example.py runs the example
  design/             the specifications
  research/           research notes
  runs/  .cache/      generated, not in git (.cache/ holds the geometry cache and numba/)
```

## How to make a design change

1. Copy the parent graph: `graphs/baseline.json` to `graphs/<new name>.json`. Set `name`
   to the new file name without `.json` and change `description`.
2. Edit the copy. Do not edit `study.json` or an environment file for a design change.
   Give every new or changed value a `tag` and a `src` or `note`.
3. `fmt` the file, then `check` it. Fix every ERROR. Look at `runs/<new name>/view.html`.
4. `run` it with a case file (for example `cases/baseline.json`).
5. Read `runs/<new name>/<cases>/margins.csv`. Read `findings.md`: an E or B1 ERROR
   means that a result is not usable.
6. `diff` the parent and the copy with the same case file:
   `thermal.py diff graphs/baseline.json graphs/<new name>.json cases/baseline.json`.

To change what is solved, edit or add a case file, not the graph. To change a numerical
setting, copy `configs/` and pass `--config-dir`. `graphs/README.md` has the full rules
and a table of common edits. A graph needs at least one surface; for a conduction-only
bench, give one node a surface with a finish of absorptance 0 and emittance 0.

## Known limits

Physics:

- Sun and Earth loads are sampled at `flux_steps_per_orbit` steps per orbit. The direct
  solar of a sample at the eclipse edge is weighted by the sunlit fraction of its
  interval, so the orbit-mean direct solar load does not depend on where the edge falls
  between two samples. The hot envelope uses the full weight where the sample itself is
  sunlit.
- Shaded Sun loads agree with an exact per-ray reference within 0.1 W per surface at the
  installed settings (worst case 0.09 W on a face with a clear load of 5.7 W). The sum
  over the flat payload surfaces is within 1.0 percent at beta 0 and 0.2 percent at
  beta 75. With 36 visibility points the worst case was 0.45 W.
- Surfaces are diffuse and gray in two bands (solar and infrared). There is no specular
  reflection. Silver Teflon is about 90 percent specular, and the tool treats it as
  diffuse. Silver Teflon 10 mil is the finish of the radiating surfaces, so this is a
  limit of the main result. The film is also over the ISS limit of 10 percent specular
  reflectivity (it needs agreement from NASA through Aegis), and its adhesive is rated to
  -40 C (rule E5 reports nodes below that).
- The network has no switches (thermostats) in the example. The bracket of the bound
  cases holds only for a network without switches; a graph with a `switch` needs the
  bounds to be examined again.
- Each node has one temperature.
- The Earth is a diffuse sphere. The Earth model of the kept core uses a radius of
  6378.14 km; Earth infrared and albedo come from a sphere 30 km higher. The umbra is a
  cylinder of the Earth radius; there is no penumbra.
- Shadow edges are resolved to about 2 deg (the spacing of the 8000 visibility
  directions) and to the `visibility_points_per_surface` sample points per surface (576).
  The Sun and Earth directions use the nearest map direction.
- Objects farther than about 1 m are treated as directions (view error 0.05 at 1 m,
  0.013 at 4 m). A near surface farther than 5 m gives a warning (rule K4).
- Near surfaces of an environment only receive. They do not exchange heat with each
  other. A near surface that another near surface blocks therefore counts that view as
  escaped. For this reason rule G7 is applied to payload surfaces only.
- Cylinders are the curved surface only, without end caps and without holes. A cylinder
  uses 12 flux facets around its axis; its Sun load is within about -2.3 to +1.2 percent
  of the exact value. With more than 36 visibility points, the points of a facet lie on
  the true circle; a ray from a point near the edge of a facet can pass through the
  inside of the cylinder, so the visibility of a cylinder near its horizon depends on
  what is inside it (at most about 0.6 percent of its Sun load). Close an open barrel with
  disc surfaces, or the trace reports back hits (rule G5).
- Shapes are rectangles, discs and cylinders. Holes are written in the file (`masked_by`);
  there is no automatic contact detection. Rules G3 and G5 find most mistakes.

Sky regions:

- A sky region is black, has the temperature of its node, does not change during an orbit
  and reflects no sunlight. Sunlight reflected by the station is not modelled.
- A sky region hides the Earth behind it. In the example, the region `starboard_far` of
  `on_facility.json` reaches below the Earth's limb (19.3 deg below the horizontal) and
  removes part of the Earth view of the starboard face. It lies below the path of the Sun
  at beta -75 deg: the starboard face keeps its direct Sun.
- The sky regions of the example are placeholders until the polar plots of document
  EC-4833 are read. The TAMU SPIRIT program holds that document; it is CUI, and only the
  regions derived for the model go into this folder.

Speed and memory:

- The tool is measured on the Linux desktop only. The owner does not plan to run it on
  the Windows laptop, so no time is measured there. The Windows parts of the run-folder
  safety are not tested: the liveness test of a process through `ctypes`, and the
  replace of a cache file that another process reads.
- Peak memory: a run with the solve in the main process uses about 520 MB, because the
  caches of all environments are in one process. A run with the geometry not cached and
  12 trace threads uses 700 MB to 780 MB. More trace threads use more memory. The tool
  has no memory limit; the owner has about 10 GB for it.
- The default of `--workers` is half the logical processors. All 24 threads of the
  desktop trace 15 percent faster (2.0 s against 2.3 s), but the solve pool is slower
  with more processes, and the memory grows.
- The solve pool has `--workers` processes and is not faster above about 6. With 152
  cases a pool of 6 solved in 9.6 s, a pool of 12 (the default on the desktop) in
  11.9 s.
- The baseline has no cylinder. The compiled cylinder code is covered by the synthetic
  tests only.
- `kernels.solve` in `run.json` is the kernel of the main process. The processes of a
  pool choose their kernel by the same rule (Numba can be imported and `TCS_NO_NUMBA` is
  not set).

Inputs of the example:

- The station temperatures, the tray, the facility layout and every attachment
  conductance (the mount and the tray bolts) in the example environment files are
  assumptions. They are tagged ASSUMED; `validation.md` lists them. Those that Aegis can
  still answer (which end of the nadir face slot N3 is, what slots N1 and N2 hold) carry
  "Waits for Aegis" in their note and have a table of their own.
- The on-facility example is at ELC-3 Site 3, slot N3, with the mount at 0.1 W/K through
  isolators that are payload hardware and a clear-anodize PC plate. The Jetson (port
  kickplate) faces the ELC wall.
- The carrier (PC) is a boundary temperature, +45 / -35 C, assumed from measured carrier
  extremes. Aegis cannot share the station thermal model and gives no carrier
  temperature. The -46 to +50 C in the Aegis reply is a range for the design of the
  experiment, not a carrier temperature; the model does not use it. The schema allows a
  floating carrier (a `diffusion` node and a conductor) if the values become known.
- The orientations that govern `transfer` and `worksite` are not chosen. The installed
  cases use `{"x": "ram", "z": "nadir"}` (index 0) as a placeholder.
- The albedo 0.30 of the flux set `low_olr` is a doubtful digit of a scanned table
  (effect about 1 K). It is to be checked against a clean copy of NASA/TM-2001-211221.
- The cases of `cases/baseline.json` are a first choice. The cases that govern the design
  are known only after the tool has run.

Left out on purpose:

- Finish states other than beginning and end of life (`bol`, `eol`); uncertainty bands
  and corners.
- Design search, sensitivity studies, sweeps over beta, duty or orientation, decision
  matrices, scores and verdicts. A case is one point.
- A computed beta history; beta is an input of each case.
- A station geometry model, a transfer path, waypoints and an automatic mission timeline.
  Cases are chained through state files.
- A viewer for sky regions or polar plots.
- Random orientations; more than one imaging window per orbit.
- Steady states with the loads frozen at one orbit position. The orbit-mean state uses
  the orbit-mean loads and power; the bound cases use the envelope or the Earth infrared
  loads.
- A web server, JavaScript libraries and time-stamped run folders.
