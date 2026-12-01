# Thermal Coating Study

`thermal.py` is a lumped-parameter thermal tool for the payload. It reads a graph file
(the payload: nodes, masses, power, limits, surfaces, conductors), environment files (where
the payload is: near surfaces, blocked sky regions, boundary temperatures, the mount, the
cases) and `study.json` (coatings, orbit, flux sets, schedules, numerical settings). It
traces view factors and visibility, builds the radiation network for each coating, solves
steady states, repeating orbits and transients, and writes tables, charts and HTML pages.
It does not score or rank designs.

The folder is standalone. It imports nothing from the rest of the repository and is not
part of the repository gates.

## Read first

- `INPUTS.md`: the record of every input that was stated or researched. Section 12 says
  which file and key now holds each value.
- `graphs/README.md`: the graph file format and the rules for an agent that edits a graph.
- `environments/README.md`: the environment file format.
- `design/DESIGN.md`: the specification of this tool.
- `research/`: research notes; `research/reviews/` holds independent checks of them.

## Commands

Run every command from the repository root. In PowerShell, write the same commands on
one line.

| Command | Does | Writes |
|---|---|---|
| `check` | load, validate, trace (cached), resolve | `validation.md`, `view.html`, `<environment>/resolved/`; exit code 1 on an ERROR |
| `run` | `check`, then the cases, tables, state files, charts, heat-flow pages | the run folder |
| `plot` | redraw the charts from the tables of a run; it does not solve | `charts/` |
| `heatflow` | solve one point and write its heat-flow page | one page, one flow table, one state file |
| `diff` | compare two graphs: records, resolved graphs, then `summary.csv` if both have run | terminal and `runs/<b>/diff_against_<a>.md` |
| `fmt` | rewrite graph, environment or study files in the canonical layout; `--check` only reports | the files |

One example each:

```
uv run python thermal_coating_study/thermal.py check thermal_coating_study/graphs/baseline.json
uv run python thermal_coating_study/thermal.py run thermal_coating_study/graphs/baseline.json
uv run python thermal_coating_study/thermal.py plot thermal_coating_study/runs/baseline
uv run python thermal_coating_study/thermal.py heatflow thermal_coating_study/graphs/baseline.json --env on_facility --life eol --case hot --beta 30 --coating az93
uv run python thermal_coating_study/thermal.py diff thermal_coating_study/graphs/baseline.json thermal_coating_study/graphs/other.json
uv run python thermal_coating_study/thermal.py fmt thermal_coating_study/graphs/other.json --check
```

Options of `check`, `run`, `heatflow` and `diff`: `--study FILE` (default `study.json` of
this folder), `--out DIR` (default `runs/` of this folder), `--workers N` (default: the
number of CPUs), `--no-cache` (do not read or write the geometry cache). `check` and `run`
also take `--env`. `plot` takes `--all-nodes` (one chart panel for every node).

Options of `run` and where each writes (`<name>` is the `name` of the graph):

| Option | Effect | Writes to |
|---|---|---|
| (none) | every environment in `environments/`, both coating lives, every case | `runs/<name>/` |
| `--env a,b` | only these environments | replaces only `runs/<name>/<environment>/` of each |
| `--life bol` or `eol` | only this coating life (default both) | replaces only `runs/<name>/<environment>/<life>/` |
| `--quick` | 20,000 rays per surface, 500 visibility directions, 36 visibility points per surface, the first, middle and last value of each `beta_deg` and `duty` list | `runs/<name>__quick/` |
| `--steady` | steady states only | `runs/<name>__steady/` |
| `--only a,b` | these cases and every case they depend on through `at` | `runs/<name>__partial/` |

`--quick`, `--steady` and `--only` never replace a full run. When more than one is given,
`--only` sets the folder name, then `--steady`, then `--quick`.

`heatflow` options: `--env` (one environment), `--life` (`bol` or `eol`), `--case` (a
`steady_sweep` or `cyclic_sweep` case), `--beta`, `--coating` (default: every coating),
`--duty` (needed when the case sweeps duty), `--attitude` (an orientation 0 to 23, free
environments only). It writes into `runs/<name>/<environment>/<life>/`:
`heatflow/<case>__<point>.html`, `tables/flows_<case>__<point>.csv` and
`states/<case>__<point>.json`.

Gates of this folder:

```
uv run ruff check thermal_coating_study/tcs thermal_coating_study/tests thermal_coating_study/thermal.py
uv run ruff format --check thermal_coating_study/tcs thermal_coating_study/tests thermal_coating_study/thermal.py
uv run mypy thermal_coating_study/tcs thermal_coating_study/thermal.py
uv run pytest -c thermal_coating_study/pytest.ini thermal_coating_study/tests -q
```

## Run times

Measured on an idle 4-core machine with the example (`graphs/baseline.json`, three
environments, four coatings, both coating lives) and the settings of `study.json`
(800,000 rays per surface, 8000 visibility directions, 576 visibility points per surface,
1440 flux samples per orbit, orbit time step 5 s, repeat tolerance 0.001 K). These times
and the accuracy figures of the next section were measured with the on-facility geometry
of 2026-11-30; the cases and their grids are the same now.

| Command | Geometry cached |
|---|---|
| `check` | 3 s |
| `run` | 406 s |
| `run --steady` | 40 s |
| `run --quick` | 192 s |

The trace of the three environments takes about 550 s when the geometry is not cached
(measured with `check`: 549 s); it is needed once after every change of a surface, a pose
or a geometry setting. With 144 visibility points per surface it takes about 270 s.
`--quick` has its own geometry (20,000 rays, 500 directions, 36 points, traced in about
10 s) and solves fewer points with the same solver settings. The run folder of a full run
is about 310 MB; most of it is the history tables.

## Numerical accuracy

`numerics` in `study.json` sets the accuracy. Each line is the largest and the root mean
square change of a steady node temperature of the example (39,296 values) when one setting
is refined, and the last two lines the same for the repeating orbits of `on_facility`.

| Setting | Value | Compared with | Largest | RMS |
|---|---|---|---|---|
| `visibility_points_per_surface` | 576 | 1296 | 0.37 K | 0.09 K |
| `visibility_directions` | 8000 | 16,000 (at 144 points) | 0.20 K | 0.04 K |
| `flux_steps_per_orbit` | 1440 | 5760 | 0.06 K | 0.01 K |
| `rays_per_surface` | 200,000 | 800,000 | 0.13 K | 0.03 K |
| `ray_seed` | another seed at 200,000 rays | | 0.07 K | 0.01 K |
| `cyclic_dt_s` | 5 s | 1 s | 0.008 K | |
| `cyclic_tol_k` | 0.02 K | 0.0001 K | 0.03 K | |

The visibility points per surface are the largest of these errors. Against 1296 points
the largest and the RMS change are 3.3 K and 0.73 K with 36 points, 0.50 K and 0.12 K with
144, 0.38 K and 0.14 K with 324, 0.37 K and 0.09 K with 576. The error falls slowly and
not evenly above 144 points. With 2000 directions the largest change was 1.1 K, with 360
flux samples 0.29 K, with a 15 s step 0.04 K. These are errors of the numerical method
only. The assumed inputs (station temperatures, attachment conductances, sky regions) move
the temperatures by far more.

The steady solve is a Newton iteration on the node energy balance; it stops at a residual
of 1e-6 W. The `energy_imbalance` column of the tables is at most 3e-7 for a steady state.
For a repeating orbit and a transient it measures the time-step error of the integration:
at most 7e-5 with the settings above (3e-4 at a 15 s step). A value near 1e-6 needs a
step of 1 s and a run about four times as long. Rule E1 gives an ERROR above 1e-3.

The geometry cache is `.cache/geometry_<key>.npz`. Its key is the placed geometry, the ray
count, the seed, the visibility settings and the version of the trace code. Masses,
conductors, power, limits, coatings, finishes, boundary temperatures and sky regions are
not in the key, so an edit of these reuses the cache.

## Layout

```
thermal_coating_study/
  thermal.py          entry script
  study.json          coatings, orbit, flux sets, schedules, numerics
  graphs/             payload graph files (baseline.json is the example)
  environments/       on_facility.json, transfer.json, worksite.json
  tcs/                the code
    types.py orbit.py env.py radiation.py network.py solve.py   physics core
    inputs/           file schemas, loader, fmt, validation of the inputs
    geometry/         shapes, placement, ray trace, visibility map, sky regions, rules G
    resolve/          resolved graph, radiation exchange, diff
    cases/            loads, network assembly, the three case kinds, run and heatflow
    report/           tables, charts, view.html, heat-flow pages, validation.md
    cli.py            the six commands
  tests/              one test file per module, test_example.py runs the example
  design/             the specification
  research/           research notes
  runs/  .cache/      generated, not in git
```

Output of `run`:

```
runs/<name>/
  run.json                    hashes of every input, tool version, times, findings, cases
  input/                      exact copies of the graph, study and environment files
  validation.md               every finding, the coating table, the provenance tables
  view.html                   geometry, graph and validation views (one file, no network)
  summary.csv                 per environment, life, case, coating and node
  <environment>/
    resolved/<pose>.json      resolved graph; <pose>.view_factors.csv
    <life>/                   bol or eol
      tables/<case>.csv
      tables/<case>__<point>_history.csv
      tables/flows_<case>__<point>.csv
      states/<case>__<point>.json
      charts/*.png
      heatflow/*.html
```

A run writes a temporary folder and then swaps it in. If a file of the old run is locked
(for example a CSV open in a spreadsheet), the swap stops and the old run stays as it was.

## How to make a design change

1. Copy the parent graph: `graphs/baseline.json` to `graphs/<new name>.json`. Set `name`
   to the new file name without `.json` and change `description`.
2. Edit the copy. Do not edit `study.json` or an environment file for a design change.
   Give every new or changed value a `tag` and a `src` or `note`.
3. `fmt` the file, then `check` it. Fix every ERROR. Look at `runs/<new name>/view.html`.
4. `run` it (or `run --steady` for a first look).
5. `diff` the parent and the copy:
   `thermal.py diff graphs/baseline.json graphs/<new name>.json`.

`graphs/README.md` has the full rules and a table of common edits. A graph needs at least
one surface; for a conduction-only bench, give one node a surface with a finish of
absorptance 0 and emittance 0.

## Known limits

Physics:

- Sun and Earth loads are sampled at 1440 steps per orbit. The direct solar of a sample at
  the eclipse edge is weighted by the sunlit fraction of its interval, so the orbit-mean
  direct solar load does not depend on where the edge falls between two samples.
- Shaded Sun loads agree with an exact per-ray reference within 0.1 W per surface at the
  settings of the example (worst case 0.09 W on a face with a clear load of 5.7 W). The
  sum over the flat payload surfaces is within 1.0 percent at beta 0 and 0.2 percent at
  beta 75. With 36 visibility points the worst case was 0.45 W.
- Surfaces are diffuse and gray in two bands (solar and infrared). Silver Teflon is about
  90 percent specular; the tool treats it as diffuse. There is no specular reflection.
- Each node has one temperature.
- The Earth is a diffuse sphere. The Earth model of the kept core uses a radius of
  6378.14 km; Earth infrared and albedo come from a sphere 30 km higher. The umbra is a
  cylinder of the Earth radius; there is no penumbra.
- Shadow edges are resolved to about 2 deg (the spacing of the 8000 visibility
  directions) and to the `visibility_points_per_surface` sample points per surface (576;
  the value must be 36, 144, 324, 576, ...). The Sun and Earth directions use the nearest
  map direction.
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
  what is inside it (at most about 0.6 percent of its Sun load). Close an open barrel with disc surfaces, or the trace reports back
  hits (rule G5).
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

Left out on purpose:

- Coating states other than beginning and end of life (`bol`, `eol`); uncertainty bands
  and corners.
- Design search, sensitivity studies, lever sweeps, decision matrices, scores and
  verdicts.
- Regression against the numbers of the first study.
- A station geometry model, a transfer path, waypoints and an automatic mission timeline.
  Cases are chained through state files.
- A viewer for sky regions or polar plots.
- Random orientations; more than one imaging window per orbit.
- Steady states with the loads frozen at one orbit position. A steady state uses the
  orbit-mean loads and the orbit-mean power of the schedule.
- A web server, JavaScript libraries and time-stamped run folders.
- Changes to the solver (`tcs/network.py`, `tcs/solve.py`).
