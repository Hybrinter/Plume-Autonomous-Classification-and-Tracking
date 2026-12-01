# Environment files

An environment file describes one place the payload can be: the near surfaces, the
blocked regions of the sky, the boundary temperatures, how the payload sits there,
the mount, and the cases to solve. A run solves each environment on its own. The
file name without `.json` must be equal to `name`. The examples are
`on_facility.json`, `transfer.json` and `worksite.json`.

The rules for ids, units, tags and layout are the same as for graph files (see
`graphs/README.md`). Every assumed value is tagged ASSUMED, and the validation report
lists them. A value that Aegis can still answer also has "Waits for Aegis" in its
`note`; the report lists those in a table of their own. Some assumed values wait for no
one (Aegis cannot supply the carrier temperature), and the sky regions of
`on_facility.json` wait for the polar plots; their notes do not carry that phrase.

## Top level

| Key | Content |
|---|---|
| `schema` | `"tcs-env/1"` |
| `name`, `description`, `frame` | text; `frame` says what the site axes mean |
| `attitude` | required. `{"kind": "station"}` (each case names a station attitude) or `{"kind": "free", "set": "axis_aligned_24"}` (24 orientations are an axis of every sweep) |
| `placement` | optional: `origin_m` (where the body origin goes; default the origin), `rotate` (rotations `{"axis", "angle_deg"}` with optional `pivot_m`, applied in order), tag |
| `mount` | optional: `{"to": <environment node>, "g_w_per_k", tag}`. Left out: no conduction to the environment |
| `finishes` | map id -> `absorptance`, `emittance`, tag. Every near surface names one |
| `nodes` | required. List of environment nodes |
| `conductors` | list of conductors between environment nodes (same record as in a graph file) |
| `sky` | list of sky regions |
| `reference_loads` | optional. When given, all three keys are required: `flux`, `attitude` (a station attitude, or an orientation number in a free environment), `beta_deg` list |
| `cases` | list of cases |
| `bars` | list of `{"id", "title", "hot_cases": [...], "cold_cases": [...]}` |
| `heatflow` | list of points `{"case", "pick"}` or `{"case", "where": {...}}` |

## Node

- Boundary: `{"id", "label", "kind": "boundary", "temp_c": {"hot": .., "cold": .., tag}, "surfaces": [...]}`.
  Give one temperature for each flux set of `study.json`. The tag of `temp_c` is required.
- Diffusion (floats): `{"id", "label", "kind": "diffusion", "heat_capacity_j_per_k", tag, "surfaces": [...]}`.
  The tag is required.
- `label`, `view_xy` (the cell in the graph view, as in a graph file) and `surfaces` are
  optional.
- `surfaces` are near surfaces in the site frame, in the shapes of a graph file. No
  rays of the view-factor trace start on them: their exchange with the payload comes
  from reciprocity, and the rest of their view goes to space and the sky regions. They
  receive Sun, albedo and Earth infrared. Near surfaces do not exchange with each other.
  `"masked_by": ["mount_footprint"]` cuts the payload footprint out of a plate.

## Sky region

Directions in station axes (+x ram, +y starboard, +z nadir in +XVV), tied to a
boundary node. A region is black, has the temperature of its node and reflects no
sunlight. Where regions overlap, the one listed first owns the directions.

- Cap: `{"id", "node", "shape": "cap", "toward": "+y", "half_angle_deg": 60.0, tag}`.
  `toward` is an axis name or a list of 3 numbers.
- Patch: `{"id", "node", "shape": "patch", "az_deg": [lo, hi], "el_deg": [lo, hi], tag}`.
  Azimuth from +x toward +y; elevation from the horizontal plane, positive toward zenith.

## Case

| Key | Content |
|---|---|
| `id`, `title`, `kind` | `kind` is `steady_sweep`, `cyclic_sweep` or `transient` |
| `pose`, `attitude`, `flux`, `schedule` | names from the graph, the station attitudes, and `study.json`. Not given: inherited through `at` |
| `beta_deg`, `duty` | a number or a list (the grid of a sweep) |
| `orientations` | free environment only: limits the 24 orientations |
| `at` | `{"case", "pick"}` or `{"case", "where": {"beta_deg", "duty", "orientation"}}`; a list of these for a cyclic sweep. `pick` is `min_hot_margin` or `min_cold_margin` |
| `time_charts` | cyclic sweep only: points `{"beta_deg", "duty", "orientation"}` (any of the three) or `{"pick": ..}` that get a time chart |
| `start` | transient only: `"end_of_at"`, `{"uniform_c"}`, or `{"state_file"}` with optional `"default_c"`. Left out: the steady state |
| `duration_h` or `duration_orbits` | transient only; write one of the two |

A transient takes one point: one `at`, and at most one value of `beta_deg`, `duty`
and `orientations`. A case says nothing about the coating life; that is chosen when a
run is started.

A `where` (in `at`, `time_charts` or `heatflow`) must name a point of the grid of the case
it refers to: a value that is not in the grid is an error (rule S4); a `where` that
matches several points (a duty sweep, or a free environment without `orientation`)
gives a warning and the first point in grid order is used. A `pick` on a case whose
nodes have no limit on that side takes the highest maximum (hot) or the lowest minimum
(cold) and says so (INFO, rule `PICK`).
