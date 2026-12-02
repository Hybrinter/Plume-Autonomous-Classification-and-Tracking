# Environment files

An environment file describes one place the payload can be: the near surfaces, the
blocked regions of the sky, the boundary temperatures, how the payload sits there,
the mount and the poses that can occur there. The cases to solve are in the case
files (`cases/README.md`). A run solves each environment on its own. The file name
without `.json` must be equal to `name`. The examples are `on_facility.json`,
`transfer.json` and `worksite.json`.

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
| `attitude` | required. `{"kind": "station"}` (each case names a station attitude) or `{"kind": "free", "set": "axis_aligned_24"}` (each case names one of the 24 axis-aligned orientations) |
| `poses` | optional: the graph poses that can occur in this place, for example `["stowed"]`. Left out: every pose of the graph. A case that names another pose is an ERROR (S4) |
| `placement` | optional: `origin_m` (where the body origin goes; default the origin), `rotate` (rotations `{"axis", "angle_deg"}` with optional `pivot_m`, applied in order), tag |
| `mount` | optional: `{"to": <environment node>, "g_w_per_k", tag}`. Left out: no conduction to the environment |
| `finishes` | map id -> `absorptance`, `emittance`, optional `min_temp_c`, tag; the same record as in a graph file. Every near surface names one |
| `nodes` | required. List of environment nodes |
| `conductors` | list of conductors between environment nodes (same record as in a graph file) |
| `sky` | list of sky regions |
| `reference_loads` | optional. When given, all three keys are required: `flux` (a flux set of `study.json`), `attitude` (a station attitude, or an orientation number 0 to 23 in a free environment), `beta_deg` list. `check` writes the incident and absorbed loads of each surface at these points into the resolved graph |

The keys `cases`, `bars` and `heatflow` of earlier versions are unknown keys (S2).

## Node

- Boundary:
  `{"id", "label", "kind": "boundary", "temp_c": {"high": .., "low": .., tag}, "surfaces": [...]}`.
  `high` and `low` are the two sides of the flux sets: a case with a `high` flux set
  (and a hot bound) takes `high`, a case with a `low` flux set (and a cold bound) takes
  `low`. Both keys are required (S4). The tag of `temp_c` is required.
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
