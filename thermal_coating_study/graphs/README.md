# Graph files

A graph file describes the payload: nodes, masses, power, limits, surfaces and
conductors. One file is one configuration. The file name without `.json` must be
equal to `name`. `baseline.json` is the example.

## Rules for every input file

- JSON. Run `thermal.py fmt <file>` to write the canonical layout: one record per
  line. `fmt --check` only reports.
- The unit is in the key: `_m`, `_kg`, `_w`, `_w_per_k`, `_w_per_m_k`,
  `_j_per_kg_k`, `_j_per_k`, `_kg_per_m3`, `_deg`, `_c`, `_c_per_min`, `_h`, `_s`.
  Temperatures are deg C.
- Ids match `[a-z][a-z0-9_]*`. Node, surface, conductor and sky-region ids are
  unique across a graph and the environment it runs in. Reserved: `space`,
  `mount`, `mount_footprint` (only the id of the mount footprint) and the mode `off`.
- `tag` is one of GIVEN, DERIVED, VERIFIED, SNIPPET, ASSUMED, OPEN. `src` and
  `note` are optional text. A tag is required on every material, finish, mass item,
  conductor part, switch, surface, limit set, power row and footprint.
- `src` that starts with `INPUTS` names sections of `INPUTS.md`, for example
  `"INPUTS 4, 8A.3"`. A section that does not exist is a warning.
- An unknown key or a key written twice in one object is an error.

## Top level

| Key | Content |
|---|---|
| `schema` | `"tcs-graph/1"` |
| `name`, `description`, `frame` | text, all three required; `frame` says what the body axes mean |
| `totals` | optional: `mass_kg`, `power_w` per mode, tag. Not model input; checked against the sums |
| `materials` | required. Map id -> `cp_j_per_kg_k` (required), `k_w_per_m_k` (for bars), `rho_kg_per_m3` (for `size_m`), tag |
| `finishes` | map id -> `absorptance`, `emittance` (infrared), optional `min_temp_c`, tag. `absorptance` is a number (no change with life) or `{"bol": x, "eol": y}`; both keys are required in the map (S5). Every surface names one with `finish` |
| `poses` | map id -> `{}` (as written), or one rotation (`group`, `axis`, `angle_deg`, optional `pivot_m`, default the origin), or `moves`: a list of such rotations |
| `power` | list of `{"node", "w": {mode: watts}, tag}` |
| `mount` | optional: `{"node", "footprint": {"id": "mount_footprint", "x_m", "y_m", "z_m", tag}}`; `footprint` is optional |
| `nodes` | required. List of nodes |
| `conductors` | list of conductors |

## Node

`{"id", "label", "group", "view_xy": [col, row], "mass": [...], "limits": {...}, "surfaces": [...]}`

- `id` is required; `label`, `group`, `view_xy`, `mass`, `limits` and `surfaces` are optional.
- Mass item: `{"what", "material", "mass_kg"}` or `{"what", "material", "size_m": [a, b, c]}`
  (mass = density x volume). Write one of `mass_kg` and `size_m`. `what` is optional.
- `limits` (optional): any of `cold_survival_c`, `cold_operating_c`,
  `hot_operating_c`, `hot_survival_c`, `max_rate_c_per_min`, and a tag. Leave out a
  limit that does not exist. Order: cold survival <= cold operating < hot operating
  <= hot survival.
- `group` names a set of nodes that a pose turns.
- A node without surfaces is allowed.

## Surface

Every surface emits from the side its normal points to. Four forms:

| Form | Keys |
|---|---|
| Aligned rectangle | `"normal": "+y", "x_m": [lo, hi], "y_m": value, "z_m": [lo, hi]` (one number, two spans) |
| Tilted rectangle | `"shape": "rect", "corner_m", "edge_u_m", "edge_v_m"` (normal = u x v) |
| Disc | `"shape": "disc", "center_m", "normal", "radius_m"` |
| Cylinder | `"shape": "cylinder", "center_m", "axis", "radius_m", "length_m", "side": "out" or "in"` |

Also on every surface: `id`, optional `masked_by` (ids of coplanar surfaces that are
holes in this one), `finish` (required: a finish of `finishes`), and the tag. `normal`
and `axis` are required: an axis name (`"+x"` ... `"-z"`; `"x"` means `"+x"`) or a list
of 3 numbers.

In `baseline.json` the finish `silver_teflon_10mil` (Silver Teflon tape 10 mil:
absorptance 0.08 at `bol` and 0.10 at `eol`, emittance 0.81, `min_temp_c` -40) covers
28 surfaces, the faces of the inner cavity included. The lens fronts, the camera bodies,
the Jetson board and the motor housing name finishes of their own.

A cylinder is the curved surface only. A barrel (`"side": "out"`) without end caps
shows its inside through the open ends, and the trace reports back hits (rule G5).
Close the ends with disc surfaces. Holes in a cylinder are not supported.

## Conductor

`{"id", "a", "b", "parts": [...]}` or `{"id", "a", "b", "switch": {...}}`.

- Parts are in series. A part is `{"what", "g_w_per_k"}` or a bar
  `{"what", "material", "section_m": [w, t], "length_m"}` (k A / L). `count` puts
  identical parts in parallel. `what` and `count` are optional. Heat flow is positive
  from `a` to `b`.
- Switch: `g_on_w_per_k`, `g_off_w_per_k`, `on_above_c`, `off_below_c`,
  `sense` (`colder_end`, `a` or `b`), `q_max_w` (a number, `null` or left out for no
  limit), `starts_on` (`true` or `false`), tag. All other switch keys are required.

## Rules for an agent that edits a graph

1. A design change is a new graph file. Copy the parent to `graphs/<new name>.json`,
   set `name`, change `description`, and edit the copy. Do not edit `study.json` or an
   environment file for a design change. A change of what is solved is a case file
   (`cases/README.md`).
2. Change records, not results. Use `size_m`, bar parts, `count` and `masked_by`, so
   the tool does the arithmetic.
3. Give every new or changed value a `tag`, and a `src` or a `note` that says why.
4. After every edit: run `fmt`, then `check`. Fix every ERROR. For every WARN, fix it
   or say in the hand-over why it stands.
5. `run` the graph with a case file and read `margins.csv` of the run folder.
6. Hand over: the text diff of the file, the output of `diff` against the parent (with
   the case file), and the path of `view.html`.

| Edit | Steps |
|---|---|
| Resize a plate | change its surfaces; change `size_m` of its mass item; change bar parts that run through it; add or remove a face of a neighbour that became exposed or covered |
| Move or resize a part set into a face | change that part's surface; the hole follows through `masked_by` |
| Add a node | add it with `mass`, its exposed `surfaces`, `view_xy` and optional `limits`; add a `power` row if it dissipates; add at least one conductor |
| Delete a node | remove the node, its `power` row, every conductor that names it, and its surface ids from every `masked_by` |
| Change a link | edit the part that changed, or add or remove a conductor |
| Change the finish of a surface | change its `"finish": "<id>"`; add the finish to `finishes` if it is new |
| Try a backup finish | add a second finish record; change the `finish` of the surfaces it covers |
| Turn the payload on the facility | edit `placement.rotate` in a copy of the environment file |
| Change what the station blocks | edit `sky` in the environment file; check `sees` and the `sky` block of the resolved graph |
| Add a nearby object | add surfaces to an environment node |
