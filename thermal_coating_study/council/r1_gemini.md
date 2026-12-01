# Design Proposal: Graph-Driven Thermal Analysis Tool (Round 1 -- gemini)

This proposal restructures `thermal_coating_study/` into a small, graph-driven thermal analysis
tool. You define a payload configuration in a single JSON graph file, inspect it in a standalone
HTML viewer and a resolved-graph file, and run the four core thermal analyses across the three
end-of-life (EOL) coatings in under a minute.

Companion files in this folder:
- `r1_gemini_example_graph.json` -- the complete 16-node current payload in the proposed schema.
- `r1_gemini_example_resolved.json` -- annotated excerpt of the generated `resolved_graph.json`.

---

## 1. Design Summary

- **One JSON file = one payload design.** Nodes, masses, materials, 3D rectangular surfaces,
  openings, poses, conductors, power modes, and mount conductance live in `graphs/<name>.json`.
  Every hardcoded sizing/connection parameter in `DesignConfig` and `tcs/payload.py` is deleted.
- **Physics core stays intact.** `tcs/env.py`, `tcs/radiation.py`, `tcs/network.py`, and
  `tcs/solve.py` are kept almost untouched. The study, design-search, duty-cycle, and 5,051-line
  plotting monoliths are deleted and replaced by small, single-purpose modules (~100-350 lines
  each). Total Python code drops from ~16,500 lines to ~2,700 lines.
- **One swept EOL coating, explicit exceptions.** Three EOL candidates (`az93`,
  `silver_teflon_10mil`, `silver_teflon_5mil`). By default every surface takes the swept coating;
  any uncoatable surface (lens glass, PCB underside, motor housing) requires an explicit
  `optical_override` with a written `reason` that is surfaced in validation and the HTML view.
- **Fast iteration.** Disk-cached ray-traced view factors plus dropping corners and design search
  cut a full run from ~65 minutes to **~20-35 seconds** (on 8-16 cores; ~90-120 s single-core).

---

## 2. Directory and Module Layout

```
thermal_coating_study/
  README.md                     # Updated usage guide for the graph-driven tool
  INPUTS.md                     # Kept as engineering provenance reference
  pytest.ini                    # Kept
  .gitignore                    # Ignores .cache/ and runs/
  run.py                        # New CLI entry point (~220 lines; replaces run_study.py)
  graphs/
    baseline.json               # Current 16-node payload (r1_gemini_example_graph.json)
  cases/
    default_cases.json          # Default orbit, beta grid, duty grid, boundary presets
  tcs/
    __init__.py
    types.py                    # CHANGED: trim Level, Band, Corner, FinishState, Finish
    env.py                      # KEPT unchanged (orbit, eclipse, face_fluxes, ENV_HOT/COLD)
    radiation.py                # KEPT unchanged (patches, MC view factors, Gebhart, links)
    network.py                  # KEPT unchanged (compile, validate, flows, switches, schedule)
    solve.py                    # KEPT unchanged (steady, steady_branches, BDF2 transient, cyclic)
    coatings.py                 # NEW (~60 lines): 3 EOL coatings only (replaces finishes.py)
    graph.py                    # NEW (~280 lines): JSON loader, strict schema parser, dataclasses
    geometry.py                 # NEW (~250 lines): 2D rect cutouts, pose rotation, disk VF cache
    validate.py                 # NEW (~280 lines): pre-solve & post-solve validation + text/JSON
    resolved.py                 # NEW (~200 lines): builds & writes resolved_graph.json
    boundaries.py               # CHANGED (~320 lines, down from 1,396): graph-driven build_case
    reporting.py                # NEW (~180 lines): summary rows, heat_flows, energy_check
    html_view.py                # NEW (~350 lines): standalone HTML graph viewer & heat-flow map
    cases/
      __init__.py
      config.py                 # NEW (~150 lines): CasesConfig dataclasses & JSON loader
      on_facility.py            # NEW (~180 lines): Case (a) powered vs beta (hot & cold cyclic)
      duty_cycle.py             # NEW (~180 lines): Case (b) duty-cycle sweep (cyclic)
      off_facility.py           # NEW (~220 lines): Case (c) orientation survey + cooldown
      power_on.py               # NEW (~160 lines): Case (d) cold power-on + operational startup
      runner.py                 # NEW (~180 lines): orchestrates cases, worker pool, CSV/summary
    charts/
      __init__.py
      style.py                  # NEW (~80 lines): Okabe-Ito 3-coating palette, Figure helpers
      time_series.py            # NEW (~160 lines): Chart 1 (node temp vs time)
      sweeps_bars.py            # NEW (~220 lines): Chart 2 (min/max vs beta/duty) & Chart 3 (bars)
  tests/
    test_env.py                 # KEPT
    test_radiation.py           # KEPT
    test_network.py             # KEPT
    test_solve.py               # KEPT
    test_review_m1.py           # KEPT
    test_coatings.py            # NEW
    test_graph.py               # NEW
    test_geometry.py            # NEW
    test_validate.py            # NEW
    test_resolved.py            # NEW
    test_boundaries.py          # NEW
    test_cases.py               # NEW
    test_charts.py              # NEW
    test_html_view.py           # NEW
    test_golden_baseline.py     # NEW (frozen nominal regression check)
    test_cli.py                 # NEW
  research/                     # KEPT untouched
  archive/                      # Historical v1 artifacts (RESULTS.md, core_breakdown.html)
  .cache/                       # Git-ignored view-factor disk cache (.npz)
  runs/                         # Git-ignored per-run output folders
```

### Existing Modules Disposition

| Old module | Lines | Action | Replaced by |
|---|---:|---|---|
| `tcs/env.py`, `radiation.py`, `network.py`, `solve.py` | 2,050 | **Keep unchanged** | Same (physics core) |
| `tcs/types.py` | 488 | **Trim** (~360) | Drop `Level`, `Band`, `Corner`, `FinishState`, `Finish` |
| `tcs/boundaries.py` | 1,396 | **Rewrite lean** (~320) | `tcs/boundaries.py` + `tcs/reporting.py` |
| `tcs/finishes.py` | 278 | **Delete** | `tcs/coatings.py` (3 EOL coatings) |
| `tcs/payload.py` | 1,424 | **Delete** | `tcs/graph.py`, `geometry.py`, `validate.py`, `resolved.py` |
| `tcs/studies.py` | 3,319 | **Delete** | `tcs/cases/{on_facility,off_facility,power_on,runner}.py` |
| `tcs/duty_cycle.py` | 1,897 | **Delete** | `tcs/cases/duty_cycle.py` |
| `tcs/design_search.py` | 1,025 | **Delete** | Removed (owner decision #6) |
| `tcs/plots.py` | 5,051 | **Delete** | `tcs/charts/{style,time_series,sweeps_bars}.py` + `html_view.py` |
| `run_study.py` | 1,171 | **Delete** | `run.py` |

Every new module follows project conventions: `@dataclass(slots=True, frozen=True)`, full strict
mypy annotations, docstrings on every class and function, no `**kwargs`, no callable dispatch
tables, ASCII only, line length 100, SI units with Kelvin inside Python and deg C in JSON/reports.

---

## 3. Graph File Schema (`graphs/*.json`)

JSON is chosen over TOML or YAML because it uses Python's standard library (`json`), embeds
directly into the standalone HTML viewer without translation, handles nested lists of rectangles
cleanly, and produces unambiguous line-oriented diffs when formatted with 2-space indentation.

### Units, Body Frame, Naming, and Provenance

- **Units:** Every numeric field carries an explicit unit suffix: `_m`, `_kg`, `_j_per_kg_k`,
  `_kg_per_m3`, `_w_per_k`, `_w`, `_deg`, and `_c`. Temperatures in JSON are in **deg C** (matching
  `INPUTS.md` and engineering datasheets) and are converted to **kelvin** (`c_to_k`) immediately on
  load so all model internals remain strictly in kelvin.
- **Body frame (fixed, matching `tcs/types.py`):**
  - `+x`: stowed lens direction (ram on-facility in `+XVV`).
  - `+y`: starboard kickplate outward normal (motor side).
  - `+z`: open aperture side (nadir on-facility in `+XVV`). Mounting plate sits on `-z` (`z = 0`).
  - Right-handed (`x cross y = z`).
- **Naming rules:**
  - All IDs (`nodes[*].id`, `surfaces[*].id`, `openings[*].id`, `conductors[*].id`, material keys,
    pose keys, power mode keys) must be lowercase ASCII snake_case: `^[a-z][a-z0-9_]*$`.
  - Reserved IDs prohibited for user diffusion nodes: `space`, `hw_sink`, `facility`, `tray`, and
    anything starting with `open_`. Boundary nodes are attached per mission phase, not authored as
    payload nodes.
- **Provenance tags:** Every material, node, mass item, surface, opening, conductor, mount, and
  optical override carries `"tag"` in `{"GIVEN", "VERIFIED", "DERIVED", "ASSUMED", "SNIPPET",
  "OPEN"}` plus an optional `"note"` string (ASCII). Tags appear in validation summaries and in
  the HTML viewer when clicking any element.

### Top-Level Fields

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | `int` | Must be `1`. Loader rejects unknown versions and unknown keys. |
| `name` | `str` | Short identifier for this payload configuration. |
| `description` | `str` | One-line engineering note on what distinguishes this graph. |
| `reference_mass_kg` | `float \| null` | Optional target total mass (6.1 kg) for validation check. |
| `frame` | `object` | Human-readable frame reminder stored in the file for self-documentation. |
| `materials` | `dict[str, Material]` | `cp_j_per_kg_k` (required), `rho_kg_per_m3` (optional), `tag`, `note`. |
| `mount` | `object` | `node` (e.g. `"plate"`), `on_facility_g_w_per_k` (e.g. `0.05`), `tag`, `note`. |
| `poses` | `dict[str, PoseSpec]` | `"operating"` (identity) plus named rigid rotations (`group`, `pivot_m`, `axis`, `angle_deg`). |
| `power_modes` | `dict[str, dict[str, float]]` | Named operating power maps (`node_id -> watts`): `unpowered`, `idle`, `imaging`, `heater`. |
| `openings` | `list[OpeningSpec]` | Black cavity aperture rectangles closing the enclosure for ray tracing. |
| `nodes` | `list[NodeSpec]` | Physical diffusion nodes (mass, limits, surfaces). |
| `conductors` | `list[ConductorSpec]` | Internal conduction links (fixed `g_w_per_k` or optional `switch`). |

### Node Heat Capacity (Mass + Material)

Every node defines a non-empty `"mass"` list of `{item, mass_kg, material, tag}` entries:

```json
"mass": [
  {"item": "plate_al", "mass_kg": 1.0125, "material": "al_6061", "tag": "DERIVED"},
  {"item": "strap_cu_share", "mass_kg": 0.0725, "material": "copper", "tag": "ASSUMED"},
  {"item": "fasteners_share", "mass_kg": 0.075, "material": "fasteners", "tag": "ASSUMED"}
]
```

The loader computes `capacitance_j_per_k = sum(p.mass_kg * materials[p.material].cp_j_per_kg_k)`
and sums `mass_kg` across all nodes to verify the mass budget. Using a uniform list (one line for
single-material nodes, multiple lines for composite nodes) avoids two competing ways to define
heat capacity and preserves exact mass bookkeeping.

### Surfaces, Geometry, and Cutouts (`masked_by`)

Each node has `"surfaces": [...]` (empty list `[]` for internal-only nodes like `end_fitting`,
`eps`, `kick_port_jetson`). Each surface is an axis-aligned rectangle:

```json
{
  "id": "port_outer",
  "exposure": "exterior",
  "center_m": [0.0, -0.075, 0.075],
  "size_m": [0.2, 0.15],
  "normal": "-y",
  "masked_by": ["jetson_outer"],
  "tag": "GIVEN",
  "note": "0.200 m x 0.150 m outer face minus Jetson footprint"
}
```

- **`normal`:** one of `"+x"`, `"-x"`, `"+y"`, `"-y"`, `"+z"`, `"-z"`.
- **`size_m`:** `[d1, d2]` in alphabetical order of the two non-normal axes:
  - `+/-x` normal -> `[dy, dz]`
  - `+/-y` normal -> `[dx, dz]`
  - `+/-z` normal -> `[dx, dy]`
  This prevents cyclic-axis sign confusion when editing by hand. `tcs/geometry.py` converts each
  rectangle into a right-handed `tcs.types.Patch` whose `edge_u x edge_v` aligns with `normal`.
- **`exposure`:** `"exterior"` or `"cavity"`.
  - `"exterior"` surfaces are treated as convex outward-facing faces: they receive direct solar,
    albedo, and Earth IR from `tcs.env.face_fluxes`, and radiate to `space`, `hw_sink`, and
    `facility`/`tray` using the direction's view shares.
  - `"cavity"` surfaces plus `"openings"` form a closed enclosure ray-traced by
    `tcs.radiation.view_factors`. Openings store their outward normal (`+z`, `+x`); `geometry.py`
    emits their ray-trace patches inward (`-z`, `-x`) and uses their outward normal for incoming
    orbital flux.
- **`masked_by` (optional list of surface IDs):** eliminates tedious manual tiling around cutouts!
  Instead of splitting `port_outer` into 4 strips around `jetson_outer`, or splitting
  `assembly_front` into 8 strips around two lenses, or splitting `open_x` into 4 strips around
  `cover_inner`, you write the full rectangle once and list `"masked_by": ["jetson_outer"]`.
  `tcs/geometry.py` performs deterministic 2D rectangle subtraction to produce exact
  non-overlapping `Patch` objects. Resizing the Jetson, a lens, or the cover is then a single
  edit to one `size_m` pair.

### Handling Uncoatable Surfaces (Explicit `optical_override`)

Per fixed decision #4, there are **no per-surface finish-name fields** (`black_anodize`,
`polished_al`, etc. do not exist in the schema or code). By default, every `"exterior"` and
`"cavity"` surface omits optical properties and inherits the single swept EOL coating (`az93`,
`silver_teflon_10mil`, or `silver_teflon_5mil`).

When a physical surface cannot accept the swept coating (e.g., lens glass, a conformal-coated PCB
underside, or a commercial motor housing), it must declare an explicit `"optical_override"` object:

```json
"optical_override": {
  "absorptance": 0.70,
  "emittance": 0.855,
  "reason": "Optical lens glass cannot carry thermal paint or silver Teflon tape",
  "tag": "ASSUMED"
}
```

Why this design works:
1. It is **impossible to hide**: `validate` prints a dedicated `"Optical Overrides"` table listing
   every overridden surface and its `reason`, `resolved_graph.json` flags `"coating_source":
   "override"`, and `graph_view.html` puts a visible badge on every node with an override.
2. Removing an exception (for example, adding a coated shield over the Jetson) is deleting the
   `"optical_override"` block.
3. Open Question #1 (Section 17) asks you which surfaces should carry overrides in the baseline.

### Temperature Limits and Boundary Nodes

- **Limits:** Every node carries `"limits_c"` with `cold_survival_c`, `min_turn_on_c`, and
  `hot_operating_c` (each `float` or `null`). Unlimited structural nodes set all three to `null`.
- **Boundary nodes:** External boundaries (`space` at 3 K, `hw_sink`, `facility`, `tray`) are NOT
  hardcoded in the payload graph file because they depend on mission phase and hot/cold
  environment. They are attached by `tcs/boundaries.py` from the case definition (Section 5), and
  shown as dashed boundary nodes in `graph_view.html` and `heat_flow_*.html`.

---

## 4. Worked Example and Copy-and-Edit Workflow

The full 16-node, 20-conductor, 38-surface, 2-opening current payload is written in full in
`r1_gemini_example_graph.json`. Its totals match the current nominal model exactly:
- Total mass: **6.100 kg** across 16 nodes.
- Total heat capacity: **4,834.74 J/K**.
- All 20 nominal conductors match `tcs/payload.py` at `CORNER_NOMINAL`.
- All 13 exterior surfaces and all 25 cavity surfaces + 2 openings reproduce the exact areas
  (e.g., `port_outer` net 0.0210 m^2, `stbd_outer` net 0.0251 m^2, `assembly_front` net
  0.00525 m^2, `open_x` net 0.01375 m^2) and close the cavity with zero ray leak in both poses.

### Creating a Second Graph File (Copy-and-Edit Example)

Suppose you want to test adding `0.04 m^2` of exposed mounting plate (`0.20 m x 0.20 m` margin),
upgrading the camera strap from `0.16` to `0.50 W/K`, and putting a coated shield over the Jetson
PCB. You copy `graphs/baseline.json` to `graphs/v2_plate04_strap05.json` and make only four small
edits:

```diff
-  "name": "baseline",
+  "name": "v2_plate04_strap05",
-  "description": "Current 16-node PACT payload baseline...",
+  "description": "Baseline + 0.04 m^2 exposed plate + 0.50 W/K camera strap + coated Jetson shield",

   // 1. On node "jetson" -> surface "jetson_outer": delete the optical_override block
-          "optical_override": { ... },

   // 2. On node "plate" -> surfaces: append one exterior +z rectangle (0.20 m x 0.20 m = 0.04 m^2)
+        {
+          "id": "plate_exposed",
+          "exposure": "exterior",
+          "center_m": [0.0, 0.175, 0.0],
+          "size_m": [0.2, 0.2],
+          "normal": "+z",
+          "tag": "ASSUMED",
+          "note": "0.04 m^2 exposed mounting plate margin"
+        }

   // 3. On conductor "strap_camera": raise conductance to 0.50 W/K
-      "g_w_per_k": 0.16,
+      "g_w_per_k": 0.50,
```

No code changes, no `DesignConfig` flags, and `diff -u` shows the entire design change in 15 lines.

---

## 5. What Belongs in the Graph File vs. Elsewhere

**Rule of thumb:** anything that is part of the physical flight hardware lives in the graph file;
anything that describes the environment, mission phase, or sweep lives outside it.

| Concern | Lives in | Details |
|---|---|---|
| Nodes, masses, materials, limits | `graphs/<name>.json` | Hardware definition |
| Surfaces (3D rects), cutouts, openings | `graphs/<name>.json` | Hardware geometry |
| Optical overrides (uncoatable faces) | `graphs/<name>.json` | Explicit hardware exception |
| Internal conductors (and optional switches) | `graphs/<name>.json` | Hardware thermal paths |
| Mount node & on-facility isolator G | `graphs/<name>.json` | Payload mechanical mount choice |
| Imaging-assembly poses (`operating`, `stowed`) | `graphs/<name>.json` | Hardware articulation (pivot, axis, angle) |
| Hardware power modes (`unpowered`, `idle`, `imaging`, `heater`) | `graphs/<name>.json` | Node-keyed watts stay in sync when nodes are edited |
| The 3 EOL coatings (`az93`, `silver_teflon_10mil`, `silver_teflon_5mil`) | `tcs/coatings.py` | Fixed 6-month EOL properties (`a, e`) + specular/adhesive flags |
| Orbit & hot/cold natural environments | `tcs/env.py` + `cases/default_cases.json` | 410 km altitude; `ENV_HOT` (1414, 0.31, 274) and `ENV_COLD` (1322, 0.16, 200) |
| Mission-phase boundaries | `cases/default_cases.json` | On-facility: facility 30/0 C, hw_sink +50/-50 C, stbd 0.75 blocked, carrier 0.45x0.24 m, `+XVV`. Off-facility: hw_sink -40 C, adiabatic (and optional 1 m^2 tray). |
| Duty-cycle & operating schedules | `cases/default_cases.json` | Imaging window = noon-centered, clipped to sunlit arc; duty grid `0.0..1.0` step `0.1`; beta grid `[-75..+75]` (13 points) |
| Case definitions & solver numerics | `cases/default_cases.json` | `dt_s = 15 s`, `tol_k = 0.01 K`, `max_orbits = 60`, `n_steps = 360`, cooldown 24 h from 20 C, power-on 8 h, startup 10 orbits |

Note on carrier plane view fractions: `tcs/boundaries.py` previously imported hardcoded payload
dimensions (`0.200 m x 0.150 m x 0.150 m`) from `payload.py`. Now `geometry.py` computes the
payload exterior bounding box from the graph's surfaces, so resizing the payload automatically
updates the perpendicular-rectangle view factor to the carrier plate or transfer tray.

### The 3 Fixed EOL Coatings (`tcs/coatings.py`)

Single 6-month EOL values taken from `INPUTS.md` 8A.1 and `coatings_and_passive_options_review.md`:

| Key | Label | EOL absorptance | EOL emittance | Specular | Min adhesive temp |
|---|---|---:|---:|---|---|
| `az93` | AZ-93 | 0.16 | 0.91 | No | None |
| `silver_teflon_10mil` | Silver Teflon 10 mil | 0.10 | 0.85 | Yes | -40 C |
| `silver_teflon_5mil` | Silver Teflon 5 mil | 0.09 | 0.78 | Yes | -40 C |

---

## 6. Nonlinear Elements (Switched Conductors)

**Decision: Keep optional switched conductors in the graph schema; delete all hardcoded heat-pipe
and lens-switch toggles from Python.**

Rationale:
1. **Zero solver maintenance cost:** `tcs/network.py` and `tcs/solve.py` already implement
   `ThermalSwitch` cleanly (latching hysteresis updated only between steps, smooth 8th-order power
   limit `q_max_w`, branch enumeration for steady state, full unit tests).
2. **Real future design utility:** While the Jetson heat pipe had negligible effect (0.03 K), the
   off-facility cold survival problem (-73 C to -95 C on lenses) remains open. Keeping a generic
   switched conductor lets you test a paraffin thermal switch or thermal diode on any link simply
   by editing JSON, without modifying code.
3. **Zero complexity when unused:** Plain conductors just set `"g_w_per_k"`. The baseline graph
   has zero switches. A switched conductor omits `"g_w_per_k"` and provides `"switch"`:

```json
{
  "id": "strap_camera",
  "node_a": "end_fitting",
  "node_b": "backstop",
  "switch": {
    "g_on_w_per_k": 0.136,
    "g_off_w_per_k": 0.016,
    "t_on_c": 5.0,
    "t_off_c": 0.0,
    "sense": "node_b",
    "q_max_w": null,
    "initial_on": false
  },
  "tag": "ASSUMED",
  "note": "Paraffin thermal switch in series with 0.16 W/K camera strap"
}
```

Validation enforces `t_off_c <= t_on_c`, `g_on >= 0`, `g_off >= 0`, `q_max_w > 0` (or `null` for
unlimited), and mutual exclusion between `"g_w_per_k"` and `"switch"`.

---

## 7. The Resolved-Graph File (`resolved_graph.json`)

Every `view` or `run` command writes `<run_dir>/resolved_graph.json` (deterministic key order,
2-space indent, ASCII only). See `r1_gemini_example_resolved.json` for a concrete example.

### Contents
1. **`meta`:** input graph path, SHA-256 hash, computed exterior bounding box `(x, y, z)`, total
   mass (kg), total capacitance (J/K), total exterior area (m^2), ray-tracing settings.
2. **`validation_summary`:** pass/fail, error/warning counts, full list of `optical_overrides`,
   provenance tag counts.
3. **`nodes`:** every node with computed `total_mass_kg`, `capacitance_j_per_k`, `limits_c`, and
   per-surface `gross_area_m2`, `net_area_m2` (after `masked_by` cutouts), `patch_count`, and
   `coating_source` (`"swept"` or `"override"`).
4. **`conductors`:** every conductor with resolved conductance or switch parameters.
5. **`poses` (`operating` and `stowed`):**
   - `vf_cache_key`, `vf_cache_hit`, `leak_fraction`, `max_reciprocity_error`, `max_row_sum_error`.
   - `enclosure_surfaces_m2` and sparse non-zero view factors `F_ij >= 1e-4`.
   - `by_coating` (for each of the 3 coatings):
     - Every non-zero cavity radiation link `cav:<node_a>:<node_b>` with `area_factor_m2` AND
       linearized `g_rad_300k_w_per_k = 4 * sigma * 300^3 * area_factor_m2` so you can compare
       radiation paths directly against conductive straps in W/K.
     - `opening_absorbed_fractions` (solar and IR fractions per node + escape fraction).
     - `exterior_rad_links_on_facility` (`eps_area_m2` split to `space`, `hw_sink`, `facility`).
6. **`reference_env_loads_w`:** orbit-average incident and absorbed Sun, albedo, and Earth-IR
   watts per surface for anchor cases (`on_hot` at `beta = 0` and `beta = +75`, `az93`), letting
   you sanity-check environmental loads directly in the resolved file.

### How You Use It
- **First-time audit:** Check that every surface's `net_area_m2` matches your CAD expectations,
  `leak_fraction` is near `0`, `total_mass_kg` equals `6.1 kg`, and `g_rad_300k_w_per_k` on
  imaging-to-cavity links is physically reasonable.
- **Change review:** Run `diff -u runs/prev/resolved_graph.json runs/new/resolved_graph.json`
  (or `run.py compare`) to confirm that resizing or moving a part changed ONLY the intended areas,
  view factors, radiation links, and Sun/Earth loads.

---

## 8. Validation Rules and When Validation Runs

Validation runs in two stages and outputs both `validation_report.txt` (plain ASCII summary) and
`validation_report.json` (machine-readable).

### Stage 1 -- Pre-Solve (runs on `validate`, `view`, `heatflow`, and before `run`)

Hard **ERRORS** abort execution (exit code 1). **WARNINGS** are printed and logged without
aborting.

| Category | Check | Severity |
|---|---|---|
| Schema & naming | `schema_version == 1`; required keys present; unknown keys rejected (catches typos); IDs match `^[a-z][a-z0-9_]*$`; no duplicates; no reserved node names | Error |
| Mass & capacity | Every node has >= 1 mass entry; `mass_kg > 0`; material exists; `cp > 0` | Error |
| Mass budget | `total_mass_kg` differs from `reference_mass_kg` by > 1% | Warning |
| Conductors | Both endpoints exist; `node_a != node_b`; `g_w_per_k >= 0` finite; exactly one of `g_w_per_k` or `switch`; switch `t_off_c <= t_on_c` and `q_max_w > 0` | Error |
| Conductor sanity | `g_w_per_k == 0`, `g_w_per_k > 100 W/K` (likely unit typo), or duplicate parallel conductors between the same node pair | Warning |
| Limits | Where set: `cold_survival_c <= min_turn_on_c < hot_operating_c`, inside `[-270, 500] C` | Error |
| Power modes | Every node in `power_modes` exists; all watts >= 0 and finite; required modes (`unpowered`, `idle`, `imaging`, `heater`) present | Error |
| Mount | `mount.node` exists; `on_facility_g_w_per_k >= 0` | Error |
| Optical overrides | `0 <= absorptance <= 1`, `0 <= emittance <= 1`, non-empty `reason`; all overrides printed in a dedicated report table | Error (range) / Info (list) |
| Geometry | `size_m > 0`; finite `center_m`; valid `normal`; `masked_by` targets exist, are coplanar, and lie inside parent rectangle with non-negative residual area | Error |
| Patch overlap | No unintended overlap between coplanar surfaces on the same exposure after cutout subtraction | Error |
| Pose clearance | Rotated pose group exists; rotated surfaces remain inside cavity bounds (no wall penetration) | Error |
| Cavity closure | Ray-traced `leak_fraction <= 0.001` for every pose; reciprocity & row-sum errors `<= 1e-9` | Error |
| Connectivity | Every diffusion node has a conductive or radiative path with positive G / area factor to an external boundary (no orphan nodes) | Error |
| Island / internal | Diffusion node with zero conductors (radiation-only island) -> Warning; nodes with zero surfaces -> Info list | Warning / Info |

### Stage 2 -- Post-Solve (runs automatically at the end of `run` and `heatflow`)

| Check | Criterion | Severity |
|---|---|---|
| Convergence | Every steady solve residual `< 1e-6 W`; every cyclic solve `converged == True` (`cycle_error_k` within `tol_k`) | Error |
| Energy balance | Relative imbalance `|load - rejected - stored| / max(|load|, |rejected|, 1e-12) <= 1e-3` (cyclic/transient) or `<= 1e-6` (steady) | Error |
| Physical bounds | All solved temperatures finite and in `[3 K, 1000 K]` | Error |
| Coating flags | Report whether any surface under `silver_teflon_5mil` or `silver_teflon_10mil` dropped below `-40 C` (adhesive limit) and note specular flag | Info |

---

## 9. Interactive HTML Graph View (`graph_view.html` and Heat-Flow Map)

`tcs/html_view.py` generates a **single, self-contained HTML file** (embedded SVG, CSS, vanilla
JavaScript, and JSON data; zero external libraries, zero CDN requests, zero local web server).
Double-click it from Windows Explorer or open it directly via `file://`.

### Layout Approach

A force-directed graph rearranges itself unpredictably across edits, making it hard to verify a
change. Instead, the viewer uses a **deterministic four-zone semantic layout** with interactive
drag, pan, and zoom:

1. **Zone 1 (left) -- Imaging assembly (`group == "imaging"`):** lenses at top, cameras below,
   `camera_mount` and `end_fitting` beneath.
2. **Zone 2 (center-left) -- Interface/mounted components:** `motor_stator`, `jetson`, `eps`,
   `cover`.
3. **Zone 3 (center-right) -- Structure & radiators:** `backstop`, `kick_stbd`,
   `kick_port_jetson`, `kick_port_rest`, `plate`.
4. **Zone 4 (right) -- External boundaries (dashed boxes):** `space (3 K)`, `hw_sink`,
   `facility` (or `tray`).

Nodes are spaced automatically within their zone even when you add or delete nodes. You can drag
any node to inspect crowded areas, zoom/pan with the mouse, and click `Reset layout` to restore
zone positions.

### Visual Styling and Controls

- **Nodes:** Rounded boxes showing node ID and capacitance (J/K). Small indicator pills mark heat
  sources (`W`), limited nodes (`LIM`), and optical overrides (`OVR`). Boundary nodes use dashed
  outlines.
- **Conductive links:** Solid warm-amber lines, stroke width scaled with `log10(G)` (or `|Q|` in
  heat-flow mode). Switched conductors draw as dash-dot lines with an `SW` label.
- **Radiative links:** Dashed blue/teal curved arcs so they never hide behind straight conductive
  lines.
- **Toolbar controls:**
  - Checkboxes: `[x] Conductors`, `[x] Cavity radiation`, `[x] Exterior radiation`.
  - Threshold slider: `Hide radiation links below X W/K` (default `0.005 W/K` in graph view,
    `0.05 W` in heat-flow mode) so the 66 cavity pairs stay readable while still allowing `0` to
    audit every tiny link.
  - Pose dropdown (`operating` / `stowed`) and Coating dropdown (`az93` / `silver_teflon_10mil` /
    `silver_teflon_5mil`) in `graph_view.html` to inspect how pose and coating change derived links
    live without regenerating the file.
  - `Download SVG` button to save a clean vector graphic at any time.

### What Clicking Shows (Right-Hand Inspector Drawer)

- **Click a Node:** ID, group, provenance `tag` + `note`, total mass and itemized mass table,
  capacitance (J/K), temperature limits (deg C), power in every mode (W), complete surfaces table
  (exposure, normal, size, net area, swept vs override + reason), and clickable lists of attached
  conductors and radiation links.
- **Click a Conductor:** ID, endpoints, `g_w_per_k` (or full switch parameters), `tag` + `note`.
- **Click a Radiation Link:** ID, endpoints, `area_factor_m2`, `G_rad @ 300 K (W/K)`, and
  underlying view factor `F_ij`.

### How the Heat-Flow Map (Chart 4) Reuses the Viewer

`heat_flow_<case>_<coating>.html` is produced by the **exact same `html_view.py` template**,
simply passing an additional `flows` JSON block from a solved case:
- Nodes display orbit-mean `T_mean` (deg C) and `[T_min, T_max]`, plus total heat in `Q_in (W)`.
- Links gain directional arrowheads pointing along positive heat flow, thickness proportional to
  `|Q|`, and inline watt labels on links above the display threshold.
- Clicking a node shows its full node heat budget (`Q_int + Q_env_abs - Q_cond_out - Q_rad_out =
  residual`). Clicking a link shows orbit-mean `Q (W)`, peak `Q (W)`, and endpoint `dT (K)`.
- A collapsible, sortable **Heat-Flow Table** below the SVG lists every conductor (W), every
  radiation link (W), every exterior surface (absorbed W and net radiated W), every opening (W),
  and the global energy balance (`Internal + Env Absorbed = Radiated + Mount + Stored`). The exact
  same table is written as `tables/heat_flow_<case>_<coating>.csv`.

---

## 10. The Four Chart Types (Plain Performance Charts)

All static charts use `matplotlib.figure.Figure` directly (no `pyplot`), 200 dpi PNG, plain white
axes, temperatures in deg C, and **no embedded pass/fail verdicts or traffic-light shading**.
Consistent Okabe-Ito 3-coating colors everywhere:
- `az93`: `#0072b2` (blue)
- `silver_teflon_10mil`: `#e69f00` (orange)
- `silver_teflon_5mil`: `#56b4e9` (sky blue)

By default, multi-panel charts plot all nodes that have at least one limit defined (8 nodes on the
baseline, in a 2x4 panel grid). Passing `--all-nodes` plots every payload node. Horizontal dashed
limit lines (`Hot`, `Turn-on`, `Survival`) are drawn and labeled in plain text inside each panel.

| # | Chart type | File naming (one file per...) | Axes & content |
|---|---|---|---|
| 1 | **Node temp vs. time** | `charts/temp_vs_time_on_hot_beta<B>.png` (governing beta, 0, +75)<br>`charts/temp_vs_time_on_cold_beta<B>.png` (governing beta, 0, -75)<br>`charts/temp_vs_time_cooldown.png`<br>`charts/temp_vs_time_power_on.png`<br>`charts/temp_vs_time_startup.png` | **One file per transient scenario.** 1 panel per limited node. x = time (`min` for 1 orbit with eclipse/imaging shading, `h` for cooldown/power-on, `orbits` for startup); y = temp (deg C). One curve per coating (cooldown adds dashed line for median attitude alongside solid coldest attitude). Node limit lines drawn. |
| 2 | **Per-node orbit min/max vs. sweep** | `charts/minmax_vs_beta.png`<br>`charts/minmax_vs_duty.png` (at governing hot beta)<br>`charts/minmax_vs_duty_beta0.png` (at beta 0) | **One file per 1D sweep.** 1 panel per limited node. x = solar beta (`-75` to `+75 deg`) or duty cycle (`0` to `100%`, vertical dotted line at sunlit-arc ceiling); y = temp (deg C). For each coating: solid line = hot-case orbit max, dashed line = cold-case (or hot-case) orbit min. Node limit lines drawn. |
| 3 | **Coating comparison bars** | `charts/coating_comparison_on_facility.png`<br>`charts/coating_comparison_off_facility.png` | **One file per mission phase.** x = limited nodes; y = temp (deg C). Three grouped vertical range bars per node (one per coating) spanning worst cold minimum to worst hot maximum across all betas (and orientations for off-facility, with a tick mark at median cold orientation). Numeric min/max labels at bar ends; limit brackets marked per node. |
| 4 | **Heat-flow map** | `charts/heat_flow_on_hot_<coating>.html` + `tables/heat_flow_on_hot_<coating>.csv`<br>`charts/heat_flow_on_cold_<coating>.html` + `tables/heat_flow_on_cold_<coating>.csv` | **One file per anchor case** (default: worst hot beta & worst cold beta for `az93`; any case/coating on demand via `run.py heatflow`). Interactive SVG graph with watts on links/nodes plus complete sortable table of every link and every surface. |

Total outputs per full run: **~10 PNG charts + 2 heat-flow HTML maps + 1 graph inspector HTML**.

---

## 11. Output Layout per Run, Runtime, and Caching

### Per-Run Output Layout

Every `run` writes to its own folder so runs of different graph files never overwrite each other
and remain directly comparable (`runs/<graph_stem>_<YYYYMMDD_HHMMSS>/`, or `--out DIR`):

```
runs/baseline_20261130_142000/
  input_graph.json                      # Exact snapshot of graph input
  input_cases.json                      # Exact snapshot of case settings
  resolved_graph.json                   # Derived areas, view factors, links, reference env loads
  validation_report.txt                 # Plain ASCII pre-solve + post-solve report
  validation_report.json                # Structured validation report
  graph_view.html                       # Interactive graph inspector
  summary.json                          # Headline worst hot/cold per node & coating + timings
  tables/
    on_facility_beta.csv                # Case (a): node min/max/mean vs beta, env, coating
    on_facility_histories.csv           # Converged orbit time series for plotted betas
    duty_cycle.csv                      # Case (b): node min/max/mean vs duty, beta, coating
    off_facility_survey.csv             # Case (c): attitude x beta steady temps, per coating
    cooldown.csv                        # Case (c): cooldown histories + threshold crossing hours
    power_on.csv                        # Case (d): cold power-on + startup histories
    heat_flow_on_hot_az93.csv           # Case (a) anchor heat flows (every link & surface)
    heat_flow_on_cold_az93.csv
  charts/
    temp_vs_time_*.png
    minmax_vs_beta.png
    minmax_vs_duty.png
    minmax_vs_duty_beta0.png
    coating_comparison_on_facility.png
    coating_comparison_off_facility.png
    heat_flow_on_hot_az93.html
    heat_flow_on_cold_az93.html
```

### Runtime and Caching

Measured directly on the existing physics core on this machine:
- Cavity ray-tracing (`200,000` rays/surface, 14 surfaces, 39 patches): **5.5 s per pose** (~11 s
  for `operating` + `stowed`).
- One cyclic orbit solve (`dt = 15 s`, `tol = 0.01 K`, ~7 orbits): **0.80 s** single-threaded.

Two caches keep iteration fast:
1. **Persistent disk cache for view factors (`.cache/vf_<sha256_16>.npz`):**
   - Key = SHA-256 of canonical sorted patch geometry (rounded to `1e-12 m`), `n_rays`, `seed`,
     and `max_leak`.
   - Stored as compressed NumPy `.npz` (`names`, `areas_m2`, `f`, `leak_fraction`) -- no pickle.
   - Editing conductors, masses, limits, powers, or exterior faces hits the cache (**~0.01 s**
     instead of 11 s). Editing cavity geometry misses once (~11 s) and caches automatically.
2. **In-memory environmental flux cache (`cached_face_fluxes`):**
   - All 3 coatings share identical geometry, attitudes, and betas, so `face_fluxes` runs once per
     `(attitude, beta, env)` and is reused across all 3 coatings.

### Expected Wall-Clock Runtime (One Graph File, All 3 Coatings, All 4 Cases)

| Workload | Single core | 8-16 workers (`ProcessPoolExecutor`) |
|---|---:|---:|
| `validate` / `view` (cached VF) | < 0.5 s | < 0.5 s |
| `validate` / `view` (new cavity geometry) | ~11 s | ~6 s |
| Case (a): on-facility beta (3 coatings x 2 envs x 13 betas = 78 cyclic) | ~45 s | ~8 s |
| Case (b): duty sweep (3 coatings x 11 duties x 2 betas = 66 cyclic) | ~38 s | ~7 s |
| Case (c): off-facility (224 att x 5 betas x 3 coatings x 2 envs steady + 6 cooldown) | ~22 s | ~5 s |
| Case (d): power-on + startup (3 coatings x 2 transients) | ~4 s | ~2 s |
| Charts + HTML + resolved graph | ~3 s | ~3 s |
| **Total full `run` (cached VF)** | **~110 s** | **~25 s** |
| **Quick check (`run --quick`: 5 betas, 5 duties, 24 att)** | **~12 s** | **~5 s** |

---

## 12. Command-Line Interface (`run.py`)

Run from the repository root with `uv run python thermal_coating_study/run.py <command>`:

```powershell
# 1. Validate a graph (schema, geometry, ray-trace closure, connectivity)
uv run python thermal_coating_study/run.py validate graphs/baseline.json

# 2. Generate standalone interactive HTML graph view + resolved graph (no solve)
uv run python thermal_coating_study/run.py view graphs/baseline.json --out runs/baseline_preview

# 3. Full analysis: validate, resolve, solve all 4 cases x 3 coatings, generate all charts
uv run python thermal_coating_study/run.py run graphs/baseline.json

# 3b. Fast check during iteration (--quick, or subset of cases / custom output dir)
uv run python thermal_coating_study/run.py run graphs/v2.json --quick
uv run python thermal_coating_study/run.py run graphs/v2.json --only on_facility,duty --out runs/v2_check

# 4. Generate a heat-flow map for any single operating point (~2 s)
uv run python thermal_coating_study/run.py heatflow graphs/v2.json --case on_hot --beta 0 --coating az93 --duty 0.5

# 5. Rebuild charts from an existing run directory without re-solving (~2 s)
uv run python thermal_coating_study/run.py plot runs/baseline_20261130_142000 --all-nodes

# 6. Diff two runs (graph changes, resolved-graph changes, per-node temperature deltas)
uv run python thermal_coating_study/run.py compare runs/baseline_20261130_142000 runs/v2_20261130_150500
```

Common flags on `run`: `--cases cases/custom.json`, `--coatings az93,silver_teflon_10mil`,
`--workers N` (default CPU count; `1` disables pool), `--out DIR`, `--no-cache`, `--all-nodes`.

---

## 13. Agent Edit Workflow and Owner Review Loop

### Safe Agent Edit Checklist

1. **Copy, never overwrite baseline:** copy `graphs/prev.json` -> `graphs/<next_name>.json` and
   update `"name"` and `"description"`.
2. **Apply the requested edit:**
   - **Resize a part:** update `size_m` (and `center_m` if an edge stays fixed), update its
     `mass[*].mass_kg`, and check any cavity walls or `openings` that share edges with it.
   - **Move a part:** update `center_m` on its surfaces (and `poses.stowed.pivot_m` if shifting
     the gimbal axis).
   - **Add a node:** append to `nodes` (with mass, limits, surfaces, tag, note), connect it in
     `conductors`, and add watts to `power_modes` if it dissipates power.
   - **Delete a node:** remove from `nodes`, delete referencing entries from `conductors` and
     `power_modes`, remove its surface IDs from any `masked_by` lists, and verify openings close
     any cavity face left behind (e.g., deleting `cover` and removing `"cover_inner"` from
     `open_x.masked_by` automatically opens the full `+x` face).
3. **Run `validate` immediately:** `run.py validate graphs/<next_name>.json`. Fix any leak,
   overlap, dangling reference, or connectivity error before running thermal solves.
4. **Run and diff:** `run.py run graphs/<next_name>.json` then
   `run.py compare runs/<prev> runs/<next>`.

### Owner Review Checklist (Four Artifacts, Under 2 Minutes)

1. **`diff -u graphs/prev.json graphs/next.json`** -- confirm only the intended hardware numbers
   changed and check provenance tags (`GIVEN` vs `ASSUMED`).
2. **`diff -u runs/prev/resolved_graph.json runs/next/resolved_graph.json`** -- confirm derived
   surface areas, view factors, Gebhart links (`g_rad_300k_w_per_k`), and reference Sun/Earth loads
   moved in the physically expected direction.
3. **Open `runs/next/graph_view.html` and `runs/next/charts/heat_flow_*.html`** -- visually confirm
   node wiring, optical-override badges, and dominant watt paths.
4. **Inspect `runs/next/charts/*.png`** -- read the plain temperature curves and coating bars
   against the limit lines.

---

## 14. Test Strategy and Phased Migration Plan

### Phased Migration Plan (With Nominal Regression Gate)

Old code is NOT deleted until an automated test proves the new graph engine reproduces the old
nominal physics model.

1. **Phase 1 -- Build new graph & geometry layer alongside old code.**
   Add `tcs/coatings.py`, `graph.py`, `geometry.py`, `validate.py`, `resolved.py`, `html_view.py`,
   and `graphs/baseline.json`. Old modules stay untouched.
2. **Phase 2 -- Automated nominal regression test against `tcs/payload.py`.**
   Create a temporary regression fixture `tests/fixtures/regression_nominal.json` matching the old
   baseline's nominal corner (`DesignConfig(finish_state=FinishState.AGED)` at `CORNER_NOMINAL`,
   where cavity/assembly/Jetson/motor carry black-anodize optical overrides `a=0.70, e=0.855`).
   Run `tests/test_migration_regression.py` comparing old vs. new directly:
   - All 16 node capacitances match to `< 1e-6 J/K`.
   - All 20 fixed conductors match to `< 1e-6 W/K`.
   - All 13 exterior surface areas and normals match to `< 1e-9 m^2`.
   - Cavity view factors match in both `operating` and `stowed` poses (`max |dF| < 2e-3`, or
     `< 1e-12` when patch order and seed align).
   - Solved temperatures on 4 anchor cases (`B-HOT beta 0`, `B-HOT beta +75`, `C-COLD beta -45`,
     `A-OFF beta 0 aa0`) match to **`< 0.05 K`** (`< 1e-4 K` when sharing the same VF matrix).
   - Energy balance relative error `< 1e-4`.
3. **Phase 3 -- Build new case runners, charts, and `run.py`.**
   Implement `tcs/cases/*`, `tcs/charts/*`, `tcs/reporting.py`, simplified `tcs/boundaries.py`,
   and `run.py`. Verify full end-to-end run on `graphs/baseline.json` and review outputs with the
   owner.
4. **Phase 4 -- Freeze golden test and delete old code.**
   Convert the Phase 2 regression assertions into a standalone `tests/test_golden_baseline.py`
   (storing golden numbers so it no longer imports `payload.py`). Delete `tcs/payload.py`,
   `tcs/finishes.py`, `tcs/studies.py`, `tcs/design_search.py`, `tcs/duty_cycle.py`,
   `tcs/plots.py`, `run_study.py`, and their obsolete tests (`test_payload.py`, `test_finishes.py`,
   `test_studies.py`, `test_plots.py`, `test_review_m2.py`). Trim `Level`, `Band`, `Corner`,
   `FinishState`, and `Finish` from `tcs/types.py`.

### Ongoing Test Suite

- **Kept physics tests:** `test_env.py`, `test_radiation.py`, `test_network.py`, `test_solve.py`,
  `test_review_m1.py` (all unchanged, proving the physics core stays sound).
- **New unit tests (fast, using `n_rays=2000`, whole suite < 10 s):**
  - `test_coatings.py`: exact EOL values and flags for the 3 coatings.
  - `test_graph.py`: valid load, unit conversion (`_c -> _k`), unknown-key rejection, mass sum.
  - `test_geometry.py`: 2D `masked_by` cutout subtraction, +90 deg pose rotation, bounding box,
    disk VF cache hit/miss and invalidation when a coordinate changes.
  - `test_validate.py`: one deliberate broken-graph test per error/warning rule (orphan node, zero
    mass, inverted limits, cavity leak, coplanar overlap, bad switch hysteresis, dangling node).
  - `test_resolved.py`: deterministic JSON output, `g_rad_300k_w_per_k`, optical override audit.
  - `test_boundaries.py`: dynamic carrier plane view scaling on resized payload, energy balance.
  - `test_cases.py`: `--quick` integration tests of all 4 cases (`on_facility`, `duty_cycle`,
    `off_facility`, `power_on`).
  - `test_charts.py` & `test_html_view.py`: non-empty PNG output for Charts 1-3; self-contained
    HTML check (no external URLs, valid embedded JSON, all nodes/links present) for graph view and
    heat-flow map.
  - `test_cli.py`: end-to-end smoke test of `validate`, `view`, `run --quick`, `heatflow`, `plot`,
    `compare`.
- **Gates:** `uv run pytest -c thermal_coating_study/pytest.ini thermal_coating_study/tests -q`,
  `uv run ruff check thermal_coating_study/tcs thermal_coating_study/tests thermal_coating_study/run.py`,
  `uv run ruff format --check ...`, and `uv run mypy thermal_coating_study/tcs thermal_coating_study/run.py`.

---

## 15. Disposition of Existing Artifacts

| Artifact | Action | Reason |
|---|---|---|
| `INPUTS.md` | **Keep** (add 3-line header note) | Authoritative engineering record of GIVEN inputs and open owner items; graph `"note"` fields cite its sections. |
| `research/` (incl. `reviews/`, `scoping/`) | **Keep untouched** | Historical literature citations and independent checks backing EOL coating properties, orbital heating, and joint values. |
| `RESULTS.md` | **Move to `archive/v1_RESULTS.md`** | Documents the old 5-coating / 3-corner / 2,880-design search study. Keeping it at the root beside `runs/` invites confusion with new graph runs. |
| `results/` | **Delete generated files** (preserved in git history) | Contains the 30 legacy figures and S1-S7 CSVs from the old code; replaced by per-run `runs/<name>/`. |
| `core_breakdown.html` | **Move to `archive/v1_core_breakdown.html`** | Historical audit of the v1 physics core (still useful reference for `env`/`radiation`/`solve`, but mentions corners and old study sprawl). |

---

## 16. Deliberately Left Out

To keep the tool lean, fast, and easy to inspect, the following were intentionally excluded:
- **No uncertainty bands, `Corner` sweeps, or BOL (`NEW`) finishes:** EOL single values only;
  environment keeps `HOT` and `COLD`.
- **No automated design search, sensitivity tornados, 2D contour maps, or decision matrices:**
  you compare explicit graph files using plain performance charts.
- **No multi-pattern duty sweeps (`TWO`, `FOUR`, `ALT2`) or beta-step transients by default:**
  Case (b) uses the baseline single noon-centered imaging window clipped to the sunlit arc (matches
  `INPUTS.md` 2.2; patterns can be added later only if needed).
- **No arbitrary non-axis-aligned polygons or STL/STEP CAD import:** axis-aligned rectangles with
  `masked_by` cutouts cover 100% of this payload cleanly and keep editing trivial.
- **No local web server, React/D3 build step, or CDN dependencies:** the HTML viewer is one
  offline-safe file generated by pure Python.
- **No research-alternative ISS blockage sweeps or multi-attitude (`-XVV`, `YVV`) sweeps in the
  default case set:** baseline `+XVV` on-facility boundary only (all editable in `cases/*.json` if
  you ever want a custom case file).

---

## 17. Open Questions for the Owner

Only questions whose answer changes the implementation or baseline graph:

1. **Coating exceptions (`optical_override`) in the baseline graph:** Which surfaces should carry
   an explicit `optical_override` rather than taking the swept coating (`az93` / silver Teflon)?
   - Option A: **None** -- strictly every exterior and cavity surface takes the swept coating.
   - Option B: **Uncoatable hardware faces only** (as shown in `r1_gemini_example_graph.json`) --
     the two lens glass fronts (`lens_vis_front`, `lens_swir_front`), the conformal-coated Jetson
     PCB underside (`jetson_outer`), and the commercial motor housing (`motor_outer`).
   - Option C: **Option B plus dark matte cavity/assembly interior** (`a=0.70, e=0.855`) if stray
     light inside the camera cavity prohibits white paint or specular silver Teflon there.
2. **Off-facility transfer tray:** Should Case (c) run **adiabatic only** (no tray, matching the
   conservative free-standing payload), or **both adiabatic and the assumed 1 m^2 transfer tray**
   (adds ~3 seconds to runtime and one extra line/bar set on the off-facility charts)?
3. **Power-on / startup scope for Case (d):** Should Case (d) include both (i) **cold first
   power-on** (from installed unpowered cold state with 25 W Jetson heater until turn-on limits are
   reached) and (ii) **idle-to-imaging startup** (10 orbits from idle to 50% duty), or only cold
   first power-on?
4. **Duty-cycle sweep betas for Case (b):** Should `minmax_vs_duty` run at the **governing hot
   beta plus beta = 0** (2 charts, ~7 s parallel), or across a wider beta list (e.g. `0, 30, 60,
   75, -75` deg)?
5. **Run folder retention:** Should `runs/` be git-ignored (local working outputs only, keeping the
   repo light) with only `graphs/*.json` and `cases/*.json` committed?
