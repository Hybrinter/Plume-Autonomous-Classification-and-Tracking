# Design Council Round 2 (gemini): Critique and Revised Proposal

Companion files in this folder:
- `r2_gemini_baseline_graph.json` -- complete 16-node, 20-conductor, 38-surface + 3-surroundings
  baseline graph in the revised schema (verified against `tcs/payload.py` and ray-traced with
  zero back-side hits across all 4 variants).
- `r2_gemini_study.json` -- revised shared study file (3 EOL coatings, hot/cold environments,
  orbit, numerics, schedules, cases, comparison bars, and default heat-flow maps).

---

# Part 1: Frank Critique of the `fable` Round-1 Proposal

Reading `r1_fable.md`, `r1_fable_baseline_graph.json`, and `r1_fable_study.json` alongside our
own Round-1 proposal -- and verifying both proposals with read-only scripts against `tcs/` --
shows that `fable` made several genuinely stronger architectural choices, while also introducing
real physics/schema bugs, unreported modeling side effects, and unnecessary file sprawl.

## 1.1 What `fable` Did Better Than `gemini` Round 1

1. **Unified geometry, single ray trace, and visibility map instead of the exterior/cavity split.**
   In Round 1, `gemini` kept `tcs/payload.py`'s split between convex `"exterior"` faces and a
   hand-closed `"cavity"` with synthetic `"openings"` (`open_z`, `open_x`), plus analytic
   per-direction `plane_view` and scalar `blocked` fractions in `tcs/boundaries.py`. That split
   breaks the moment you add a sunshade lip, a baffle, or an exposed mounting-plate margin that
   sees the kickplate walls. `fable`'s unified ray trace (`space_name="space"`, back-side hits as
   the only leak via Rule G5) plus a 2,000-direction visibility map feeding `tcs/env.py` removes
   `openings`, removes `exposure`, removes `boundaries.py` heuristics, and fixes the two geometry
   weaknesses noted in `core_breakdown.html` (diffuse-only cavity solar and manual opening tiling).
   We verified `fable`'s prototype numbers directly on this machine:
   - All 4 variants of `r1_fable_baseline_graph.json` (`on_facility` operating/stowed,
     `off_facility_free` stowed, `off_facility_tray` stowed) produce **0 back-side hits**.
   - At 200,000 rays/surface (41 surfaces, 56 patches), the unified trace takes **~20 s** per
     variant (scaling from our measured 1.96 s at 20,000 rays) and the 2,000-direction 6x6
     visibility map takes **6.84 s** per variant.
2. **Geometric `surroundings` in the graph file.** Replacing `plane_view`, `blocked`, and
   `neighbor_blocked` with explicit rectangles (`deck`, `deck_back`, `station_wall`, `tray_top`,
   `tray_bottom`) and per-phase `mount` conductors keeps payload-footprint cutouts in the same
   file as the payload and lets the owner actually see what surrounds the payload.
3. **Span-based surface coordinates over `center_m + size_m`.** Writing one plane coordinate plus
   two `[low, high]` spans makes mating edges immediately visible (`-0.0875`, `0.0625`, `0.15`),
   eliminates `[d1, d2]` axis-ordering rules, and turns "extend one edge" into a single edit.
4. **Conductors as `parts` in series and mass items with `size_m` / `c_j_per_k`.** In Round 1,
   `gemini` stored one pre-computed `g_w_per_k` per conductor. That caused `r1_gemini_example_graph.json`
   to have `0.025%` rounding drift on `strap_jetson` (`0.1333` vs `0.133333`) and caused `r1_gemini.md`
   line 297 to make an actual engineering mistake in its own diff example (changing `strap_camera`
   from `0.16` to `0.50 W/K` while forgetting the `0.80 W/K` bolted end joint in series!). `fable`'s
   `parts` form reproduced all 20 baseline conductors to **`0.0` relative error**. Likewise,
   `size_m` mass items enable Rule M3 (catching resized plates whose mass was not updated).
5. **`mechanisms` decoupled from visual `group`.** Putting `"mechanism": "imaging"` on moving
   nodes and `"poses_deg": {"stowed": 0.0, "operating": -90.0}` in `mechanisms` separates
   kinematics from chart/viewer grouping and supports arbitrary pointing angles.
6. **Single `study.json` and zero part names in code.** Consolidating the 3 EOL coatings,
   `hot`/`cold` environments, orbit, numerics, schedules, cases, and chart specs into one ~80-line
   `study.json` is cleaner than splitting them across `tcs/coatings.py`, `tcs/env.py`, and
   `cases/default_cases.json`. Margin-based point picking (`min_hot_margin`, `min_cold_margin`)
   removes every hardcoded node name from Python.
7. **HTML viewer Geometry tab + canonical `fmt` + combined `check` + semantic `diff`.** Drawing
   3 orthographic views and 1 isometric view of all rectangles (with cutouts and `fixed_optics`
   hatching) is essential when geometry is authored in JSON; `gemini` Round 1 missed it. And
   `r1_fable_baseline_graph.json` (290 lines) is 3x shorter and far easier to diff than
   `r1_gemini_example_graph.json` (874 lines).
8. **Baseline default with zero payload `fixed_optics`.** `BRIEF.md` decision #4 states the
   default reading is that every payload surface takes the swept coating, with exceptions asked as
   an owner question. `fable` honored that default; `gemini` Round 1 pre-applied 4 overrides.
9. **Tiered regression plan (R1-R5 + R5b) and `dt = 30 s, tol = 0.02 K` solver numerics.** We
   verified on `tcs/solve.py` that `dt = 30 s, tol = 0.02 K` runs in **0.341 s** (6 orbits) vs
   **0.775 s** (7 orbits) for `dt = 15 s, tol = 0.01 K`, with a worst-case temperature difference
   of only **0.003 K** on `T_max` and **0.0096 K** on `T_min`. And R5b (plugging the new trace's
   deck/wall fractions into the old model) cleanly separates intentional physics improvements from
   wiring bugs.

## 1.2 What Is Wrong, Risky, Over-Built, or Missing in `fable`

1. **Unreported side effects of `station_wall` (`r1_fable_baseline_graph.json:253`).**
   `fable` sized `station_wall` as a `0.64 m x 0.64 m` plate at `y = 0.275 m` (`x in [-0.32, 0.32]`,
   `z in [-0.245, 0.395]`) so `stbd_outer` sees it with view factor `0.685`. In `r1_fable.md`
   Section 3.7, `fable` reported only `stbd_outer`, `port_outer`, and `backstop_outer -> deck`,
   missing that extending `station_wall` `0.245 m` past the nadir aperture and `0.22 m` past both
   x-ends also gives non-trivial wall views to surfaces that were unblocked in the legacy model:
   - `stbd_edge_z`: `0.155`, `swir_front`: `0.094`, `vis_front`: `0.088`, `cover_outer`: `0.079`,
     `backstop_outer`: `0.076`, `port_inner`: `0.070`.
   - Worse, our direct-Sun ray cast showed `station_wall` shadows **100% of direct sunlight on
     `backstop_outer` at `beta = -75 deg`** (`0.000 W` incident vs `2.072 W` at `beta = +75 deg`).
   This is physically real if ISS hardware actually sits 20 cm to starboard and extends 25 cm past
   the aperture, so geometric surroundings are still the right design -- but silently omitting
   these side effects hides a major change from the owner. It must be documented in the graph note,
   visible in `resolved/`, and flagged in Open Question #3.

2. **Unspecified `space` area closure in `tcs/radiation.py` (`r1_fable.md` Section 4.3).**
   `fable` proposes adding `space_name` to `view_factors` and giving `space` reciprocity weight 0,
   but never states what `areas_m2[space]` or `f[space, :]` should be. Because `tcs/radiation.py`'s
   `radiation_links` symmetrizes `0.5 * (g + g.T)` where `g = (eps * areas)[:, None] * B`, any
   mismatched `A_space` or zero `f[space, :]` row will corrupt every link to space by up to 50%!
   The exact closure is `A_space = sum(A_physical)`, `f[space, i] = A_i * f[i, space] / A_space`,
   and `f[space, space] = 1 - sum_i f[space, i]`. We verified this closure on `off_facility_tray`
   (which has a 2,000x area ratio between `tray_top` `0.97 m^2` and `swir_front` `0.00049 m^2`):
   weighted reciprocity (`w_i = n_rays / A_i`) converges in **41 iterations** to `9.36e-10`
   reciprocity error, `2.22e-16` row-sum error, and **`2.29e-11` Gebhart symmetry error**.

3. **Unmeasured direct-Sun angular discretization error in the 2,000-direction visibility map, and
   no specified fast lookup.**
   Our experiment comparing exact direct-Sun ray casting against 2,000-direction nearest-neighbor
   lookup at `beta = 0 deg` measured an incident direct-solar error of **`-0.347 W` (-8.0%) on
   `plate_floor`** (`4.017 W` vs `4.364 W` exact), because the `beta = 0` orbit plane runs along
   the narrow `y = 0` cavity slot (and k=4 inverse-distance interpolation actually worsened it to
   `3.813 W`, -12.6%). At `alpha = 0.16` (AZ-93) that is only `0.056 W` absorbed (~0.1 K), so the
   2,000-direction map is acceptable -- but this bound must be stated explicitly, and looking up
   the 14,400 Earth-cap directions must use `scipy.spatial.cKDTree` (milliseconds, tiny memory)
   rather than a naive `(14400, 2000)` dot-product matrix (`230 MB` per attitude).

4. **Bug in `r1_fable_study.json`: `b_duty` stops at `duty = 0.7` (`r1_fable_study.json:46`).**
   At `beta = +75 deg` and `-75 deg`, `eclipse_fraction(75, 410e3) == 0.0` (100% sunlit). Stopping
   the duty sweep at `0.7` omits 80%, 90%, and 100% continuous operation on the full-sun orbits.
   `duty` must run from `0.0` to `1.0`.

5. **Bug in Rule M3 on `fable`'s own `r1_fable_baseline_graph.json:119-125`.**
   `kick_port_jetson` defines `"size_m": [0.100, 0.090, 0.0125]` while having `"surfaces": []`.
   `fable`'s Rule M3 ("a `size_m` mass item whose two largest dimensions match no surface of the
   node -> WARN") immediately fires a false-positive warning on `fable`'s own baseline! Fix: use
   `mass_kg: 0.30375` on surfaceless `kick_port_jetson`, and define M3 to check against *gross*
   surface dimensions (before cutouts) on nodes that own at least one surface.

6. **Coordinate duplication in `cutouts` (`r1_fable_baseline_graph.json` and Section 3.9).**
   Because `fable` only allows raw coordinate cutouts, resizing `jetson_outer`, `motor_outer`, or
   a lens requires editing two places, and adding `plate_margin_xp` in Section 3.9 duplicates the
   exact same `[x, y]` spans **three times** (`plate`, `deck`, `tray_top`). Supporting
   `{"surface": "<id>"}` cutouts alongside explicit `{"x_m", "y_m", "why"}` cutouts eliminates
   every coordinate copy for coplanar surfaces while keeping explicit footprint cutouts intact.

7. **Key-naming inconsistency against `fable`'s own unit rule (`r1_fable.md` Section 3.1).**
   Section 3.1 mandates unit suffixes on every numeric key (`_m`, `_kg`, ...), yet the JSON uses
   `x`/`y`/`z` (no `_m`), `kg` (not `mass_kg`), and `j_per_k` (not `c_j_per_k`).

8. **Dropped coating operational metadata (`r1_fable_study.json:4-8`).**
   `fable` dropped `min_service_temp_c` (`-40 C` adhesive rating on silver Teflon) completely and
   buried `specular` in a prose `note`. Keeping both as optional fields on each coating in
   `study.json` lets post-solve validation print an objective INFO notice whenever silver Teflon
   goes below `-40 C`.

9. **Over-fragmented module tree (~29 new Python modules, ~4,500 lines) and no optional
   parallelism.**
   Splitting 8 files under `graph/`, 5 under `geometry/`, 8 under `cases/`, and 8 under `report/`
   (separating dataclasses from the 80-line functions that build them) creates unnecessary file
   sprawl; the same functionality fits cleanly in **16 new Python modules (~3,200 lines) + 1 HTML
   template** (each 100-350 lines). Meanwhile, dropping `ProcessPoolExecutor` forces a **~3.6 min**
   wait after a geometry edit (~1.8 min cached) when adding ~30 lines for an optional `--workers N`
   flag cuts full runs to **~25-30 s cached / ~55-65 s after a geometry edit** on an 8-core PC.

10. **Four practical workflow rough edges in `fable`:**
    - **Windows directory replacement:** `r1_fable.md` Section 11 relies on atomic directory rename
      over `runs/<name>/`, which raises `PermissionError` on Windows when the destination folder
      already exists (or is open in Explorer/a browser). Needs a `.tmp`/`.old` swap with clear
      lock reporting.
    - **No solar/albedo sanity check on `check`:** `fable`'s `resolved/` file prints `earth_view_xvv`
      but no anchor absorbed environmental watts (`reference_env_loads_w`). Adding a 2-beta anchor
      summary takes ~30 ms and catches orientation/visibility mistakes before solving.
    - **`heatflow` restricted to already-solved points:** Requiring a pre-solved `runs/<name>`
      folder prevents quick ad-hoc queries like "show watts at beta 30, duty 0.4" (~0.4 s to solve
      directly from a graph file).
    - **`bars_unpowered` lumps 3 distinct cases** (`d_unpowered`, `c_off`, `c_off_tray`) into one
      bar per node, hiding the difference between on-facility unpowered, free off-facility, and
      tray off-facility. Also, requiring `view_xy` on every node creates minor friction for agents
      adding nodes (it should be optional with deterministic group fallback + interactive SVG drag),
      and `fable` omitted a permanent frozen `test_golden_baseline.py` after legacy code deletion.

---

# Part 2: Summary of Changes From `gemini` Round 1 to Round 2

Every point of divergence between the two Round-1 proposals is resolved below:

1. **Graph file + shared `study.json`:** Adopt `fable`'s single root `study.json` (coatings,
   orbit, environments, numerics, schedules, cases, bars, heatflow), deleting `tcs/coatings.py`
   and `cases/default_cases.json`. Add `specular` and `min_service_temp_c` metadata to `coatings`,
   fix `b_duty` to run up to `1.0`, and split unpowered comparison bars cleanly.
2. **Surroundings and mission phase:** Adopt `fable`'s geometric `surroundings` (`on_facility`,
   `off_facility_free`, `off_facility_tray`) inside the graph file as regular boundary/diffusion
   nodes, rectangles, and `mount` conductors; document `station_wall`'s full cavity/backstop
   impact explicitly.
3. **Imaging-assembly pose:** Adopt `fable`'s `mechanisms` (`axis`, `pivot_m`, `poses_deg`,
   stowed = `0.0`, operating = `-90.0`) referenced by `"mechanism": "imaging"` on moving nodes,
   decoupled from visual `group`.
4. **Sun/Earth loads from unified geometry:** Adopt `fable`'s unified ray trace (`space_name`,
   weighted reciprocity, per-surface RNG, Rule G5 back-side hits) + 2,000-direction visibility
   map + extended `env.face_fluxes` + solar/IR Gebhart reflection spreading. Specify the exact
   `A_space = sum(A_physical)` reciprocity closure, require `cKDTree` direction lookup, and state
   the measured `-0.35 W` incident (`~0.06 W` absorbed) cavity-slot bound.
5. **Surface geometry & cutouts:** Adopt `fable`'s span notation with consistent unit suffixes
   (`x_m`, `y_m`, `z_m`). Synthesize cutouts so `"cutouts"` accepts BOTH `{"surface": "<id>"}`
   (from `gemini` R1 `masked_by`, zero coordinate duplication for coplanar surfaces) AND explicit
   `{"x_m", "y_m", "why"}` (for non-surface footprints on `deck` and `tray_top`).
6. **Mass, heat capacity, and conductors:** Adopt `fable`'s `mass` items (`mass_kg`, `size_m`,
   `c_j_per_k`) and `conductors` as `parts` in series (`g_w_per_k`, `count`, or bar `material` +
   `section_m` + `length_m`). Fix `kick_port_jetson` and Rule M3 so baseline triggers zero false
   warnings.
7. **Coating exception:** Adopt `fable`'s `fixed_optics` (`absorptance`, `emittance`, `why`,
   `tag`), zero payload exceptions in `baseline.json` (respecting the owner's default), and Rule
   O2 requiring `fixed_optics` on surroundings.
8. **Run output layout and caching:** Adopt `fable`'s stable `runs/<graph_name>/` folder (with
   Windows-safe `.tmp`/`.old` swap and `--out DIR` override), per-variant `resolved/<surr>__<pose>.json`
   + `.view_factors.csv` (adding compact `reference_env_loads_w`), and combined `.npz` cache
   (`cache/geometry_<key>.npz`) for view factors + visibility map, plus in-memory incident-flux
   reuse across the 3 coatings.
9. **CLI:** Adopt `fable`'s 5-command `thermal.py` (`check`, `run`, `diff`, `heatflow`, `fmt`),
   dropping redundant `validate`/`view`/`plot`, while upgrading `heatflow` to accept a graph file
   and solve any point on demand (~0.4 s).
10. **Regression strategy:** Adopt `fable`'s tiered R1-R5 + R5b regression plan, plus freezing
    R1-R4 into a permanent `tests/test_golden_baseline.py` before legacy deletion.
11. **Code size and run time:** Consolidate `fable`'s 29 modules (~4,500 lines) into **16 new
    Python modules (~3,200 lines) + 1 HTML template (~550 lines)**; adopt `dt = 30 s, tol = 0.02 K`
    and keep optional `--workers N` (`ProcessPoolExecutor`, ~30 lines) for ~25-60 s full runs
    (~1.8-3.6 min single-process with `--workers 1`).

---

# Part 3: Revised Complete Design Proposal

This tool restructures `thermal_coating_study/` around two plain JSON inputs: one graph file per
payload configuration (`graphs/<name>.json`) and one shared study definition (`study.json`). You
edit hardware numbers in a graph file, verify the geometry and network in a standalone HTML viewer
and resolved-graph files, and run all four required thermal analyses across the three end-of-life
(EOL) coatings in under a minute on a multi-core workstation.

## 1. Directory and Module Layout

```
thermal_coating_study/
  README.md                     # Rewritten usage guide, 5 commands, conventions
  INPUTS.md                     # Kept as GIVEN/researched record; updated pointers
  study.json                    # Shared coatings, environments, orbit, cases (r2_gemini_study.json)
  thermal.py                    # Single CLI entry point (~180 lines; replaces run_study.py)
  pytest.ini                    # Kept
  .gitignore                    # Ignores runs/ and cache/
  graphs/
    README.md                   # Concise schema and agent-edit reference
    baseline.json               # Current 16-node payload (r2_gemini_baseline_graph.json)
  tcs/
    __init__.py
    types.py                    # KEPT, trimmed: drop Level, Band, Corner, FinishState, Finish, Optical
    env.py                      # KEPT, extended: optional vis_sun & vis_cap in face_fluxes; drop ENV_* tables
    radiation.py                # KEPT, extended: space_name, A_space closure, weighted reciprocity, per-surface RNG, public first_hits
    network.py                  # KEPT unchanged
    solve.py                    # KEPT unchanged
    graph/
      __init__.py
      model.py                  # NEW (~300 lines): graph dataclasses, strict JSON loader, mass/G derivation
      fmt.py                    # NEW (~100 lines): canonical one-record-per-line JSON formatter
      validate.py               # NEW (~260 lines): rules S, T, M, O, P and validation.md/.json writer
      resolve.py                # NEW (~240 lines): resolved-graph dataclasses, builder, JSON/CSV writer
      diff.py                   # NEW (~220 lines): semantic diff of graphs, resolved graphs, summaries
    geometry/
      __init__.py
      rects.py                  # NEW (~260 lines): spans -> patches, dual cutouts, pose rotation, merge, G1-G4
      trace.py                  # NEW (~300 lines): unified VF trace, 2000-dir visibility (cKDTree), .npz cache, G5-G7
    cases/
      __init__.py
      study.py                  # NEW (~220 lines): study.json dataclasses, loader, power schedules
      envload.py                # NEW (~280 lines): visibility-weighted face_fluxes, solar/IR Gebhart, Network assembly
      runners.py                # NEW (~300 lines): cyclic_sweep, attitude_survey, transient, optional ProcessPoolExecutor
      results.py                # NEW (~220 lines): rows, margin point-picking, heat flows, energy checks E1-E3
    report/
      __init__.py
      tables.py                 # NEW (~150 lines): CSV writers (<case>.csv, histories, flows, summary.csv)
      charts.py                 # NEW (~350 lines): Okabe-Ito 3-coating style + Charts (a), (b), (c)
      html_view.py              # NEW (~180 lines): writes view.html and heatflow/*.html from template
      view_template.html        # NEW (~550 lines): self-contained HTML/CSS/SVG/JS (4 tabs + heat-flow mode)
  tests/                        # Mirrors tcs/ (kept physics tests + new unit/integration/golden tests)
  research/                     # KEPT untouched
  archive/2026-11_v1_study/     # Archived RESULTS.md, results/, core_breakdown.html
  runs/                         # Git-ignored per-graph output folders
  cache/                        # Git-ignored geometry cache (.npz)
```

### Disposition of Existing Modules

| Existing file | Lines | Action | Replaced by |
|---|---:|---|---|
| `tcs/network.py`, `tcs/solve.py` | 1,154 | **Keep unchanged** | Same |
| `tcs/types.py` | 488 | **Trim** (~360) | Remove `Level`, `Band`, `Corner`, `FinishState`, `Finish`, `Optical` |
| `tcs/env.py` | 406 | **Keep, extend** (~340) | Move `ENV_HOT/COLD` to `study.json`, drop unused `ENV_SETS`; add optional `vis_sun`, `vis_cap` to `face_fluxes` |
| `tcs/radiation.py` | 490 | **Keep, extend** (~540) | Add `space_name`, `A_space` closure, weighted reciprocity, per-surface RNG, public `first_hits` |
| `tcs/finishes.py` | 278 | **Delete** | `coatings` in `study.json` |
| `tcs/payload.py` | 1,424 | **Delete** | `graphs/baseline.json` + `tcs/graph/model.py` + `tcs/geometry/rects.py` |
| `tcs/boundaries.py` | 1,396 | **Delete** | `surroundings` in graph + `tcs/cases/{study,envload,results}.py` |
| `tcs/studies.py` | 3,319 | **Delete** | `tcs/cases/runners.py` |
| `tcs/duty_cycle.py` | 1,897 | **Delete** | `cyclic_sweep` with `duty` list in `tcs/cases/runners.py` |
| `tcs/design_search.py` | 1,025 | **Delete** | Removed (owner decision #6) |
| `tcs/plots.py` | 5,051 | **Delete** | `tcs/report/{charts.py,html_view.py,view_template.html}` |
| `run_study.py` | 1,171 | **Delete** | `thermal.py` |

Total new Python: **16 modules, ~3,200 lines** (each 100-350 lines) + 1 self-contained HTML template
(~550 lines), replacing **~15,600 lines** deleted. All modules follow repo conventions: SI units
(kelvin inside, deg C in JSON/reports), ASCII only, strict mypy annotations, docstrings on every
class and function, `@dataclass(slots=True, frozen=True)`, no `**kwargs`, no callable dispatch
tables, 100-column line length, pure functions everywhere below `thermal.py` except cache/file I/O.

---

## 2. Graph File Schema (`graphs/*.json`)

Format: standard-library JSON formatted canonically (`thermal.py fmt`) with one leaf record per
line so `diff -u` reads one line per surface, mass item, or conductor part.

### 2.1 Units, Body Frame, Naming, and Provenance

- **Units:** SI everywhere, encoded in key names: `_m` (metres), `_kg` (kilograms), `_w` (watts),
  `_w_per_k` (W/K), `_w_per_m_k` (W/m/K), `_j_per_kg_k` (J/kg/K), `_j_per_k` (J/K), `_kg_per_m3`
  (kg/m^3), `_deg` (degrees), `_c` (deg C; converted via `c_to_k` on load so model internals are
  strictly kelvin).
- **Body frame (fixed, matching `tcs/types.py`):** `+x` stowed lens direction (ram on-facility in
  `+XVV`), `+y` starboard kickplate outward normal (motor side), `+z` open aperture side (nadir
  on-facility). `z = 0` is the mounting-plate face; `x = 0, y = 0` are envelope centrelines.
- **Naming:** All IDs match `^[a-z][a-z0-9_]*$`, unique per namespace (nodes, surfaces, conductors)
  across payload + surroundings. Reserved IDs: `space` (implicit sink), `off` (0 W power mode).
  Derived radiation links are named `rad:<node_a>:<node_b>` with `node_a < node_b`.
- **Provenance:** Every material, mass item, conductor part (or switch), surface, `fixed_optics`,
  limit set, power set, and boundary temperature requires `"tag"` in
  `{"GIVEN", "DERIVED", "VERIFIED", "SNIPPET", "ASSUMED", "OPEN"}` plus optional `"src"` (citing
  `INPUTS.md` or `research/`) and `"note"` (ASCII prose).

### 2.2 Top-Level Fields

- `schema`: `"tcs-graph/1"` (unknown versions and unknown keys are rejected).
- `name`, `description`, `frame`: metadata strings.
- `totals` (optional): GIVEN reference totals (`mass_kg`, `power_w`) checked by validation rules
  M1/M2 (never used as physics inputs).
- `materials`: map of `material_id -> {cp_j_per_kg_k, k_w_per_m_k?, rho_kg_per_m3?, tag, src?, note?}`.
- `mechanisms`: list of `{id, axis, pivot_m, poses_deg, note?}` rigid rotations. Moving nodes carry
  `"mechanism": "<id>"` and author their surfaces in the `0.0 deg` pose (`stowed` for `imaging`;
  `operating` is `-90.0 deg` about `+y`).
- `nodes`: list of payload diffusion nodes.
- `conductors`: list of internal conduction links (fixed `parts` or optional `switch`).
- `surroundings`: map of phase name (`on_facility`, `off_facility_free`, `off_facility_tray`) to
  `{description, nodes, conductors}` using the exact same node/surface/conductor objects.

### 2.3 Nodes and Heat Capacity

```json
{"id": "kick_stbd", "label": "Starboard kickplate", "group": "structure", "view_xy": [11, 5],
 "mass": [
   {"what": "kickplate body", "material": "al6061", "size_m": [0.200, 0.150, 0.0125], "tag": "GIVEN", "src": "INPUTS 3.2"},
   {"what": "quarter of strap copper (0.29 kg)", "material": "copper", "mass_kg": 0.0725, "tag": "ASSUMED"},
   {"what": "quarter of fasteners and harness (0.30 kg)", "material": "fasteners", "mass_kg": 0.075, "tag": "ASSUMED"}
 ],
 "surfaces": [ ... ]}
```

- `mass` (required on diffusion nodes): non-empty list of items, each one of:
  - `mass_kg` + `material`: explicit mass (`C = mass_kg * cp`).
  - `size_m: [dx, dy, dz]` + `material`: solid block (`mass_kg = dx * dy * dz * rho`, `C = mass_kg * cp`).
  - `c_j_per_k` alone: direct heat capacity with no payload mass (used for the `18000 J/K` tray).
- `power_w` (optional): watts per power mode (e.g. `{"imaging": 25.0, "idle": 10.0, "heater": 25.0, "tag": "GIVEN"}`). Unlisted modes are `0 W`.
- `limits_c` (optional): any of `cold_survival`, `min_turn_on`, `hot_operating`, plus `tag`.
- `mechanism` (optional): mechanism ID whose rotation moves this node's surfaces.
- `kind` (optional): `"diffusion"` (default) or `"boundary"` (has `temp_c` as a float or `{"hot": ..., "cold": ...}`, no `mass`).
- `group` (optional, for viewer colors/fallback layout) and `view_xy` (optional `[col, row]` for
  stable viewer placement; deterministic group fallback if omitted).

### 2.4 Surfaces, Span Geometry, and Dual-Form Cutouts

Every radiating face -- interior, exterior, or surroundings -- is one flat, one-sided,
axis-aligned rectangle:

```json
{"id": "port_outer", "normal": "-y", "x_m": [-0.1, 0.1], "y_m": -0.075, "z_m": [0.0, 0.15], "tag": "GIVEN", "src": "INPUTS 3.2",
 "cutouts": [
   {"surface": "jetson_outer"}
 ]}
```

- Of `x_m`, `y_m`, `z_m`, exactly one is a scalar (the plane) and two are `[low, high]` spans.
  `normal` is one of `"+x"`, `"-x"`, `"+y"`, `"-y"`, `"+z"`, `"-z"` along the plane axis.
- `cutouts` (optional list) supports two clean forms, tiled automatically into non-overlapping
  patches by `tcs/geometry/rects.py`:
  1. **Surface reference:** `{"surface": "<surface_id>"}` -- subtracts the coplanar rectangle of
     another surface (e.g. `jetson_outer` on `port_outer`, `motor_outer` on `stbd_outer`,
     `vis_front`/`swir_front` on `asm_front`, or added `plate_margin_*` on `deck`/`tray_top`).
     Moving or resizing the inset surface requires **one edit**, with zero coordinate duplication.
  2. **Explicit rectangle:** `{"x_m": [-0.1, 0.1], "y_m": [-0.075, 0.075], "why": "payload footprint"}`
     -- used where the cutout corresponds to a non-radiating solid contact (such as the payload
     footprint on `deck` and `tray_top`).
- What to list: every radiating face. Do not list contact faces. A thin plate exposed on both
  sides is two surfaces in the same plane with opposite normals (`cover_inner`/`cover_outer`,
  `deck`/`deck_back`, `tray_top`/`tray_bottom`).

### 2.5 Conductors (`parts` in Series) and Nonlinear Elements (Switches)

A fixed conductor lists `parts` in series (each either `g_w_per_k` or a bar `material` +
`section_m: [w, t]` + `length_m`, with optional parallel `count`, default `1`):

```json
{"id": "strap_camera", "a": "end_fitting", "b": "backstop", "parts": [
   {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.20, "tag": "GIVEN", "src": "INPUTS 4"},
   {"what": "bolted end fitting on backstop", "g_w_per_k": 0.8, "tag": "ASSUMED"}]}
```

**Nonlinear elements (decision: keep optional switched conductors in schema; zero in baseline).**
A conductor may replace `"parts"` with `"switch"` (mapped 1:1 to `tcs.types.ThermalSwitch`, which
`tcs/network.py` and `tcs/solve.py` already integrate with latching hysteresis and smooth 8th-order
power limiting):

```json
{"id": "strap_camera", "a": "end_fitting", "b": "backstop",
 "switch": {"g_on_w_per_k": 0.136, "g_off_w_per_k": 0.016, "on_above_c": 5.0, "off_below_c": 0.0,
            "sense": "node_b", "q_max_w": null, "starts_on": false, "tag": "ASSUMED",
            "note": "paraffin switch in series with 0.16 W/K camera strap"}}
```

Keeping switches costs ~40 lines outside the kept core and lets you test a paraffin thermal switch
or heat pipe on any link by editing JSON alone. Steady-branch enumeration (`solve_steady_branches`)
is dropped; steady state is only a starting guess using `starts_on` (all kept final results are
cyclic or transient solves).

### 2.6 Coatings and Explicit `fixed_optics` Exceptions

Per fixed decision #4, there are no per-surface finish names and no finish table in code. By
default, **every payload surface takes the single swept EOL coating** (`az93`, `st10`, or `st5`
from `study.json`). `r2_gemini_baseline_graph.json` carries **zero** payload exceptions until you
decide Open Question #1.

Any surface that cannot take the swept coating (lens glass, PCB underside, motor housing, or any
surroundings face) declares an explicit `"fixed_optics"` block with a required `"why"` string:

```json
{"id": "vis_front", "normal": "+x", "x_m": 0.06625, "y_m": [-0.0427245, -0.0072755], "z_m": [0.0572755, 0.0927245], "tag": "ASSUMED",
 "fixed_optics": {"absorptance": 0.70, "emittance": 0.855, "why": "lens glass cannot carry paint or tape", "tag": "ASSUMED"}}
```

Exceptions are impossible to hide: Rule O1 prints a dedicated table at the top of `validation.md`
(area and share of total radiating area), `resolved/*.json` marks `"finish": "fixed"`, and
`view.html` draws hatched fills in the Geometry tab and badges in the Graph tab. Rule O2 requires
`fixed_optics` on every surface inside `surroundings`.

### 2.7 Worked Example and Copy-and-Edit Workflow

`r2_gemini_baseline_graph.json` expresses the complete 16-node, 20-conductor, 38-payload-surface,
3-surroundings current payload in 288 lines. Verified against `tcs/payload.py`:
- Total payload mass: **6.100000 kg**; total heat capacity: **4,834.74 J/K** (worst rel err `1e-6`).
- All 20 conductors: **0.0 relative error** against `conductor_table(DesignConfig())` at nominal.
- All 4 `(surroundings, pose)` variants: **0 back-side hits** in ray tracing.

**Second configuration example** (`graphs/plate04_strap05.json`: add `0.04 m^2` exposed mounting
plate and upgrade camera strap from `0.20` to `0.50 W/K` while keeping its `0.80 W/K` end joint):

```diff
-  "name": "baseline",
+  "name": "plate04_strap05",
   ...
        {"id": "plate_floor", "normal": "+z", "x_m": [-0.0875, 0.1], "y_m": [-0.0625, 0.0625], "z_m": 0.0, "tag": "GIVEN"},
+       {"id": "plate_margin_xp", "normal": "+z", "x_m": [0.1, 0.2],   "y_m": [-0.1, 0.1], "z_m": 0.0, "tag": "ASSUMED"},
+       {"id": "plate_margin_xm", "normal": "+z", "x_m": [-0.2, -0.1], "y_m": [-0.1, 0.1], "z_m": 0.0, "tag": "ASSUMED"}
   ...
-       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.20, "tag": "GIVEN", "src": "INPUTS 4"},
+       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.50, "tag": "ASSUMED", "note": "higher-conductance strap"},
   ...
        // inside deck.cutouts and tray_top.cutouts (no coordinate duplication!):
        {"x_m": [-0.1, 0.1], "y_m": [-0.075, 0.075], "why": "payload footprint"},
+       {"surface": "plate_margin_xp"},
+       {"surface": "plate_margin_xm"}
```

If the agent forgets to add `{"surface": "plate_margin_xp"}` to `deck.cutouts`, Rule G3 catches
the coplanar overlap immediately and stops the run.

---

## 3. What Lives in the Graph File vs. `study.json`

| Concern | Lives in | Details |
|---|---|---|
| Nodes, masses, materials, limits, power modes | `graphs/<name>.json` | Hardware definition |
| Surfaces (spans, cutouts), `fixed_optics` | `graphs/<name>.json` | Hardware geometry & coating exceptions |
| Conductors (`parts` or `switch`) | `graphs/<name>.json` | Hardware thermal paths |
| Articulation (`mechanisms` & `poses_deg`) | `graphs/<name>.json` | Rigid surface rotations |
| Mission-phase `surroundings` (`on_facility`, `off_facility_free`, `off_facility_tray`) | `graphs/<name>.json` | Deck, station wall, tray rectangles, boundary temps, mount conductor (trade-off: copied across graphs so footprint cutouts stay in one file; `diff` shows any drift) |
| Optional viewer layout hints (`view_xy`) | `graphs/<name>.json` | Stable drawing across iterations |
| 3 EOL coatings (`az93`, `st10`, `st5`) | `study.json` | `absorptance`, `emittance`, optional `specular`, `min_service_temp_c` |
| Orbit & hot/cold environments | `study.json` | 410 km, SZA correction, `hot` (1414, 0.31, 274), `cold` (1322, 0.16, 200), `space_temp_k = 3.0` |
| Power schedules (`off`, `idle`, `heater`, `imaging`) | `study.json` | `constant` or `noon_window` (clipped to sunlit arc) |
| Cases, sweeps, bars, default heat-flow maps | `study.json` | 3 case kinds: `cyclic_sweep`, `attitude_survey`, `transient` (no node names in `study.json`) |
| Solver & ray-trace numerics | `study.json` | 200k rays, 2000 vis dirs, 6x6 patch points, 360 flux steps, `cyclic_dt_s = 30`, `cyclic_tol_k = 0.02`, `max_orbits = 400`, `transient_dt_s = 60` |

Note on `b_duty` in `r2_gemini_study.json`: `duty` runs `[0.0, 0.1, ..., 1.0]` at `beta = [-75, 0, 75]`
so full-sun orbits (`beta = +/-75 deg`, zero eclipse) reach 100% continuous operation while
`beta = 0 deg` clips naturally at the sunlit-arc fraction (`0.614`).

---

## 4. Unified Radiation and Environmental Loads From Geometry

For each `(surroundings, pose)` variant used by `study.json`:

1. **Patches (`geometry/rects.py`):** Subtract cutouts (resolving `{"surface": ...}` refs first),
   rotate mechanism surfaces by `poses_deg[pose]`, merge surroundings.
2. **Unified Monte Carlo view factors (`tcs/radiation.py` + `geometry/trace.py`):**
   - Emit `200,000` cosine-weighted rays per physical surface using a per-surface deterministic
     RNG stream `(seed, surface_id)` so editing one surface never perturbs unrelated Monte Carlo
     noise.
   - Misses tally to passive surface `"space"`. Back-side hits tally per surface and are the ONLY
     leak (Rule G5: error if `> 0.001`).
   - **Exact `space` closure and weighted reciprocity:** Set `A_space = sum(A_physical)` (total
     physical surface area). Impose reciprocity on physical pairs `(i, j)` using inverse-variance
     weights `w_i = n_rays / A_i` (rays per unit area), row-normalize physical rows to 1, and set
     `F[space, i] = (A_i / A_space) * F[i, space]` and `F[space, space] = 1 - sum_i F[space, i]`
     each iteration. Because `eps_space = 1.0`, `B[i, j]` is independent of `A_space`, every row
     sums to `1.0`, and `eps_i A_i B_ij` is symmetric to `< 1e-10`, so `gebhart` and
     `radiation_links` work unchanged!
3. **Infrared links:** For each coating, run `radiation_links` once (cheap `42 x 42` linear solve),
   producing all node-to-node links `rad:<node_a>:<node_b>` including `space`, `facility`,
   `station`, and `tray`.
4. **Deterministic visibility map (`geometry/trace.py`):**
   - Evaluate 2,000 Fibonacci-sphere unit directions on a `6 x 6` point grid per patch using
     `radiation.first_hits` (the existing `_cast` made public): `vis[s, d]` is the area-weighted
     fraction of surface `s` with an unobstructed ray to infinity in direction `d`.
   - Build a `scipy.spatial.cKDTree` on the 2,000 directions for millisecond lookup of both the
     360 Sun vectors and the 14,400 Earth-cap vectors in body frame.
   - **Verified discretization bound:** On `baseline.json` at `beta = 0 deg`, 2,000-direction
     nearest-neighbor lookup differs from exact per-step direct-Sun ray casting by `-0.35 W`
     incident (`~0.06 W` absorbed for AZ-93, `< 0.15 K`) on the narrow `plate_floor` cavity slot,
     and `< 0.06 W` on all other faces. Sky fraction agrees with ray-trace `F_{i, space}` to
     `< 0.005`.
5. **Incident fluxes (`tcs/env.py` + `cases/envload.py`):**
   - `env.face_fluxes` gains optional `vis_sun` (`(T, F)`) and `vis_cap` (`(N_cap, F)`). When
     omitted, `face_fluxes` is bit-for-bit identical to today.
   - All 3 coatings share identical incident fluxes per `(variant, attitude, beta, env)`, cached in
     memory so `face_fluxes` runs once per orbital point and is reused across coatings.
6. **Multi-bounce absorption:** For solar (direct + albedo) with band matrix `B_sol = gebhart(F, alpha)`,
   and for Earth IR with `B_ir = gebhart(F, eps)`:
   `Q_abs_j = alpha_j * Q_inc_j + sum_i (1 - alpha_i) * Q_inc_i * B_sol[i, j]` (and analogously
   for Earth IR). Summing over all surfaces plus `space` conserves energy identically (Rule E3).

**Note on `station_wall`:** In `r2_gemini_baseline_graph.json`, `station_wall` (`0.64 m` square at
`y = 0.275 m`) gives `stbd_outer` view `0.685` (matching the legacy `0.667` target), and --
because it is an actual 3D rectangle -- also gives ~7-9% wall view to `backstop_outer`,
`cover_outer`, `port_inner`, and the lens fronts, and shadows `backstop_outer` at `beta = -75 deg`.
This is physically consistent with real starboard ISS structure and is flagged in Open Question #3.

---

## 5. The Resolved-Graph Files (`resolved/<surroundings>__<pose>.json`)

Every `check` and `run` writes one canonical JSON file per variant used by `study.json`, plus
`<surroundings>__<pose>.view_factors.csv` (the full `S x S` view-factor matrix):

- **`graph` & `variant` & `trace`:** graph name, SHA-256, surroundings/pose, ray count, seed,
  geometry cache key, cache hit/miss, surface/patch counts, `worst_back_hit`.
- **`totals`:** total mass (kg), total heat capacity (J/K), total swept vs fixed radiating area
  (m^2), total power per mode (W).
- **`nodes`:** per node: `kind`, `mass_kg`, `c_j_per_k`, total `area_m2`, `power_w`, `limits_c`.
- **`conductors`:** per conductor: endpoints, resolved `g_w_per_k`, per-part `parts_w_per_k` (or
  switch parameters).
- **`surfaces`:** per surface: owning node, normal, derived `center_m`, `size_m`, net `area_m2`,
  `cut_m2`, `finish` (`"swept"` or `"fixed"` + `why`), `back_hit`, `sees` (every target with
  `F_ij >= 0.001` largest-first, always including `space`), `sky_from_visibility`, `earth_view_xvv`.
- **`radiation`:** every non-zero `rad:<a>:<b>` link with `ea_m2` and linearized `g300_w_per_k =
  4 * sigma * 300^3 * ea_m2` per coating so you can compare radiation links directly to straps in
  W/K.
- **`reference_env_loads_w`:** compact orbit-average incident and absorbed Sun, albedo, and Earth
  IR totals for anchor points (`beta = 0` and `+75 deg`, `hot`, `az93`) so `check` sanity-checks
  environmental loads before solving.
- **`checks`:** `row_sum_error`, `reciprocity_error`, `largest_move_from_raw`, `sky_agreement`.

---

## 6. Validation Rules and When Validation Runs

Findings carry `(rule_id, severity, object_id, message)` and are written to `validation.md`,
`validation.json`, and Tab 4 of `view.html`. Any `ERROR` exits with code 1 and blocks `run`.

| Stage | Rule IDs | Checks | Severity |
|---|---|---|---|
| **Static** (every load, < 0.2 s) | S1-S7 | JSON parse & no duplicate keys; strict keys & types; valid unique IDs (`space`/`off` reserved); all refs resolve (nodes, materials, mechanisms, poses, power modes, surroundings, cutout surfaces); physical ranges (`mass, C, G, L > 0`, `a, e in [0, 1]`, `T > -273.15 C`, `cold_survival <= min_turn_on < hot_operating`, switch `off_below_c <= on_above_c`); required `tag` and `fixed_optics.why`; canonical format check (S7 WARN) | ERROR (S7 WARN) |
| **Topology** (static) | T1-T6 | No orphan node (T1); diffusion node has mass (T2); every diffusion node reaches `space` or a boundary via positive links (T3); no self-conductor or dup ID (T4); parallel conductors (T5 INFO); surfaceless or rad-only nodes (T6 INFO) | ERROR (T5-T6 INFO) |
| **Mass & power** (static) | M1-M3 | Payload mass sum vs `totals.mass_kg` > 1% (M1 WARN); power sum vs `totals.power_w` > 1% (M2 WARN); on nodes with surfaces, `size_m` two largest dims match no gross surface size (M3 WARN) | WARN |
| **Geometry** (static + trace) | G1-G7 | Valid spans & normal (G1); cutout inside parent & non-overlapping (G2); no coplanar same-normal overlap after cutouts (G3); coords outside +/-5 m or area < 1e-6 m^2 (G4 WARN); back-side hits > 0.001 naming both surfaces (G5); reciprocity & row-sum <= 1e-9 / large raw move > 0.01 (G6 ERROR/WARN); visibility sky vs trace escape diff > 0.01 (G7 WARN) | ERROR / WARN |
| **Optics & provenance** (static) | O1-O2, P1-P2 | Table of payload `fixed_optics` exceptions with area share printed first (O1 INFO); surroundings surface missing `fixed_optics` (O2 ERROR); tag counts + list of ASSUMED/OPEN (P1 INFO); invalid `INPUTS.md` section in `src` (P2 WARN) | INFO / ERROR / WARN |
| **Post-solve** (end of `run` / `heatflow`) | E1-E4 | Energy balance `|load - boundary - storage| / max(|load|, |boundary|, 1e-12) <= 1e-3` (E1 ERROR); cyclic convergence (E2 ERROR on row, row kept & flagged); environmental band conservation `absorbed + escape == incident` (E3 ERROR); coating `min_service_temp_c` crossings (e.g. silver Teflon < -40 C) reported objectively (E4 INFO) | ERROR (E4 INFO) |

---

## 7. Interactive HTML View (`view.html` and Heat-Flow Maps)

One self-contained HTML file (inline SVG, CSS, ~550 lines dependency-free vanilla JS, embedded JSON;
no server, no CDN, opens directly from Windows Explorer). Top selectors switch variant
(`surroundings + pose`) and coating (`az93`, `st10`, `st5`) live.

Four tabs:
1. **Graph:** Nodes drawn on a stable grid from optional `view_xy` (hardware-mirroring layout:
   port left, imaging center, starboard right, plate below, surroundings at edges, space at top;
   deterministic group fallback if `view_xy` is omitted). Supports mouse drag, pan/zoom, `Reset
   layout`, and `Download SVG`. Conductors draw solid (`log(G)` width, switch symbol on switches);
   radiation links draw dashed (`g300_w_per_k` width so they compare by eye with conductors) with
   a threshold slider (default hides links < 2% of larger node's coupling; clicking a node reveals
   all its links). Badges mark power sources, limits, and `fixed_optics` exceptions.
2. **Geometry:** Three orthographic projections (`x-y`, `x-z`, `y-z`) plus one isometric view of
   all payload and surroundings rectangles (colored by node, cutouts shown, `fixed_optics`
   hatched). Hovering a rectangle highlights it across all 4 views and highlights its node in the
   Graph tab.
3. **Tables:** Sortable tables of nodes, conductors, surfaces, and radiation links.
4. **Validation:** All validation findings, starting with the `fixed_optics` table and ASSUMED/OPEN
   summary.

Clicking any node, conductor, radiation link, or surface opens a side inspector panel showing all
underlying inputs, tags, parts, surfaces, and `sees` fractions.

**Heat-flow map reuse (Chart d):** `heatflow/<case>__<point>.html` uses the exact same template
with one extra `flows` JSON block (all 3 coatings selectable live): nodes color by orbit-mean
temperature and show `T_mean [T_min, T_max]` plus `Q_int` and `Q_env_abs`; links gain arrowheads,
watt labels, and width scaled by `|Q|`; the Tables tab adds the complete link + surface flow table
(orbit mean, min, max) matching `tables/flows_<case>__<point>.csv`.

---

## 8. The Four Chart Types

All static charts use `matplotlib.figure.Figure` directly (no `pyplot`), 180 dpi PNG, plain white
axes, deg C, consistent Okabe-Ito 3-coating colors (`az93`: `#0072b2`, `st10`: `#e69f00`, `st5`:
`#56b4e9`), and zero embedded verdicts or pass/fail shading.

| Chart | File naming | Panels, axes, and content |
|---|---|---|
| **(a) Temp vs. time** | `charts/time_<case>__<point>.png` (one per `time_charts` entry + each `transient` case: 7 files default) | 4x4 grid (all payload nodes in graph order, 14x10 in) so you see both limited parts and radiators/structure together. x = min from noon (1 orbit) or hours (transient); y = deg C. 3 curves (one per coating). Node's own limits (`hot_operating` solid red, `cold_survival` solid blue, `min_turn_on` dashed blue) + Aegis guideline (`-46/+55 C` dotted grey). Eclipse band + imaging-on bar at top. |
| **(b) Min/max vs. sweep** | `charts/sweep_<case>.png` (`sweep_a_hot`, `sweep_a_cold`, `sweep_d_unpowered`, `sweep_c_off`, `sweep_c_off_tray`) and `charts/sweep_b_duty__beta<B>.png` (3 files for `-75, 0, +75`) | Same 4x4 node grid. x = beta (`-75..+75 deg`) or duty (`0..1.0`, vertical dotted line at sunlit-arc ceiling); y = deg C. Per coating: solid = orbit max (or warmest attitude max), dashed = orbit min (or coldest attitude min). Same limit lines as (a). |
| **(c) Coating comparison bars** | `charts/bars_<id>.png` (`bars_on_facility.png`, `bars_off_facility.png`, `bars_unpowered_all.png`) | Stacked hot-max and cold-min bar panels (omitting empty panel when a group has no hot cases). x = nodes with at least one limit (8 nodes on baseline); y = deg C. 3 grouped bars per node (one per coating) with numeric values printed at bar tips and black limit ticks across each triple. |
| **(d) Heat-flow map** | `heatflow/<case>__<point>.html` + `tables/flows_<case>__<point>.csv` (3 defaults: `a_hot`, `a_cold`, `c_off` worst points; any point on demand) | Interactive HTML viewer in heat-flow mode + complete sortable link & surface watt table. |

---

## 9. Output Layout, Caching, and Wall-Clock Run Time

```
runs/<graph_name>/
  run.json                                # Graph & study SHA-256, timings, convergence summary
  input/graph.json                        # Exact snapshots of inputs run
  input/study.json
  validation.md                           # Plain ASCII findings report
  validation.json
  view.html                               # Interactive 4-tab graph & geometry inspector
  resolved/<surroundings>__<pose>.json    # Per-variant resolved graph + reference_env_loads_w
  resolved/<surroundings>__<pose>.view_factors.csv
  tables/<case>.csv                       # Every coating x sweep point x node + boundary heat flows
  tables/<case>__<point>_history.csv      # Time series for plotted points
  tables/flows_<case>__<point>.csv        # Link & surface watts for each heat-flow map
  tables/summary.csv                      # Worst hot max & worst cold min per case, coating, node
  charts/*.png                            # Charts (a), (b), (c)
  heatflow/*.html                         # Chart (d)
cache/geometry_<sha256_16>.npz            # Shared VF matrix + 2000-dir visibility map (no pickle)
```

- **Windows-safe folder update:** Write into `runs/<name>.tmp/`, move existing `runs/<name>/` to
  `runs/<name>.old/`, rename `.tmp` -> `<name>`, delete `.old` (raising a clear message naming the
  locked path if Windows Explorer or Excel holds a file open). `--out DIR` writes to any custom
  folder.
- **Caching:** `cache/geometry_<key>.npz` (~260 KB per variant) is keyed on canonical sorted patch
  coordinates (after cutouts & pose rotation, rounded to `1e-9 m`), ray count, seed, visibility
  settings, and trace code version. Editing masses, conductors, powers, limits, or coatings hits
  the cache (**< 0.1 s**). In-memory flux caching reuses `face_fluxes` across the 3 coatings.
- **Measured / projected wall-clock run time (full study, 3 coatings, 9 cases):**

| Workload | Single core (`--workers 1`) | Parallel (`--workers 8`, default) |
|---|---:|---:|
| `check` (cached geometry) | < 0.5 s | < 0.5 s |
| `check` (new geometry, 4 variants x ~27 s) | ~108 s | ~30 s |
| Solving (`~235` cyclic x 0.35 s + 720 steady + 9 transients) | ~100 s | ~20 s |
| Charts + HTML + CSV | ~10 s | ~8 s |
| **Full `run` (cached geometry)** | **~110 s (1.8 min)** | **~28 s** |
| **Full `run` (after geometry edit)** | **~220 s (3.6 min)** | **~58 s** |
| **Quick check (`run --quick`: 20k rays, 5 betas, 5 duties)** | **~20 s** | **~10 s** |

---

## 10. Command-Line Interface (`thermal.py`)

Five commands, argparse only, run from repository root via `uv run python thermal_coating_study/thermal.py`:

```powershell
# 1. Validate, trace (cached), resolve, and generate view.html (exit 1 on ERROR)
uv run python thermal_coating_study/thermal.py check    graphs/baseline.json

# 2. Full run: check + solve all cases + tables + charts + heat-flow maps
uv run python thermal_coating_study/thermal.py run      graphs/baseline.json [--case a_hot ...] [--coating az93 ...] [--quick] [--workers N]

# 3. Semantic diff of two graphs, their resolved graphs, and (if solved) summary.csv
uv run python thermal_coating_study/thermal.py diff     graphs/baseline.json graphs/plate04_strap05.json

# 4. On-demand heat-flow map for any point (~0.4 s solve + HTML/CSV)
uv run python thermal_coating_study/thermal.py heatflow graphs/plate04_strap05.json --case a_hot --beta 30 --duty 0.4 --coating az93

# 5. Canonical one-record-per-line JSON formatter
uv run python thermal_coating_study/thermal.py fmt      graphs/plate04_strap05.json
```

All commands accept `--study PATH` (default `study.json`) and `--out DIR` (default `runs/<name>`).
`check` also accepts `--no-trace` for sub-second static schema/topology validation.

---

## 11. Agent Edit Workflow and Owner Review Loop

1. **Copy, never overwrite `baseline.json`:** copy parent graph to `graphs/<new_name>.json`,
   update `name` and `description`.
2. **Edit only the physical inputs:** use `size_m` for plate masses, `parts` for conductors, and
   `{"surface": "..."}` cutouts for inset faces so the tool derives every secondary number. Add
   `tag` and `src`/`note` on every new or changed item.
3. **Run `fmt` then `check`:** fix every `ERROR` (G3/G5 catch overlap, forgotten cutouts, missing
   back faces, and pose collisions; M3 catches plate size/mass mismatches). Review all `WARN`s.
4. **Hand over 4 review artifacts:**
   - `diff -u graphs/parent.json graphs/child.json` (a few one-record lines).
   - `thermal.py diff graphs/parent.json graphs/child.json` (semantic delta of areas, `C`, `G`,
     `sees`, radiation links moved > 2%, and solved temperature deltas after `run`).
   - `runs/<new_name>/view.html` (Geometry tab for placement/cutouts, Graph tab for wiring,
     Validation tab for `fixed_optics` and ASSUMED/OPEN audit).
   - `runs/<new_name>/charts/*.png` and `heatflow/*.html`.

---

## 12. Test Strategy and Phased Migration Plan

### Kept and New Tests
- **Kept physics tests:** `test_env.py`, `test_radiation.py`, `test_network.py`, `test_solve.py`,
  and the physics-core part of `test_review_m1.py`.
- **New module tests (fast, `--workers 1`, 2,000 rays, whole suite < 15 s):**
  - `test_graph_model.py`, `test_graph_fmt.py`, `test_graph_validate.py` (one targeted mutation
    per rule S/T/M/O/P), `test_graph_resolve.py`, `test_graph_diff.py`.
  - `test_geometry_rects.py` (area conservation, dual cutouts, pose rotation),
    `test_geometry_trace.py` (closed-form parallel/perpendicular plates, `A_space` weighted
    reciprocity, zero back-hits, `cKDTree` visibility vs closed form, `.npz` cache hit/miss).
  - `test_cases_envload.py` (convex box exact match to `face_fluxes`, E3 band conservation, wall
    shadowing), `test_cases_runners.py` (analytic 2-node network through all 3 case kinds, margin
    picking), `test_report.py` (PNG shapes/counts, offline self-contained HTML check), `test_cli.py`
    (`run --quick` end-to-end).

### Migration and Tiered Regression Plan (Before Deleting Legacy Code)

Old modules stay untouched side-by-side until you sign off on the regression report. A temporary
fixture `tests/data/legacy_baseline.json` adds legacy `fixed_optics` (`0.70 / 0.855`) on cavity,
assembly, Jetson, and motor surfaces so like-for-like comparison is exact:

| Gate | What is compared (`CORNER_NOMINAL`, `AGED`) | Pass criterion |
|---|---|---|
| **R1** | Capacitances, conductances, power modes, limits | Mass/C within `1e-5` rel; conductances `1e-9` rel (already verified: `1e-6` / `0.0`) |
| **R2** | Payload-alone radiation links (surfaces grouped like legacy) | Every node-pair factor within `1%` or `3e-5 m^2` |
| **R3** | Dark sky (no Sun/Earth), full power, steady + 6 h transient, 3 coatings | Every node within `0.5 K` |
| **R4** | Payload alone with orbital environment (`+XVV`, beta `0, +/-75`, hot, 50% duty, cyclic) | Exterior absorbed power `1e-6` rel; cavity absorbed within `10%`; every node within `2 K` |
| **R5** | Full on-facility (`hot` beta `0, +75`; `cold` beta `0`), old vs new | Attribution table in `migration/regression_report.md` separating deck trace vs strip, `station_wall` vs 0.75 scalar, traced cavity Sun, and shading |
| **R5b** | Same as R5 with legacy `boundaries.py` given the new trace's deck/wall fractions | Every node within `2 K` (proves wiring identity; remainder is traced cavity Sun/shading) |

Once you sign off on `migration/regression_report.md`: freeze R1-R4 into a standalone
`tests/test_golden_baseline.py` (no imports of deleted modules), delete the 8 legacy modules and
their obsolete tests, archive legacy outputs, and run full `pytest`, `ruff`, and `mypy --strict`.

---

## 13. Disposition of Existing Artifacts

| Artifact | Action | Reason |
|---|---|---|
| `INPUTS.md` | **Keep** (update section 1 / 8A.1 for 3 EOL coatings + add brief index to `graphs/baseline.json` and `study.json`) | Remains the GIVEN/researched record; Rule P2 validates every `src` reference into it |
| `research/` | **Keep untouched** | Historical literature citations and scoping checks |
| `RESULTS.md`, `results/`, `core_breakdown.html` | **Move to `archive/2026-11_v1_study/`** | Preserves v1 study record and core audit without confusing them with new `runs/` |
| `README.md`, `.gitignore` | **Update** | Document new 5-command workflow; ignore `runs/` and `cache/` |

---

## 14. Deliberately Left Out

- Uncertainty bands (`LOW/NOM/HIGH`), `Corner` sweeps, and `NEW` (BOL) finishes.
- Non-candidate finishes and per-surface finish name tables.
- Automated design search, sensitivity tornados, 2D contour maps, decision matrices, verdicts.
- Non-rectangular/tilted CAD primitives, automatic contact/cutout inference, specular ray tracing.
- Multi-window duty patterns (`TWO`, `FOUR`, `ALT2`), beta-step transients, off-facility warm side,
  and 200 random off-facility attitudes (unless requested in Open Question #6).
- Steady-branch enumeration for switches, Poincare-shooting solver rewrite (cyclic solve is
  already 0.34 s), local web servers, CDN/JS build toolchains, and a separate shared site file.

---

## 15. Open Questions for the Owner

1. **Payload coating exceptions (`fixed_optics`):** The default coats every payload surface with
   the swept coating. Which surfaces, if any, must carry `fixed_optics` in `graphs/baseline.json`
   (e.g. lens glass fronts, conformal-coated Jetson PCB underside, commercial motor housing, or
   dark matte cavity interior), and with what `(absorptance, emittance)`?
2. **Single 6-month EOL absorptance:** `INPUTS.md` 8A.1 lists nominal vs upper 6-month values
   (`AZ-93`: 0.16 vs 0.18; `ST-10`: 0.10 vs 0.11; `ST-5`: 0.09 vs 0.10). Should `study.json` use
   the nominal EOL values (`0.16 / 0.10 / 0.09`) or the conservative upper values (`0.18 / 0.11 /
   0.10`)?
3. **Starboard station wall geometry:** Replacing the old `0.75` starboard blockage with a `0.64 m`
   square wall at `y = 0.275 m` (`z in [-0.245, 0.395]`) matches the `stbd_outer` view (~0.68),
   but also gives ~7-9% wall view to the backstop, cover, and cavity, and shades the backstop at
   `beta = -75 deg`. Is this representative of ELC-3, or do you have rough dimensions/distances for
   nearby ISS hardware?
4. **Switched conductors:** Keep optional `switch` support in the schema (unused in baseline, ~40
   lines) for testing a paraffin switch or heat pipe later, or drop switches completely?
5. **Off-facility scope:** Keep both `off_facility_free` and `off_facility_tray` with 24
   axis-aligned attitudes (cold only), or drop the tray and/or add random attitudes?
6. **Regression sign-off:** Gates R1-R4 are automated numeric passes; R5/R5b is an attribution
   report because unified geometry intentionally supersedes the strip formula and diffuse opening.
   Is signing off on that report acceptable before deleting the old code?
