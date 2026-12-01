# Round 3 (fable): final design of the graph-driven thermal tool

Example files for this design:

- `r3_fable_baseline_graph.json` -- the present payload as a graph file.
- `r3_fable_study.json` -- the shared study file.

Both are **byte-for-byte copies of `r2_gemini_baseline_graph.json` and
`r2_gemini_study.json`.** I did not write new ones on purpose: gemini's round-2 files
are my round-1 files with its fixes, I checked them (below), and identical examples are
worth more to the merge than my own spelling.

How I settled differences in this round: in round 2 each of us adopted the other's
round-1 choices, so several names crossed over (I took `masked_by`, `poses`,
`optical_override`; gemini took `cutouts`, `mechanisms`, `fixed_optics`). To stop the
swap, **this file uses gemini's round-2 name, field, file location, command and number
wherever the difference was not a matter of fact.** Where it was a matter of fact I
checked it against the code (section 1.2).

---

# 1. Agreed

## 1.1 Points on which the two designs agree

- **Two inputs.** `graphs/<name>.json` is one payload configuration. One shared
  `study.json` holds coatings, orbit, environments, numerics, schedules, cases, bars and
  heat-flow requests. No size, connection or part name is in Python.
- **Graph schema `tcs-graph/1`:** `materials`, `mechanisms`, `nodes`, `conductors`,
  `surroundings`. Units in key names. Body frame of `tcs/types.py`. Ids
  `[a-z][a-z0-9_]*`. Provenance by `tag`, `src`, `note` with the six tags of `INPUTS.md`.
- **Mass** as a list of items: `mass_kg` + `material`, or `size_m` + `material` for a
  solid plate, or `c_j_per_k` alone (the tray).
- **Surfaces** as axis-aligned rectangles written as spans: of `x_m`, `y_m`, `z_m` one
  is the plane and two are `[low, high]`; `normal` is the emitting side. Holes by
  `cutouts`, either `{"surface": "<id>"}` (a coplanar surface set into this one) or an
  explicit rectangle with `why` (a contact footprint).
- **No `exposure` label and no openings.** One ray trace per (surroundings, pose)
  variant over all surfaces. A miss goes to `space`. A hit on the back of a surface is a
  geometry error.
- **Surroundings as rectangles** on boundary or diffusion nodes (`deck`, `deck_back`,
  `station_wall`, `tray_top`, `tray_bottom`), each phase with its own `mount` conductor.
- **Sun and Earth loads from the same geometry** through a visibility map (2000
  directions, 6 x 6 points per patch), looked up with `scipy.spatial.cKDTree`;
  reflections spread with solar-band and infrared-band Gebhart factors.
- **Pose** by `mechanisms`: nodes with `"mechanism": "imaging"` are written in the stowed
  pose; `operating` is -90 deg about +y through the pivot.
- **Conductors** as `parts` in series (a conductance, or a bar from material, section
  and length; `count` for parallel), or an optional `switch`. No switch in the baseline.
- **Coating exception** by `fixed_optics` with a required `why`. None on any payload
  surface in the baseline. Required on every surroundings surface.
- **Power** as `power_w` per mode on the node; schedules in `study.json`; `off` is the
  reserved 0 W mode.
- **Three case kinds:** `cyclic_sweep`, `attitude_survey`, `transient`. Points picked by
  limit margin (`min_hot_margin`, `min_cold_margin`), never by node name.
- **Numerics** at the present values: 30 s steps, 0.02 K, 360 flux samples, 200,000 rays.
  Duty sweep from 0 to 1.0.
- **Resolved graph** per variant in `runs/<name>/resolved/`, with `sees` lists,
  `ea_m2` and `g300_w_per_k` per coating, `reference_env_loads_w`, and the full
  view-factor matrix as CSV.
- **Validation** by rule ids S, T, M, G, O, P, E with ERROR / WARN / INFO.
- **Viewer:** one self-contained `view.html`, four tabs (Graph, Geometry, Tables,
  Validation), reused for the heat-flow map.
- **Charts:** time, sweep, bars, heat-flow map; 4 x 4 grid of all payload nodes for the
  first two; bars for the nodes that have a limit.
- **Output** in `runs/<graph name>/` (no time stamp), replaced as a whole; geometry cache
  in `cache/geometry_<key>.npz`.
- **Five commands:** `check`, `run`, `diff`, `heatflow`, `fmt`. `heatflow` solves any
  point on demand. Optional `--workers N`.
- **Physics core:** `network.py` and `solve.py` unchanged; `radiation.py`, `env.py`
  extended; `types.py` trimmed; `finishes.py`, `payload.py`, `boundaries.py`,
  `studies.py`, `duty_cycle.py`, `design_search.py`, `plots.py`, `run_study.py` deleted.
- **Regression** in tiers R1 to R5 and R5b, an owner-signed report for the on-facility
  comparison, then a frozen `tests/test_golden_baseline.py`.
- **Old documents:** `INPUTS.md` kept and updated; `research/` untouched; `RESULTS.md`,
  `results/`, `core_breakdown.html` to `archive/2026-11_v1_study/`.

## 1.2 What I gave up or corrected after reading gemini's round 2

| Item | Settled as | Why |
|---|---|---|
| Surroundings in `study.json` with a `mount` block (my round 2) | in the graph file (gemini round 2) | fewer special concepts: the mount is an ordinary conductor and the footprint an ordinary cutout. Not clearly worse than mine; see dispute 5 |
| `poses` map, operating pose written | `mechanisms`, stowed pose written | naming only |
| `masked_by` | `cutouts` with `{"surface": ...}` or a rectangle | gemini's two forms cover the footprint too |
| `optical_override` / `reason` | `fixed_optics` / `why` | naming only |
| top-level `power` table | `power_w` on the node | naming only |
| `x`, `y`, `z` keys | `x_m`, `y_m`, `z_m` | gemini is right: my own unit rule required the suffix |
| coating ids and fields | `az93`, `st10`, `st5`; `specular`, `min_service_temp_c` | naming only |
| my smaller station wall at the deck edge | the 0.64 m wall at y = 0.275 m, with `deck_back` | traced by both agents; it is an owner question either way |
| duty list to 0.7 | to 1.0 | fact: `eclipse_fraction(75 deg, 410 km)` is 0.0, so full-sun orbits allow continuous imaging |
| rule M3 fired on my own baseline | `kick_port_jetson` uses `mass_kg`; M3 only on nodes that have surfaces | fact: the node has `size_m` and no surface in my round-1 file |
| space area left open | `A_space = sum of surface areas`; `F[space, i] = A_i F[i, space] / A_space` | gemini's closure is exact and explicit; with space black the links do not depend on `A_space` |
| chunked dot products for direction lookup | `cKDTree` | simpler and small |
| 30 modules | gemini's 16 | grouping only; see dispute 4 for the line count |
| `plot` command, `--all-nodes` | dropped | a full run is now under a minute; all 16 nodes are always drawn |
| `.cache/`, 150 dpi, archive folder name | `cache/`, 180 dpi, `archive/2026-11_v1_study/` | naming only |
| one-step folder rename | write `<name>.tmp`, move old to `<name>.old`, rename, delete | fact: a rename over an existing folder fails on Windows |
| viewer without drag, pan, zoom | with them, and `view_xy` optional | not clearly worse |

Checks made this round (throwaway scripts; nothing written but my council files):

| Check | Result |
|---|---|
| `r2_gemini_baseline_graph.json` against `r1_fable_baseline_graph.json`, key names mapped, texts ignored | identical in every number, id, surface, cutout and conductor except the one intended change (`kick_port_jetson`: `mass_kg` 0.30375 instead of `size_m`; same mass) |
| `r2_gemini_study.json` | my round-1 file plus `specular`, `min_service_temp_c`, duty to 1.0, three `bars` entries |
| `SwitchSense` in `tcs/types.py` | `COLDER_END`, `NODE_A`, `NODE_B`: the file values are `colder_end`, `node_a`, `node_b` |
| Gate R3 (dark sky), not measured before | worst node 0.40 K at full power, 0.35 K at orbit-mean power: inside the 0.5 K gate |
| Gates R4 and R5b as written in gemini round 2 (taken from my round 1) | **would fail**: 2.8 K against "2 K" (R4, beta +75), 5.9 K against "2 K" (R5b, beta +75). See dispute 1 |
| Sunlit share of the orbit at beta 0 (`eclipse_fraction` in `tcs/env.py`) | 0.6112, and 1.0 at beta 75. Gemini's text says 0.614; the design is not affected |
| The -40 C adhesive rating in `INPUTS.md` 8A.1 | stated on the 10 mil row only. In the study file the 5 mil value is tagged `VERIFIED`; it is `ASSUMED`. See dispute 6 |

# 2. Still in dispute

Measured against `r2_gemini.md`. If gemini's final already agrees, the item is closed.

1. **Regression thresholds (a matter of fact).** Gemini round 2 keeps my round-1 gates
   "R4: every node within 2 K, cavity load within 10 percent" and "R5b: every node within
   2 K". My round-2 prototype measured 2.8 K (R4) and 2.2 K / 5.9 K (R5b, beta 0 / +75).
   Position: use the measured values as trip-wires (section 4.14), and add gate R1b (the
   new case layer, fed the present model's links and loads, reproduces the present
   temperatures to 0.01 K), which is the only exact end-to-end check available.
2. **Colour of `st5`.** Gemini: sky blue `#56b4e9` beside AZ-93 blue `#0072b2`.
   Position: green `#009e73`. Two blues as thin solid and dashed lines in sixteen small
   panels are hard to tell apart.
3. **The resolved graph must be the same bytes for the same inputs.** Gemini lists
   "cache hit/miss" in its `trace` block. Position: put that in `run.json`; otherwise
   the owner's diff of two resolved graphs starts with noise.
4. **Code size forecast.** Gemini: 16 modules, about 3,200 lines. Position: I take the 16
   modules, but with a docstring on every function I expect 4,500 to 5,000 lines. Rule
   for the build: split a module when it passes 400 lines. Nothing to arbitrate.
5. **Mirror-image risk.** If gemini's final adopts my round-2 choices (surroundings in
   `study.json` with a `mount` block, `poses`, `masked_by`, `optical_override`, the
   `power` table, the smaller wall), the two finals differ again in names only. Position:
   take the names of this file, which are gemini's round 2 and my round 1 and so appear
   in most of the six earlier files; both example files already use them. The one
   substantive item is where the surroundings live. Either works. In the graph file
   there are fewer concepts; in `study.json` a correction is one edit. My vote: in the
   graph file, with `diff` showing any drift.
6. **Small additions and one tag, none of which renames anything.** Mine and not in
   gemini round 2: rules S8 (conductance above 100 W/K) and E5 (temperature outside 3 K
   to 1000 K); `--quick` writes to `runs/<name>.quick/` so that it cannot replace a full
   result; `fmt --check`; `heatflow --attitude N` for the survey cases; the signed new
   numbers stored in the golden test. And the 5 mil adhesive limit is `ASSUMED`, not
   `VERIFIED`. Position: keep them; each is a few lines and guards a real slip.

# 3. Open questions for the owner

Only those that change the design. Each has a recommended default; the design below is
written with the defaults.

**Q1. A new baseline: the geometry-derived model runs hotter on-facility than the
present model. Do you accept it?**

What was measured (my round-2 prototype: same nodes, conductors, power and old optical
properties as the present model; hot environment; 50 percent duty; the 0.64 m wall):

| | Present model | Geometry-derived | Shift |
|---|---|---|---|
| Visible camera, orbit maximum, beta 0 | 58.6 C | 62.8 C | +4.3 K |
| Visible camera, orbit maximum, beta +75 | 62.6 C | 69.7 C | +7.1 K |
| Jetson, orbit maximum, beta 0 | 56.7 C | 60.8 C | +4.2 K |
| Jetson, orbit maximum, beta +75 | 70.2 C | 78.0 C | +7.9 K |
| Largest shift of any node, beta 0 / +75 | | | 6.0 K / 9.2 K |
| Payload alone in space, largest shift, beta 0 / +75 | | | 1.1 K / 2.8 K |
| No Sun and no Earth, largest shift | | | 0.4 K |

(With the smaller wall of my round 2 the largest shifts were 5.0 K and 8.9 K.)

Where the shift comes from, each part reproduced separately:

- **About 3 K: what the outer faces see.** The present model takes the deck view from a
  strip formula that its own docstring calls a lower bound (0.11 and 0.19). The ray
  trace of the same 0.45 x 0.24 m deck gives 0.13 and 0.21 to 0.23. A face that sees
  30 C deck in place of 3 K space runs warmer. Giving the present model the traced
  fractions moves it 2.5 to 3.5 K toward the new one.
- **The rest, growing with beta: where sunlight lands.** The present model multiplies
  direct sunlight by a face's "space share", so at beta +75 the Jetson face absorbs
  8.4 W in place of 9.4 W although the deck barely shades it. It also spreads the beam
  that enters the aperture evenly over the cavity; in the new model that beam lands on
  the starboard kickplate (+2.1 W there).
- With no surroundings and no Sun the two models agree to 0.4 K, so the network itself
  is the same.

The regression gate: everything that does not change is tested exactly (R1, R1b); the
radiation network to 1 percent (R2) and 0.5 K (R3); the method change is a report
(R5, `migration/regression_report.md`) with the table above for every node and three
cases, which you sign before the old code is deleted.

What you are asked to decide: accept the geometry-derived numbers as the new baseline
(the hot-case margins shrink: the Jetson's from about 20 K to about 12 K at beta +75;
the visible camera is above its 45 C limit in both models), or keep the present
method (faces labelled exterior or cavity, fractions per direction) and its numbers.

**Recommended default: accept the new baseline.** Decision 3 asks for loads derived
from the rectangles, both agents ended there independently, and each part of the shift
is a named approximation of the present model, not a new assumption. The numbers above
are from a prototype; the R5 report repeats them with the real code.

**Q2. Which payload surfaces do not take the swept coating?** (A) none; (B) the two lens
fronts, the underside of the Jetson board and the motor housing (0.7, 3.5 and 1.9
percent of the 0.256 m^2 radiating area); (C) B plus a dark cavity interior and imaging
group. For B and C, with what absorptance and emittance?
**Default: A** in `baseline.json`, as the brief's default reading. B is the physically
likely answer; it is three `fixed_optics` entries once you give the values.

**Q3. The single 6-month value per coating.** 0.16 / 0.10 / 0.09 (AZ-93, 10 mil, 5 mil)
or the upper values 0.18 / 0.11 / 0.10 of `INPUTS.md` 8A.1?
**Default: 0.16 / 0.10 / 0.09**, with emittance 0.91 / 0.85 / 0.78.

**Q4. "Starboard blocked" as geometry.** It is now one black wall, 0.64 m square, 0.20 m
from the starboard kickplate, which that kickplate sees at 0.68. Because it is a real
rectangle it is also seen at 7 to 9 percent by the backstop, the cover and the lens
fronts, and it shades the backstop at beta -75. A smaller wall at the deck edge changed
temperatures by about 1 K. Can you give rough sizes and distances of the real structure?
**Default: the 0.64 m wall**, tagged ASSUMED.

**Q5. Switched conductors.** **Default: keep** the optional `switch` element (unused in
the baseline; the solver already has it).

**Q6. Off-facility scope.** **Default:** 24 axis-aligned attitudes, cold environment,
payload alone and on the tray; no random attitudes, no warm side.

---

# 4. The final design

This part stands alone. It repeats what is agreed and uses the defaults of section 3.

## 4.1 The tool in one page

You keep two kinds of input file and get one output folder per payload configuration.

```
graphs/<name>.json  --+
                      +--> check --> resolve geometry --> solve cases --> tables --> charts
study.json  ----------+       |             |                                 |
                        validation.md   resolved/*.json                  view.html,
                                        (what was derived)               heatflow/*.html
```

- **`graphs/<name>.json`** is the payload: parts (nodes), their mass, power and limits,
  their radiating faces as rectangles, the conduction paths between them, and the
  surroundings of each mission phase. An agent copies and edits this file. You read it.
- **`study.json`** is the question asked of every payload: the three coatings, the orbit,
  the hot and cold environments, the cases (a) to (d), and the solver settings. It
  changes rarely.
- **The code** holds physics and bookkeeping only. No size, part name, connection or
  coating value is in Python.
- **`runs/<name>/`** holds everything the tool derived or solved for that graph: a
  validation report, the resolved graph (every derived number), an interactive view,
  tables, charts and heat-flow maps.

Every payload surface takes the one coating being swept. A surface that cannot take it
says so in the graph file with `fixed_optics` and a reason, and is listed first in the
validation report.

## 4.2 Layout

```
thermal_coating_study/
  thermal.py                  command line: check, run, diff, heatflow, fmt
  study.json                  shared study definition       (= r3_fable_study.json)
  graphs/
    README.md                 one-page schema and edit rules for the agent
    baseline.json             the present payload           (= r3_fable_baseline_graph.json)
    <name>.json               one file per configuration
  tcs/
    types.py                  kept, trimmed
    env.py                    kept, extended
    radiation.py              kept, extended
    network.py                kept, unchanged
    solve.py                  kept, unchanged
    graph/
      model.py                graph dataclasses, strict loader, mass and conductance
      fmt.py                  canonical file format
      validate.py             rules S, T, M, O, P; writes validation.md and .json
      resolve.py              resolved-graph builder and writer
      diff.py                 difference of two graphs, resolved graphs and summaries
    geometry/
      rects.py                spans to patches, cutouts, pose rotation; rules G1 to G4
      trace.py                view factors, visibility map, cache; rules G5 to G7
    cases/
      study.py                study.json dataclasses, loader, power schedules
      envload.py              Sun and Earth loads, radiation links, network assembly
      runners.py              the three case kinds, worker pool
      results.py              result rows, margin picking, heat flows; rules E1 to E5
    report/
      tables.py               CSV writers
      charts.py               charts (a), (b), (c)
      html_view.py            writes view.html and heatflow/*.html
      view_template.html      the page: HTML, CSS, SVG, plain JavaScript
  tests/                      kept physics tests, new tests, tests/data/
  migration/                  temporary: exporter and regression report (section 4.14)
  runs/                       generated, not in git
  cache/                      generated, not in git
  archive/2026-11_v1_study/   old report, old results, old core review page
  INPUTS.md  README.md  research/  pytest.ini  .gitignore
```

What happens to the present code (18,101 lines with `run_study.py`):

| File | Lines | Action |
|---|---:|---|
| `tcs/network.py`, `tcs/solve.py` | 1,154 | keep unchanged |
| `tcs/types.py` | 488 | trim: remove `Level`, `Band`, `Corner`, `FinishState`, `Finish`, `Optical` |
| `tcs/env.py` | 406 | extend: `face_fluxes` takes optional `vis_sun` and `vis_cap`; without them the result is bit-for-bit as today. The `ENV_*` tables move to `study.json` |
| `tcs/radiation.py` | 490 | extend: `space` as a passive surface, back-hit counts, weighted reciprocity, one random stream per surface, public `first_hits` |
| `tcs/finishes.py` | 278 | delete (now `coatings` in `study.json`) |
| `tcs/payload.py` | 1,424 | delete (now `graphs/baseline.json`) |
| `tcs/boundaries.py` | 1,396 | delete (now `surroundings` in the graph and `tcs/cases/`) |
| `tcs/studies.py` | 3,319 | delete (now `tcs/cases/runners.py`) |
| `tcs/duty_cycle.py` | 1,897 | delete (now a `duty` list on a case) |
| `tcs/design_search.py` | 1,025 | delete (dropped by owner decision) |
| `tcs/plots.py` | 5,051 | delete (now `tcs/report/`) |
| `run_study.py` | 1,171 | delete (now `thermal.py`) |

15,561 lines are deleted. The new code is 16 Python modules and one HTML template. My
forecast is 4,500 to 5,000 lines with the docstrings the repository rules require
(gemini forecasts 3,200); either way it is under a third of today. Build rule: a module
that passes about 400 lines is split.

All new code follows the repository rules: SI units (kelvin inside, deg C in files and
reports), ASCII, strict type annotations, a docstring on every function and class,
`@dataclass(slots=True)`, no `**kwargs`, no dispatch tables, 100-column lines. Everything
below `thermal.py` is a pure function except file and cache access.

## 4.3 The graph file: `graphs/<name>.json`

The complete present payload is `r3_fable_baseline_graph.json`: 16 nodes, 20 conductors,
38 payload surfaces and three surroundings in 290 lines. Checked against the present
code: 6.100000 kg, 4,834.74 J/K (every node within 1e-6), all 20 conductances
identical, power 50.00 / 11.11 / 27.78 W (imaging / idle / heater).

### 4.3.1 Conventions

- **Format:** plain JSON, written by `thermal.py fmt` with one record (surface, mass
  item, conductor part) per line, so a text diff shows one line per change.
- **Units** are SI and are in the key name: `_m`, `_kg`, `_w`, `_w_per_k`, `_w_per_m_k`,
  `_j_per_kg_k`, `_j_per_k`, `_kg_per_m3`, `_deg`, and `_c` for deg C (converted to
  kelvin on load).
- **Frame:** the body frame of `tcs/types.py`. +x is the stowed lens direction (ram
  on-facility), +y the outward normal of the starboard kickplate (motor side), +z the
  open aperture side (nadir on-facility). z = 0 is the mounting-plate face; x = 0 and
  y = 0 are the centrelines of the envelope.
- **Ids** match `[a-z][a-z0-9_]*` and are unique among nodes, among surfaces and among
  conductors, payload and surroundings together. Reserved: `space` (the sink) and `off`
  (the 0 W power mode). Derived radiation links are named `rad:<node_a>:<node_b>`.
- **Provenance:** every material, mass item, conductor part, switch, surface,
  `fixed_optics`, limit set, power set and boundary temperature has a `tag`, one of
  `GIVEN`, `DERIVED`, `VERIFIED`, `SNIPPET`, `ASSUMED`, `OPEN` (the tags of `INPUTS.md`),
  and may have `src` (a section of `INPUTS.md` or a file in `research/`) and `note`.
- **Strict:** an unknown key, a missing required key or a wrong type is an error.

### 4.3.2 Top level

| Key | Content |
|---|---|
| `schema` | `"tcs-graph/1"` |
| `name`, `description`, `frame` | text; `name` is the name of the output folder |
| `totals` | optional given totals (`mass_kg`, `power_w` per mode). Checked, never used in the physics |
| `materials` | id to `cp_j_per_kg_k`, optional `k_w_per_m_k` and `rho_kg_per_m3` |
| `mechanisms` | rigid rotations (the imaging assembly) |
| `nodes` | the payload parts |
| `conductors` | the conduction paths inside the payload |
| `surroundings` | phase name to `{description, nodes, conductors}` |

### 4.3.3 Nodes

```json
{"id": "kick_stbd", "label": "Starboard kickplate", "group": "structure", "view_xy": [11, 5],
 "mass": [
   {"what": "kickplate body", "material": "al6061", "size_m": [0.200, 0.150, 0.0125], "tag": "GIVEN", "src": "INPUTS 3.2"},
   {"what": "quarter of strap copper (0.29 kg)", "material": "copper", "mass_kg": 0.0725, "tag": "ASSUMED"},
   {"what": "quarter of fasteners and harness (0.30 kg)", "material": "fasteners", "mass_kg": 0.075, "tag": "ASSUMED"}
 ],
 "surfaces": [ ... ]}
```

| Key | Required | Content |
|---|---|---|
| `id`, `label` | yes | id and the name shown in views and charts |
| `mass` | on every node that is not a boundary | list of items, summed. An item is `mass_kg` + `material` (C = m cp), or `size_m` [dx, dy, dz] + `material` (m = dx dy dz rho), or `c_j_per_k` alone (heat capacity with no payload mass; the tray) |
| `surfaces` | yes, may be `[]` | the radiating faces (4.3.4) |
| `power_w` | no | watts per power mode, for example `{"imaging": 25.0, "idle": 10.0, "heater": 25.0}`. A mode not listed is 0 W |
| `limits_c` | no | any of `cold_survival`, `min_turn_on`, `hot_operating` |
| `mechanism` | no | id of the mechanism that moves this node's surfaces |
| `kind` | no | `"diffusion"` (default) or `"boundary"`. A boundary has `temp_c`, a number or `{"hot": ..., "cold": ...}` per environment, and no `mass` |
| `group` | no | colour and fallback placement in the view |
| `view_xy` | no | `[column, row]` in the view, so the drawing does not move between iterations |

A mass item with `size_m` gets its mass from the size, so a plate that is made larger
gets heavier without a second edit.

### 4.3.4 Surfaces

Every radiating face, inside or outside, payload or surroundings, is one flat, one-sided,
axis-aligned rectangle:

```json
{"id": "stbd_outer", "normal": "+y", "x_m": [-0.1, 0.1], "y_m": 0.075, "z_m": [0.0, 0.15], "tag": "GIVEN", "src": "INPUTS 3.2",
 "cutouts": [
   {"surface": "motor_outer"}
 ]},
```

- Of `x_m`, `y_m`, `z_m`, exactly one is a number (the plane) and two are `[low, high]`.
  `normal` is `"+x"`, `"-x"`, `"+y"`, `"-y"`, `"+z"` or `"-z"`, along the plane axis.
  It is the side that emits.
- `cutouts` removes area. Two forms:
  1. `{"surface": "<id>"}`: the rectangle of another surface in the same plane with the
     same normal (the Jetson face in the port kickplate, the motor in the starboard
     kickplate, the lens fronts in the assembly front). Moving the inset surface is one
     edit; no coordinate is written twice.
  2. `{"x_m": [...], "y_m": [...], "why": "..."}`: an explicit rectangle in the two span
     axes, for area covered by a contact that does not radiate (the payload footprint on
     the deck and on the tray).
- List every face that radiates. Do not list contact faces. A thin plate that radiates
  from both sides is two surfaces in one plane with opposite normals (`cover_inner` and
  `cover_outer`, `deck` and `deck_back`).
- There is no "exterior" or "cavity" label and no "opening". What a face sees is found
  by the ray trace (4.5). A face that the Sun can reach through the aperture gets that
  sunlight; nobody has to say so.
- **Coating:** a payload surface takes the swept coating unless it has `fixed_optics`
  with a required `why`. The baseline has none on the payload (see Q2). The form, with
  example values only:

```json
"fixed_optics": {"absorptance": 0.70, "emittance": 0.855, "why": "lens glass cannot carry paint or tape", "tag": "ASSUMED"}
```

- Every surface in `surroundings` must have `fixed_optics`, because the station does not
  get our coating.

### 4.3.5 Mechanisms and pose

```json
"mechanisms": [
  {"id": "imaging", "axis": "y", "pivot_m": [0.00625, 0.0, 0.075], "poses_deg": {"stowed": 0.0, "operating": -90.0}}
]
```

Nodes with `"mechanism": "imaging"` have their surfaces written in the 0 deg pose
(stowed, lens fronts toward +x). For a case with `"pose": "operating"` the tool turns
those surfaces -90 deg about the +y axis through the pivot, so the lens fronts face +z.
A pose angle must be a multiple of 90 deg, so that every rectangle stays axis-aligned.
Mass, power and conductors do not change with pose.

### 4.3.6 Conductors

A conductor lists its `parts` in series. A part is a conductance, or a bar from material,
cross-section and length; `count` puts identical parts in parallel:

```json
{"id": "backstop_port", "a": "backstop", "b": "kick_port_rest", "parts": [
   {"what": "M4 bolt", "g_w_per_k": 0.6, "count": 2, "tag": "ASSUMED", "src": "INPUTS 4, 8A.3"},
   {"what": "backstop, centre to joint", "material": "al6061", "section_m": [0.0125, 0.150], "length_m": 0.0625, "tag": "DERIVED"},
   {"what": "kickplate, centre to -x end", "material": "al6061", "section_m": [0.0125, 0.150], "length_m": 0.100, "tag": "DERIVED"}]},
```

Bar: G = k x section area / length. Series: 1/G = sum of 1/(count x G_part). This one
resolves to 0.739483 W/K, as in the present code. Changing a strap is one number.

A conductor may have a `switch` in place of `parts` (none in the baseline). The fields
map one to one to `ThermalSwitch` in `tcs/types.py`, which the solver already handles:

```json
{"id": "strap_camera", "a": "end_fitting", "b": "backstop",
 "switch": {"g_on_w_per_k": 0.136, "g_off_w_per_k": 0.016, "on_above_c": 5.0, "off_below_c": 0.0,
            "sense": "node_b", "q_max_w": null, "starts_on": false, "tag": "ASSUMED",
            "note": "example only: a paraffin switch in series with the camera strap"}}
```

`sense` is `colder_end`, `node_a` or `node_b`.

### 4.3.7 Surroundings

`surroundings` maps a phase name to nodes and conductors of the same form as the
payload's. The baseline has three:

| Phase | Nodes and surfaces | Mount |
|---|---|---|
| `on_facility` | `facility` (boundary, 30 C hot / 0 C cold): `deck`, 0.45 x 0.24 m at z = 0 with the payload footprint cut out, and `deck_back`. `station` (boundary, 50 C / -50 C): `station_wall`, 0.64 m square at y = 0.275 m | `plate` to `facility`, 0.05 W/K |
| `off_facility_free` | none: the payload alone in space | none |
| `off_facility_tray` | `tray` (18,000 J/K): `tray_top` with the footprint cut out, `tray_bottom`, 1 m^2 each, absorptance 0.435, emittance 0.84 | `plate` to `tray`, 1.0 W/K |

The surroundings are in the graph file, not in the study file, because they touch the
payload: the footprint is a cutout on the deck, and the mount is a conductor to a
payload node. The price is that every graph file carries its own copy; `thermal.py diff`
reports any difference between two copies, and the agent rule (4.12) is not to edit
them except to change a cutout.

## 4.4 The study file: `study.json`

The complete file is `r3_fable_study.json` (78 lines). `schema` is `"tcs-study/1"`. No
node name and no surface name appears in it, so it runs on any graph.

| Block | Content (baseline values) |
|---|---|
| `coatings` | `az93` 0.16 / 0.91; `st10` (silver Teflon 10 mil) 0.10 / 0.85; `st5` (5 mil) 0.09 / 0.78. One 6-month absorptance and one emittance each. `specular` (true for silver Teflon; information only, the model treats all reflection as diffuse) and `min_service_temp_c` (-40 for the silver Teflon adhesive, null for AZ-93) |
| `orbit` | 410 km; albedo correction for Sun angle on |
| `environments` | `hot`: 1414 W/m^2, albedo 0.31, Earth IR 274 W/m^2. `cold`: 1322, 0.16, 200 |
| `space_temp_k` | 3.0 |
| `guideline_c` | -46 and 55, drawn on charts as a dotted line |
| `numerics` | 200,000 rays per surface, seed 20261125, back-hit limit 0.001, 2000 visibility directions, 6 x 6 points per patch, 360 flux samples per orbit, 30 s steps, 0.02 K, at most 400 orbits, 60 s transient steps |
| `schedules` | `off`, `idle`, `heater`: constant modes. `imaging`: one window per orbit centred on orbit noon, `duty` x period long, clipped to the sunlit arc; mode `imaging` inside, `idle` outside |
| `cases` | the nine cases below |
| `bars` | which cases feed each bar chart |
| `heatflow` | which points get a heat-flow map in every run |

One note on a number in that file: `INPUTS.md` 8A.1 gives the -40 C adhesive rating on
the 10 mil row only. The -40 for 5 mil is an assumption and is to be tagged `ASSUMED`
when the file is installed.

**Case kinds.** Every case runs once per coating.

| Kind | What it does |
|---|---|
| `cyclic_sweep` | the repeating orbit (the temperature history that returns to its start) for each `beta_deg`, and for each `duty` if the case lists duties |
| `attitude_survey` | steady state under orbit-mean loads for 24 axis-aligned attitudes x each beta, then a repeating orbit at the coldest and the warmest point of each coating |
| `transient` | starts from a point of another case (`from`), or from a uniform temperature, and runs for `duration_h` or `duration_orbits` |

**The nine cases:**

| Id | Kept case | Kind | Surroundings, pose | Environment, power | Swept |
|---|---|---|---|---|---|
| `a_hot` | (a) | cyclic | on-facility, operating | hot, imaging 50 percent | 13 betas, -75 to +75 |
| `a_cold` | (a) | cyclic | on-facility, operating | cold, idle | 13 betas |
| `b_duty` | (b) | cyclic | on-facility, operating | hot, imaging | duty 0 to 1.0 in steps of 0.1 at beta -75, 0, +75 |
| `c_off` | (c) | survey | payload alone, stowed | cold, off | 24 attitudes x 5 betas |
| `c_off_tray` | (c) | survey | on the tray, stowed | cold, off | 24 attitudes x 5 betas |
| `c_cooldown` | (c) | transient | from the coldest point of `c_off` | off, 72 h from 20 C | |
| `d_unpowered` | (d) | cyclic | on-facility, stowed | cold, off | 13 betas |
| `d_power_on` | (d) | transient | from the coldest point of `d_unpowered` | Jetson 25 W as heater, 24 h | |
| `d_startup` | (d) | transient | from `b_duty` at duty 0, beta +75 | imaging 50 percent, 12 orbits | |

**Picking a point.** `{"pick": "min_hot_margin"}` is the point with the smallest
`hot_operating - T_max` over all nodes that have the limit; `min_cold_margin` likewise
with `T_min - cold_survival`. `{"where": {"duty": 0.0, "beta_deg": 75}}` names a point.
A point is never picked by naming a node. In file names a point is written
`beta+75`, `beta0_duty0.5`, `att07_beta-75`.

**Duty above the sunlit arc.** At beta 0 the sunlit arc is 0.611 of the orbit, so a
duty of 0.7 runs as 0.611. The table records both `duty` and `duty_effective`, and the
chart marks the ceiling. At beta +/-75 there is no eclipse and duty 1.0 is real.
(`eclipse_fraction` in `tcs/env.py` gives a sunlit share of 0.6112 at beta 0 and 1.0 at
beta 75; gemini's text says 0.614.)

## 4.5 How radiation and Sun and Earth loads come from the rectangles

A **variant** is one (surroundings, pose) pair. The study uses four: on-facility
operating, on-facility stowed, payload alone stowed, on-tray stowed. For each variant:

1. **Patches** (`geometry/rects.py`). Turn the surfaces of moving nodes to the pose. Cut
   the cutouts out of each rectangle, which leaves a few smaller rectangles (patches).
   Add the surfaces of the surroundings. The baseline on-facility has 41 surfaces.
2. **View factors** (`radiation.py`, `geometry/trace.py`). From each surface, 200,000
   rays leave in random directions (cosine-weighted). Each ray ends on the front of
   another surface, or on nothing, which counts as `space`. A ray that ends on the
   **back** of a surface means the geometry has a hole or a missing face; more than
   0.1 percent of a surface's rays doing so is an error (rule G5) that names both
   surfaces. The baseline has zero back-side hits in all four variants.
   - Each surface has its own random stream, from (seed, surface id), so an edit to one
     surface does not move the noise of unrelated ones.
   - `space` is a passive surface with area `A_space` = the sum of all surface areas and
     `F[space, i] = A_i F[i, space] / A_space`. The matrix is then made reciprocal
     (`A_i F_ij = A_j F_ji`) and each row made to sum to 1, weighting each surface by
     rays per unit area. Space is black, so the links do not depend on `A_space`.
     (Gemini measured 41 iterations and a remaining error of 9e-10.)
3. **Infrared links.** For each coating, the existing `gebhart` and `radiation_links`
   turn view factors and emittances into one link per node pair, including links to
   `space`, `facility`, `station` and `tray`. These are the `RadLink` objects the solver
   already uses.
4. **Visibility map** (`geometry/trace.py`). For 2000 evenly spread directions and a
   6 x 6 grid of points on each patch: is the way to infinity clear? `vis[s, d]` is the
   clear share of surface `s` in direction `d`. Lookup of a Sun or Earth direction is by
   nearest direction, with `scipy.spatial.cKDTree`.
5. **Incident power** (`env.py`, `cases/envload.py`). For each of 360 orbit samples
   `env.py` gives, as today, the Sun direction, the eclipse flag and the visible Earth
   cap as a grid of elements. For surface `i` with area `A_i` and normal `n_i`:
   - direct Sun: `S A_i max(0, n_i . s) vis[i, s]`, zero in eclipse;
   - Earth infrared and albedo: the present sums over the Earth cap, each element
     multiplied by `vis[i, direction of the element]`.
   A face that nothing blocks gets exactly what `face_fluxes` gives today (`vis` = 1).
   The three coatings share the incident power.
6. **Absorbed power.** Reflected light is followed with the same view factors:
   `Q_abs[j] = a_j Q_inc[j] + sum_i (1 - a_i) Q_inc[i] B[i, j]`, where `a` is the solar
   absorptance and `B` the Gebhart matrix of the solar absorptances for Sun and albedo,
   and `a` the emittance and `B` the Gebhart matrix of the emittances for Earth infrared.
   Absorbed plus lost to space equals incident (rule E3). The power absorbed by the
   surfaces of a node is that node's environmental load at each sample.
7. **Network.** Nodes (heat capacity, or fixed temperature for a boundary), conductors,
   radiation links and the load history (environment plus power schedule) make a
   `Network` and a `LoadSchedule`. `solve_cyclic`, `solve_steady` and `solve_transient`
   are used as they are.

What this replaces in the present model: the deck strip formula, the 0.75 "starboard
blocked" scalar, the scaling of all fluxes by a "space share", and the rule that light
entering the aperture is spread evenly. That is why on-facility numbers move (Q1).

Known limits, stated once:

- Reflection is diffuse. Silver Teflon is specular in reality (`specular: true` is
  recorded and shown, not modelled).
- The visibility map has a finite grid. Gemini measured the largest error on the
  baseline: 0.35 W of incident direct Sun on the cavity floor at beta 0, about 0.06 W
  absorbed with AZ-93, under 0.15 K. Rule G7 compares the map with the ray trace
  (clear-sky share against `F[i, space]`) and warns above 0.01.
- Boundary surfaces (deck, station wall) are at fixed temperature and black; sunlight
  they absorb does not heat them.
- Rectangles are axis-aligned. A tilted or round part is entered as a rectangle of
  equal area (the lens fronts are squares of the aperture area).

## 4.6 The resolved graph

Decision 3 asks that everything derived is written out where you can read it. Each
`check` and each `run` writes, per variant:

- `runs/<name>/resolved/<surroundings>__<pose>.json`
- `runs/<name>/resolved/<surroundings>__<pose>.view_factors.csv` (the full matrix,
  surfaces x surfaces plus `space`)

Content of the JSON (excerpt for `on_facility__operating`; areas, heat capacity,
conductances and the `sees` values are measured, the other numbers show the form):

```json
{
  "schema": "tcs-resolved/1",
  "graph": {"name": "baseline", "sha256": "6f1c..."},
  "variant": {"surroundings": "on_facility", "pose": "operating"},
  "trace": {"rays_per_surface": 200000, "ray_seed": 20261125, "geometry_key": "a41b9c0e77d2f310",
            "surfaces": 41, "patches": 56, "worst_back_hit": 0.0},
  "totals": {"mass_kg": 6.1, "c_j_per_k": 4834.74, "area_swept_m2": 0.25605, "area_fixed_m2": 0.0,
             "power_w": {"imaging": 50.0, "idle": 11.11, "heater": 27.78}},
  "nodes": [
    {"id": "kick_stbd", "kind": "diffusion", "mass_kg": 1.16, "c_j_per_k": 980.11, "area_m2": 0.059475,
     "power_w": {}, "limits_c": {}}
  ],
  "conductors": [
    {"id": "backstop_port", "a": "backstop", "b": "kick_port_rest", "g_w_per_k": 0.739483,
     "parts_w_per_k": [1.2, 5.01, 3.13125]}
  ],
  "surfaces": [
    {"id": "stbd_outer", "node": "kick_stbd", "normal": "+y", "center_m": [0.0, 0.075, 0.075],
     "size_m": [0.2, 0.15], "area_m2": 0.0251, "cut_m2": 0.0049, "finish": "swept", "back_hit": 0.0,
     "sees": [{"to": "station_wall", "f": 0.682}, {"to": "space", "f": 0.181}, {"to": "deck", "f": 0.137}],
     "sky_from_visibility": 0.183, "earth_view_xvv": 0.012}
  ],
  "radiation": {
    "az93": [
      {"id": "rad:kick_stbd:station", "ea_m2": 0.0161, "g300_w_per_k": 0.0986},
      {"id": "rad:kick_stbd:space", "ea_m2": 0.0117, "g300_w_per_k": 0.0717}
    ]
  },
  "reference_env_loads_w": {
    "condition": "hot, XVV_POS, coating az93, orbit mean",
    "beta0":  {"kick_stbd": {"sun_inc": 1.1, "albedo_inc": 0.4, "earth_ir_inc": 0.9, "absorbed": 1.3}},
    "beta75": {"kick_stbd": {"sun_inc": 9.8, "albedo_inc": 0.1, "earth_ir_inc": 0.9, "absorbed": 2.6}}
  },
  "checks": {"row_sum_error": 1e-12, "reciprocity_error": 9e-10, "largest_move_from_raw": 0.004,
             "sky_agreement": 0.003}
}
```

- `sees` lists every target with a view factor of 0.001 or more, largest first, always
  with `space`. This is the place to check that a face sees what you expect.
- `g300_w_per_k` = 4 x sigma x (300 K)^3 x `ea_m2` puts a radiation link in the same
  unit as a strap, so the two can be compared by eye.
- `reference_env_loads_w` lets you check Sun and Earth loads before anything is solved.
- The file has no time stamp and no cache flag: the same inputs give the same bytes, so
  two resolved graphs can be compared with any diff tool. Timings and whether the cache
  was used are in `run.json`.

## 4.7 Validation

Each finding has a rule id, a severity, the id of the object and one sentence. Findings
go to `validation.md` (plain text, read first), `validation.json` and the Validation tab
of `view.html`. An ERROR stops the run with exit code 1. A WARN does not.

`validation.md` starts with two tables you should always look at: the list of
`fixed_optics` exceptions with their share of the radiating area (rule O1), and the
count of values by tag with the list of ASSUMED and OPEN ones (rule P1).

Static rules (every load, under a second):

| Id | Checks | Severity |
|---|---|---|
| S1 | the file is valid JSON with no duplicate keys | ERROR |
| S2 | only known keys, every required key, right types | ERROR |
| S3 | ids are well formed and unique; `space` and `off` not used | ERROR |
| S4 | every reference resolves: node, material, mechanism, pose, power mode, surroundings, cutout surface, case, schedule, environment | ERROR |
| S5 | physical ranges: mass, heat capacity, conductance, length > 0; absorptance and emittance in 0 to 1; temperatures above -273.15 C; `cold_survival <= min_turn_on < hot_operating`; switch `off_below_c <= on_above_c` | ERROR |
| S6 | `tag` present where required; `why` present on `fixed_optics` and on explicit cutouts | ERROR |
| S7 | the file is not in the canonical format (run `fmt`) | WARN |
| S8 | a conductance above 100 W/K (likely a unit slip) | WARN |
| T1 | a node with no conductor and no surface | ERROR |
| T2 | a diffusion node without mass | ERROR |
| T3 | a diffusion node with no path to `space` or to a boundary | ERROR |
| T4 | a conductor from a node to itself; two conductors with one id | ERROR |
| T5 | two conductors between the same pair of nodes | INFO |
| T6 | nodes without surfaces; nodes joined to the rest by radiation only | INFO |
| M1 | payload mass differs from `totals.mass_kg` by more than 1 percent | WARN |
| M2 | power of a mode differs from `totals.power_w` by more than 1 percent | WARN |
| M3 | on a node that has surfaces: the two largest numbers of a `size_m` match no surface of that node (before cutouts) | WARN |
| G1 | a surface without exactly one plane and two spans, low >= high, or a normal not along the plane axis | ERROR |
| G2 | a cutout outside its surface, not coplanar, or overlapping another cutout | ERROR |
| G3 | two surfaces in one plane with the same normal overlap after cutouts | ERROR |
| G4 | a coordinate beyond 5 m, or an area under 1e-6 m^2 | WARN |
| O1 | table of `fixed_optics` on payload surfaces, with area share | INFO |
| O2 | a surroundings surface without `fixed_optics` | ERROR |
| P1 | counts by tag; list of ASSUMED and OPEN values | INFO |
| P2 | a `src` that names a section of `INPUTS.md` or a file that does not exist | WARN |

Rules that need the ray trace (`check` without `--no-trace`, and `run`):

| Id | Checks | Severity |
|---|---|---|
| G5 | more than 0.1 percent of a surface's rays end on the back of another surface; names both | ERROR |
| G6 | view factors: row sum or reciprocity error above 1e-9 after correction (ERROR); a factor moved by more than 0.01 by the correction (WARN) | ERROR / WARN |
| G7 | clear-sky share from the visibility map differs from the traced `F[i, space]` by more than 0.01 | WARN |

Rules after a solve (`run`, `heatflow`):

| Id | Checks | Severity |
|---|---|---|
| E1 | energy balance of a solution off by more than 0.1 percent of the load | ERROR |
| E2 | a repeating orbit did not converge in `cyclic_max_orbits`; the row is kept and flagged | ERROR |
| E3 | absorbed plus lost to space differs from incident, per band | ERROR |
| E4 | a node with coated surfaces goes below the coating's `min_service_temp_c`: coating, node, lowest temperature, case. Stated as a fact, not as a verdict | INFO |
| E5 | a solved temperature below 3 K or above 1000 K | ERROR |

What the geometry rules catch in practice: a forgotten cutout (G3: "plate_margin_xp and
deck lie in one plane, face the same way and overlap by 0.015 m^2"), a box with a
missing face (G5), a pose in which the assembly passes through a wall (G5), and a plate
resized in `size_m` but not in its surfaces (M3). S8 and E5 are my additions to gemini's
list; they take the next free numbers and move no other id.

## 4.8 The interactive view: `view.html`

One file, self-contained: HTML, CSS, inline SVG and plain JavaScript with the data
embedded. No server, no network, no library. It opens from the file explorer. `check`
writes it, so it exists before anything is solved. Two selectors at the top choose the
variant (surroundings and pose) and the coating.

Four tabs:

1. **Graph.** Each node is a box at its `view_xy` grid place (port side left, imaging
   assembly in the middle, starboard right, plate below, surroundings at the edges,
   space on top). A node without `view_xy` is placed by group, in file order, so the
   layout is the same every time. Conductors are solid lines, width by log of W/K, with
   a symbol on a switch. Radiation links are dashed, width by `g300_w_per_k`, so they
   compare with conductors by eye. A slider hides weak radiation links (default: under
   2 percent of the larger node's total coupling); a click on a node shows all of its
   links. Badges mark nodes with power, with limits and with a `fixed_optics` surface.
2. **Geometry.** Three flat views (x-y, x-z, y-z) and one isometric view of all
   rectangles of the chosen variant, coloured by node, cutouts shown, `fixed_optics`
   hatched. Pointing at a rectangle marks it in all four views and marks its node in the
   Graph tab. This is where a wrong coordinate shows.
3. **Tables.** Sortable tables of nodes, conductors, surfaces (with `sees`) and
   radiation links, from the resolved graph.
4. **Validation.** The findings, starting with the `fixed_optics` table and the
   ASSUMED and OPEN list.

A click on a node, conductor, link or surface opens a side panel with every input
behind it: mass items, parts, tags, sources, notes, surfaces and what they see.

Conveniences, built last and the first to go if the template grows past about 600
lines: drag a node, pan and zoom, "Reset layout", "Download SVG".

**Heat-flow mode.** `heatflow/<case>__<point>.html` is the same page with one more data
block (4.9, chart (d)).

## 4.9 Charts

Charts (a) to (c) are PNG files at 180 dpi from `matplotlib.figure.Figure` (no
`pyplot`). They are drawn from the CSV tables on disk, not from memory, so a chart can
always be traced to its numbers. Plain axes, deg C, no pass or fail colouring and no
verdict text. Titles are the case title and the point.

Coating colours, the same everywhere: `az93` blue `#0072b2`, `st10` orange `#e69f00`,
`st5` green `#009e73` (gemini: sky blue `#56b4e9`; dispute 2).

Limit lines, the same everywhere, drawn only for limits the node has: `hot_operating`
solid red, `cold_survival` solid blue, `min_turn_on` dashed blue, guideline -46 / 55 C
dotted grey.

| Chart | Files | Content |
|---|---|---|
| (a) Temperature against time | `charts/time_<case>__<point>.png`: one per `time_charts` entry and one per transient case; 7 with the baseline study | a 4 x 4 grid, one panel per payload node in file order (14 x 10 in). x: minutes from orbit noon for one orbit, or hours for a transient. One curve per coating. Limit lines. Eclipse as a grey band, imaging as a bar on top |
| (b) Orbit minimum and maximum against the swept quantity | `charts/sweep_<case>.png` for `a_hot`, `a_cold`, `d_unpowered`, `c_off`, `c_off_tray`; `charts/sweep_b_duty__beta<B>.png` for the three betas; 8 files | the same grid. x: beta in deg, or duty 0 to 1.0 with a dotted vertical line at the sunlit-arc ceiling. Per coating: solid = orbit maximum, dashed = orbit minimum (for a survey: maximum of the warmest attitude and minimum of the coldest). Limit lines |
| (c) Coating comparison bars | `charts/bars_on_facility.png`, `bars_off_facility.png`, `bars_unpowered_all.png` | x: the nodes that have at least one limit (8 in the baseline). Upper panel: highest maximum over the hot cases of the group. Lower panel: lowest minimum over the cold cases. Three bars per node, the value printed at the bar end, the limit as a black tick. A group without hot cases has no upper panel |
| (d) Heat-flow map | `heatflow/<case>__<point>.html` and `tables/flows_<case>__<point>.csv`; 3 in every run, any other point by command | the view page in heat-flow mode: nodes coloured by orbit-mean temperature and labelled with mean, minimum and maximum, internal power and absorbed environmental power; every conductor and radiation link with an arrow, watts, and width by watts; coating selectable. The Tables tab holds every flow (orbit mean, minimum, maximum) and the absorbed Sun, albedo and Earth infrared per surface |

The heat-flow table closes: for every node, power in plus environment in equals the sum
of flows out, within rule E1.

## 4.10 Outputs, caching and run time

```
runs/<graph name>/
  run.json                                  hashes of both inputs, options, timings, cache use, convergence
  input/graph.json, input/study.json        exact copies of what was run
  validation.md, validation.json
  view.html
  resolved/<surroundings>__<pose>.json
  resolved/<surroundings>__<pose>.view_factors.csv
  tables/<case>.csv                         one row per coating, sweep point and node
  tables/<case>__<point>_history.csv        time series behind each time chart
  tables/flows_<case>__<point>.csv          watts behind each heat-flow map
  tables/summary.csv                        worst maximum and worst minimum per case, coating and node
  charts/*.png
  heatflow/*.html
cache/geometry_<key>.npz                    view factors and visibility map of one variant
```

Columns of `tables/<case>.csv`: `case, coating, beta_deg, duty, duty_effective, attitude,
solve, node, t_min_c, t_max_c, t_mean_c, margin_hot_k, margin_cold_k, margin_turn_on_k,
q_power_w, q_env_w, converged`. Columns of `tables/summary.csv`: `case, coating, node,
worst_max_c, at_max, worst_min_c, at_min, hot_operating_c, cold_survival_c,
min_turn_on_c, margin_hot_k, margin_cold_k`.

Rules:

- **One folder per graph, no time stamp.** A run replaces the folder as a whole: it
  writes `runs/<name>.tmp/`, moves the old folder to `runs/<name>.old/`, renames, then
  deletes the old one. If a file is open in another program, the message names it and
  the old results stay. `--out DIR` writes elsewhere (to keep a run).
- **`runs/` and `cache/` are not in git.** A graph file plus `study.json` plus the code
  reproduce a run exactly: the ray seed is fixed and no result depends on the number of
  workers.
- **Cache.** The key is a hash of the patch coordinates after cutouts and pose (rounded
  to 1e-9 m), the ray count, the seed, the visibility settings and a version number of
  the trace code. A change of mass, conductor, power, limit or coating reuses the cache.
  A change of any rectangle retraces the variants that contain it. Deleting `cache/` is
  always safe.
- **`--quick`** (20,000 rays, 5 betas, 5 duties) writes to `runs/<name>.quick/` and
  marks every chart title "quick", so it is never taken for the full result.

Run time for the full study (three coatings, nine cases), from measured pieces: ray
trace 20 to 30 s per variant, visibility map 7 to 11 s per variant, Sun and Earth load
0.11 s per attitude and beta (266 of them), repeating orbit 0.34 s (about 230 of them),
720 steady solutions and 9 transients.

| Work | One worker | Eight workers |
|---|---|---|
| `check --no-trace` | under 1 s | under 1 s |
| `check`, geometry in cache | about 1 s | about 1 s |
| `check`, new geometry (4 variants) | 2 to 3 min | 30 to 45 s |
| `run`, geometry in cache | 2 to 2.5 min | 30 to 45 s |
| `run` after a geometry edit | 4 to 5.5 min | 1 to 1.5 min |
| `run --quick` | 20 to 30 s | about 10 s |

Gemini gives 28 s and 58 s for the two `run` rows on eight workers. The difference is
its faster trace (20 s, 56 patches) against mine (30 s, up to 82 patches in my
prototype); both are estimates until the real code is timed. The default number of
workers is the number of processor cores less one, at most 8.

## 4.11 Command line

Run from the repository root. Five commands:

```
uv run python thermal_coating_study/thermal.py check    graphs/<name>.json [--no-trace]
uv run python thermal_coating_study/thermal.py run      graphs/<name>.json [--case ID ...] [--coating ID ...] [--quick] [--workers N]
uv run python thermal_coating_study/thermal.py diff     graphs/<a>.json graphs/<b>.json
uv run python thermal_coating_study/thermal.py heatflow graphs/<name>.json --case ID --beta DEG [--duty D] [--attitude N] --coating ID
uv run python thermal_coating_study/thermal.py fmt      graphs/<name>.json [--check]
```

| Command | Does | Writes |
|---|---|---|
| `check` | load, validate, trace (or use the cache), resolve | `validation.*`, `resolved/`, `view.html` |
| `run` | `check`, then all cases (or the ones named), tables, charts, the heat-flow maps listed in the study | the whole run folder |
| `diff` | compares two graph files, their resolved graphs, and their `summary.csv` if both were run | text to the screen |
| `heatflow` | solves one point and writes its heat-flow map and flow table (under a second with geometry in cache) | adds two files to the run folder |
| `fmt` | rewrites a graph or study file in the canonical format; `--check` only reports | the file |

All commands take `--study PATH` (default `study.json`) and `--out DIR` (default
`runs/<name>`). Graph paths are relative to `thermal_coating_study/`. Exit code 0: no
error. 1: a validation ERROR or a failed solve. 2: wrong usage.

Left out on purpose: a separate `plot` command (a run is short enough to repeat), a
`new` command (copying a file is one shell command), any option that changes physics
(physics is in the two files).

## 4.12 How an agent edits a payload, and how you review it

Rules for the agent (also in `graphs/README.md`):

1. Do not edit `graphs/baseline.json` or `study.json`. Copy the parent graph to
   `graphs/<new name>.json` and set `name` and `description`.
2. Change the physical input, not a derived number: the `size_m` of a plate, the
   material, a part of a conductor, a span of a surface.
3. Give every new or changed value a `tag`, and a `src` or a `note`. A value the agent
   chose itself is `ASSUMED`.
4. A new radiating face needs three things: the surface; a cutout in any surface whose
   plane it lies in; and, if it is new metal, a mass item.
5. Do not edit `surroundings`, except to add or change a cutout.
6. Add `fixed_optics` only when the owner said so.
7. Run `fmt`, then `check`. Correct every ERROR. Report every WARN; do not make a
   warning go away by changing `totals` or a tag without saying so.
8. Run `run`. Hand over the four items below.

Example. "Add two exposed plate margins of 0.10 x 0.15 m beside the kickplates and use
a 0.5 W/K camera strap." The whole edit of `graphs/plate03_strap05.json`:

```diff
-  "name": "baseline",
+  "name": "plate03_strap05",
 ...
        {"what": "quarter of fasteners and harness (0.30 kg)", "material": "fasteners", "mass_kg": 0.075, "tag": "ASSUMED"},
+       {"what": "plate margin +x", "material": "al6061", "size_m": [0.100, 0.150, 0.00625], "tag": "ASSUMED", "note": "thickness assumed"},
+       {"what": "plate margin -x", "material": "al6061", "size_m": [0.100, 0.150, 0.00625], "tag": "ASSUMED", "note": "thickness assumed"}
 ...
        {"id": "plate_floor", "normal": "+z", "x_m": [-0.0875, 0.1], "y_m": [-0.0625, 0.0625], "z_m": 0.0, "tag": "GIVEN"},
+       {"id": "plate_margin_xp", "normal": "+z", "x_m": [0.1, 0.2],   "y_m": [-0.075, 0.075], "z_m": 0.0, "tag": "ASSUMED"},
+       {"id": "plate_margin_xm", "normal": "+z", "x_m": [-0.2, -0.1], "y_m": [-0.075, 0.075], "z_m": 0.0, "tag": "ASSUMED"}
 ...
-       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.20, "tag": "GIVEN", "src": "INPUTS 4"},
+       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.50, "tag": "ASSUMED", "note": "larger strap, trial value"},
 ...
   in the cutouts of deck and of tray_top:
        {"x_m": [-0.1, 0.1], "y_m": [-0.075, 0.075], "why": "payload footprint"},
+       {"surface": "plate_margin_xp"},
+       {"surface": "plate_margin_xm"}
```

What the tool then reports without being told anything else (`thermal.py diff
graphs/baseline.json graphs/plate03_strap05.json`; the `sees` numbers are from my
round-2 trace of this configuration, 42 surfaces, zero back-side hits):

```
INPUT
  nodes.plate.mass            + plate margin +x, + plate margin -x (ASSUMED)
  nodes.plate.surfaces        + plate_margin_xp, + plate_margin_xm
  conductors.strap_camera     part 1: g_w_per_k 0.20 -> 0.50, GIVEN -> ASSUMED
  on_facility deck.cutouts    + plate_margin_xp, + plate_margin_xm
  off_facility_tray tray_top.cutouts   + plate_margin_xp, + plate_margin_xm
DERIVED
  payload mass_kg             6.100 -> 6.606      (M1 WARN: totals say 6.1)
  plate c_j_per_k             563.6 -> 1017.2
  strap_camera g_w_per_k      0.1600 -> 0.3077
  radiating area m2           0.2561 -> 0.2861
  on_facility__operating, sees:
    plate_margin_xm           space 0.69, backstop_outer 0.22, station_wall 0.05
    backstop_outer            deck 0.233 -> 0.056, plate_margin_xm 0 -> 0.178
    cover_outer               deck 0.207 -> 0.066, plate_margin_xp 0 -> 0.143
  radiation links moved by more than 2 percent: (list)
SOLVED
  per case, coating and node: change of worst maximum and worst minimum, K
```

If the agent forgets the two cutout lines, rule G3 stops the run and names
`plate_margin_xp` and `deck`. The mass warning M1 is right and is yours to settle: the
margins add 0.51 kg to a payload stated as 6.1 kg.

What the agent hands over, and the order in which to look (about five minutes):

1. The text diff of the two graph files: a few lines, one per changed record.
2. `validation.md`: first the `fixed_optics` table and the ASSUMED list, then warnings.
3. The output of `thermal.py diff`: what the edit did to masses, conductances, areas,
   views and temperatures.
4. `runs/<name>/view.html` (Geometry tab: are the rectangles where you expect; Graph
   tab: the wiring), then `charts/bars_*.png`, then the sweep and time charts, then a
   heat-flow map if a number surprises you.

## 4.13 Tests

Kept as they are: `tests/test_env.py`, `test_radiation.py`, `test_network.py`,
`test_solve.py`, and the part of `test_review_m1.py` that tests only the kept core. They
must pass unchanged after the core is extended; that is the proof that the extensions
changed nothing for existing callers.

Deleted with their modules (migration step 5): `test_boundaries.py`, `test_finishes.py`,
`test_payload.py`, `test_plots.py`, `test_studies.py`, `test_review_m2.py` and the rest
of `test_review_m1.py`.

New, fast (2,000 rays, one worker, the new tests together under 15 s):

| File | Checks |
|---|---|
| `test_graph_model.py` | the three mass forms, bars and series parts against hand values; a strict-loader error for each kind of bad key |
| `test_graph_fmt.py` | formatting twice gives the same bytes; one record per line; numbers unchanged |
| `test_graph_validate.py` | one small broken graph per rule S, T, M, O, P: the rule fires, and only it; `baseline.json` has no ERROR and no WARN |
| `test_graph_resolve.py` | resolved JSON of a small graph against a stored file; same bytes on a second run |
| `test_graph_diff.py` | the example of 4.12 gives the expected lines |
| `test_geometry_rects.py` | area kept through cutouts; both cutout forms; pose rotation of a known rectangle; rules G1 to G4 |
| `test_geometry_trace.py` | parallel and perpendicular plates against the closed forms in `radiation.py`; closed box: nothing to space; open box: back-hit error G5; reciprocity with `space`; one surface edited, other surfaces' raw counts unchanged; visibility of a plate under a roof; cache used on the second call |
| `test_cases_envload.py` | a convex box alone: absorbed = absorptance x area x today's `face_fluxes`, exactly; rule E3 closes; no direct Sun on a face behind a wall |
| `test_cases_runners.py` | a two-node network with a known answer through all three case kinds; margin picking; clipped duty |
| `test_report.py` | the expected chart files exist with the expected panel count; `view.html` has no outside link |
| `test_cli.py` | `run --quick` on a small graph from start to end; exit codes |

Slow, marked `slow` (about 2 min): `test_golden_baseline.py` (4.14).

## 4.14 Regression and migration

### What is compared, and what must hold

The comparison is the present model against the new one on the same payload with the
same optical properties. Two data files are made **once, from the present code, before
any of it changes**:

- `migration/export_legacy.py` writes `tests/data/legacy_reference.json`: heat
  capacities, conductances, power and limits; the radiation links of the payload alone;
  and, at the anchor points, the present model's links, load histories and node
  temperatures.
- `tests/data/legacy_baseline.json` is `baseline.json` with `fixed_optics` 0.70 / 0.855
  on the surfaces the present model keeps black anodized (cavity, assembly, Jetson,
  motor), so both models use the same optics.

| Gate | What is compared | Must hold | Measured so far |
|---|---|---|---|
| R1 | heat capacity, conductance, power, limits of every node and conductor | heat capacity within 1e-5 relative, conductance within 1e-9, the rest equal | 1e-6; identical |
| R1b | the new case layer (schedule, network assembly, solve, summary) **given the present model's links and loads**, at four anchors: hot beta 0 and +75, cold beta -45, payload alone beta 0 | every node minimum and maximum within 0.01 K | needs the new code |
| R2 | radiation links of the payload alone, surfaces grouped as the present model groups them | each link within 1 percent or 3e-5 m^2 | worst 0.9 percent (2.6e-5 m^2); sums 0.170164 against 0.170166 m^2 |
| R3 | no Sun and no Earth, steady, at orbit-mean and at full power | every node within 0.5 K | 0.35 K and 0.40 K |
| R4 | payload alone in orbit: hot, +XVV, 50 percent duty, beta 0 and +/-75 | faces that nothing blocks: absorbed power within 1e-6 relative. Total absorbed within 5 percent. Every node within 4 K | identical; 4.0 and 1.6 percent; 1.1 K (beta 0) and 2.8 K (beta +75) |
| R5 | on-facility: hot beta 0 and +75, cold beta 0 | no number. A report, `migration/regression_report.md`, signed by you | largest node shift 6.0 K and 9.2 K |
| R5b | as R5, the present model given the traced deck and wall fractions | reported in the same document; trip-wire 3 K at beta 0 | 2.2 K (beta 0), 5.9 K (beta +75) |

How to read this:

- R1 and R1b are exact. They prove that data, schedules, assembly and solver use are the
  same. R1b is my addition; it is the only end-to-end check that can be exact.
- R2 and R3 are tight. They prove the unified ray trace gives the same radiation network
  as the present one when surroundings and Sun are absent.
- R4 and R5b are **trip-wires, not proofs of equality.** The two models differ there for
  a physical reason (where the beam through the aperture lands; direct Sun no longer
  scaled by a space share), so the bound is set a little above what was measured: a bug
  would show as a jump past it. Gemini's round 2 still has "2 K" for both, taken from my
  round 1 before I measured; with 2 K the gates fail on a correct implementation
  (2.8 K and 5.9 K at beta +75).
- R5 has no pass number, because the new model is meant to differ there. The report
  holds, for every node and the three cases: present model, present model with traced
  fractions, new model, and the shift split into its named causes. This is the table of
  Q1 in full. You sign it or you reject the method.

The prototype behind the "measured" column is throwaway code. The real implementation
must reproduce those numbers within a few tenths of a kelvin; if it does not, that is a
finding to explain in the report, not to hide.

### Steps

| Step | Built | Gate | What you can look at |
|---|---|---|---|
| 0 | `migration/export_legacy.py`; the two data files | present tests pass | nothing new |
| 1 | `graph/model.py`, `fmt.py`, `validate.py`; `cases/study.py`; `graphs/baseline.json`; `study.json` | R1 | `validation.md` |
| 2 | extensions of `radiation.py` and `env.py`; `geometry/`; `graph/resolve.py`; `report/html_view.py` and the template | R2; kept physics tests pass unchanged | `view.html`, the resolved graphs |
| 3 | `cases/envload.py`, `runners.py`, `results.py`; `report/tables.py` | R1b, R3, R4 | tables |
| 4 | `report/charts.py`; heat-flow mode; `graph/diff.py`; `thermal.py` complete | R5 and R5b written into the report | a full run, and `migration/regression_report.md` |
| 5, after your signature | `tests/test_golden_baseline.py` frozen; old modules and their tests deleted; `types.py` trimmed; old outputs archived; `INPUTS.md` and `README.md` updated | all tests, `ruff`, `mypy --strict` on the folder | the final tree |

Until step 5 no present file is deleted or changed, except that `radiation.py` and
`env.py` gain optional arguments with the present behaviour as the default. The old
study can be run at any time up to step 5. The work happens in place, on a branch.

`tests/test_golden_baseline.py` after step 5 imports no deleted code. It checks R1 to R4
against the stored `legacy_reference.json`, and the signed on-facility numbers of the
new model (stored in `tests/data/golden_baseline.json`, tolerance 0.05 K), so a later
change of code that moves a result is caught.

## 4.15 The old documents

| Item | What happens | Why |
|---|---|---|
| `INPUTS.md` | kept. Section 8A.1 updated to the three coatings with one 6-month value each. A short index added: which graph or study field carries each value | it is the record of what was given and researched; every `src` in the graph points into it and rule P2 checks that |
| `research/` | untouched | sources and scoping notes |
| `RESULTS.md`, `results/`, `core_breakdown.html` | moved to `archive/2026-11_v1_study/` | the record of the first study, kept apart from new `runs/` |
| `migration/regression_report.md` | moved to the same archive folder after signature; `migration/export_legacy.py` deleted | the record of why the numbers changed |
| `README.md` | rewritten: the two input files, the five commands, the review loop | |
| `graphs/README.md` | new: schema and agent rules on one page | what an agent reads before an edit |
| `.gitignore` | lists `runs/` and `cache/`; the line for the old history file goes | |
| `council/` | kept as the design record | |

No new report in the style of `RESULTS.md` is written by the tool. The outputs are
tables, charts and views; conclusions are yours.

## 4.16 Left out on purpose

- Low / nominal / high bands, design corners, beginning-of-life values. One value each.
- Any coating other than the three; any table of finishes per surface.
- Design search, sensitivity charts, contour maps, decision matrices, verdict text.
- Shapes other than axis-aligned rectangles; pose angles that are not multiples of
  90 deg; specular reflection; automatic detection of contacts or cutouts.
- More than one imaging window per orbit; beta-step transients; a warm off-facility
  side; random off-facility attitudes.
- Listing of all steady states of a switched network (the solver's own switch logic is
  kept).
- A web server, a JavaScript library or build step, a database, a time-stamped run
  history. To keep a run, use `--out` or copy the folder.
- A separate site file. The surroundings are in the graph file.
- Temperature-dependent material properties and contact conductance models: a
  conductance is a number or a bar.

Not verified by me, and marked so above: gemini's measured visibility error (0.35 W) and
iteration count; every run time (pieces measured, totals estimated); every temperature
of the new model (prototype, old optical properties, not yet the three coatings).

## 4.17 Names from earlier rounds

For anyone reading the round-1 and round-2 files beside this one:

| Earlier name (file) | Final name |
|---|---|
| `x`, `y`, `z` (fable rounds 1 and 2) | `x_m`, `y_m`, `z_m` |
| `masked_by` (fable round 2) | `cutouts` with `{"surface": "<id>"}` |
| `mount_footprint` (fable round 2) | explicit-rectangle cutout on `deck` and `tray_top` |
| `optical_override`, `reason` (fable round 2) | `fixed_optics`, `why` |
| `poses` map (fable round 2) | `mechanisms` and `mechanism` on the node |
| top-level `power` table (fable round 2) | `power_w` on the node |
| `mount` block in the study (fable round 2) | a conductor with id `mount` in each `surroundings` entry |
| surroundings in `study.json` (fable round 2) | `surroundings` in the graph file |
| `silver_teflon_10mil`, `silver_teflon_5mil`, `min_temp_c` (fable round 2) | `st10`, `st5`, `min_service_temp_c` |
| `tcs-graph/2`, `tcs-study/2` (fable round 2) | `tcs-graph/1`, `tcs-study/1` |
| `exposure`, `openings` (gemini round 1) | gone: found by the ray trace |
| `.cache/`, `plot` command (fable round 2) | `cache/`; no `plot` command |
