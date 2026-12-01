# Round 3 (gemini seat, by proxy): points agreed, points in dispute, final design

**0. This file was written by a Fable 5.2 proxy advocating gemini's design, because gemini
could not run round 3 (its provider ran out of quota); it is not gemini's own text, and it is
not the round-3 file of the `fable` seat, which I did not read.**

Sibling files:

- `r3_gemini_proxy_baseline_graph.json` -- the present payload in the final schema (267 lines;
  to be installed as `graphs/baseline.json`). Checked against the present code: 16 nodes,
  6.100000 kg, 4834.74 J/K (worst node 1e-6 relative), all 20 conductors equal to
  `tcs/payload.py` at the nominal corner (0.0 relative), power 50.00 / 11.11 / 27.78 W, the
  13 outer face areas equal to the present model, every `masked_by` rectangle coplanar with
  and inside its parent, stowed pose inside the cavity.
- `r3_gemini_proxy_study.json` -- the shared study file (67 lines; to be installed as
  `study.json`).

What I did before writing: read the brief, both gemini rounds, `r2_fable.md` and its two
files, and the code under `tcs/`; ran seven short experiments with throwaway scripts outside
the repository (section 2.1). Nothing in the repository was changed except the three
`r3_gemini_proxy*` files.

The two seats crossed over in round 2: gemini took fable's round-1 forms (`mechanisms`,
surroundings inside the graph, `fixed_optics`, `cutouts`) and fable took gemini's round-1
forms (`poses`, surroundings outside the graph, `optical_override`, `masked_by`). Where that
happened I went back to gemini's round-1 form, because it was the simpler one and because
fable's round 2 already uses it. That removes most of the apparent disagreement.

---

## 1. Agreed

- **Two inputs.** `graphs/<name>.json` is one payload configuration (hardware only).
  `study.json` is shared by every configuration: coatings, orbit, hot and cold environment,
  surroundings per mission phase, schedules, cases, numerical settings. No size, connection
  or part name is in Python.
- **One geometry, one ray trace per variant** (payload + one surroundings + one pose). Every
  radiating face is a one-sided axis-aligned rectangle. A ray that hits nothing went to
  space. There is no `exposure` label and there are no `openings`. A first hit on the back of
  a rectangle is the geometry error check.
- **Sun and Earth loads from the same geometry** through a visibility map (2000 directions,
  6 x 6 points per patch). `env.face_fluxes` gets two optional visibility arrays and is
  bit-for-bit today's function without them. Reflections are spread with Gebhart factors per
  band.
- **Surface form:** one plane coordinate and two `[low, high]` spans; `masked_by` names the
  coplanar surfaces that sit inside a face; the graph's `mount.footprint` is the hole in the
  deck and the tray.
- **`poses`:** surfaces are written in the operating pose; `stowed` is a rotation of group
  `imaging`.
- **Mass items** (`mass_kg`, or `size_m` for a solid plate) with a material; **conductors as
  `parts` in series** (a conductance, or a bar, with `count`); optional `switch`, none in
  the baseline; a top-level **`power`** table; optional `limits_c` without nulls.
- **Coating exception:** `optical_override` with a required `reason`; none on the payload in
  the baseline; required on every surface of the surroundings.
- **Coatings** live in `study.json` with ids `az93`, `silver_teflon_10mil`,
  `silver_teflon_5mil`; one absorptance and one emittance each; `min_temp_c` for the tape.
- **Cases:** three kinds (`cyclic_sweep`, `attitude_survey`, `transient`), nine entries;
  "governing" points are picked by margin (`min_hot_margin`, `min_cold_margin`), so no node
  name is in the study file or the code. Numerical settings stay at the present values
  (30 s steps, 0.02 K).
- **Resolved graph:** one deterministic JSON per variant with `sees` per surface, radiation
  links also as W/K at 300 K, and reference Sun and Earth loads per surface; plus the full
  view-factor matrix as CSV.
- **Validation:** rule families S, T, M, G, O, P (before a solve) and E (after), each
  finding with an id, a severity and the object it is about.
- **Viewer:** one self-contained HTML file, four tabs (graph, geometry, tables, validation),
  authored `view_xy` positions, no force layout; the heat-flow map is the same template with
  one more data block.
- **Charts:** the four kinds of the brief; panels for the nodes that have a limit, with
  `--all-nodes`; drawn from the tables on disk; two-panel coating bars; no verdict text.
- **Outputs:** `runs/<graph name>/`, replaced as a whole; `.cache/geometry_<key>.npz`; a
  process pool (`--workers`).
- **Command line:** `check`, `run`, `plot`, `heatflow`, `diff`, `fmt`.
- **Regression gates R1 to R4** (data, case layer, radiation links, unobstructed loads);
  the same seven files deleted; `RESULTS.md`, `results/` and `core_breakdown.html`
  archived; `INPUTS.md` and `research/` kept.

## 2. Still in dispute

| # | Point | Position of this seat | Reason |
|---|---|---|---|
| D1 | Gate for the method change (fable's R5: "no pass number; the owner signs the table") | Keep the table, and add a pass number on what the table does not explain: the present model, corrected for the named effects, must land within 1.0 K (beta 0) and 2.5 K (beta +75 and -75) of the new model on every node that has a limit | A table with no number cannot fail, so a wiring error of 1 to 2 K would be signed off as "method change". The bridge is feasible: my prototype lands within 0.1 K at beta 0 and 0.9 to 1.7 K at beta +75 of the values fable reported (2.1) |
| D2 | Size of the "starboard blocked" stand-in wall | Size it to the share the present model gives the station: 0.667 of the hemisphere of the +y face (wall 0.23 x 0.15 m at the deck edge). Fable's round-2 wall gives 0.752 | The wall is an ASSUMED stand-in either way. Re-sizing it during the migration adds about 1.0 K to the hot case that is neither derived nor asked for (2.1, rows 2 and 3). With the present share kept, every kelvin that moves is a derived effect |
| D3 | Duty sweep range in `b_duty` | 0.0 to 1.0. Fable's study file stops at 0.7 | At beta +75 and -75 there is no eclipse, so the window is not clipped and 80 to 100 percent duty are real operating points. At beta 0 the points above the sunlit arc are clipped; they are solved once and reported with `duty_actual` |
| D4 | Span keys | `x_m`, `y_m`, `z_m`. Fable writes `x`, `y`, `z` | Both designs state the rule "the unit is in the key". Six characters per surface is a low price for keeping the rule without an exception (minor) |
| D5 | Default `bars` entries | One chart per mission phase: `on_facility`, `installed_unpowered`, `off_facility`. Fable has one `unpowered` chart over three cases | One bar that is the lowest of "installed", "alone in space" and "on the tray" does not say which phase it belongs to. This is data in `study.json`, not code (minor) |

Additions from this seat that fable has not seen (I expect no dispute):

- **Rule S9: `name` in a graph file equals the file stem.** The run folder is named after
  `name`; a copied file whose `name` was not changed would silently replace the parent's run.
- **`incident_clear` next to `incident` in the reference loads of the resolved graph**: the
  load the same face would get with a full view (today's `face_fluxes`). The owner then
  reads the shading of every face directly, as the ratio of the two. Rule G8: `incident`
  above `incident_clear` is an ERROR.
- **A quick or partial run never replaces a full run:** `run --quick` and `run --only`
  write to `runs/<name>__quick/`.
- **Windows:** the run folder is swapped with a move-aside (`<name>.tmp`, `<name>.old`); a
  locked file (a CSV open in Excel) stops the swap with a message that names it and leaves
  the old folder intact.

### 2.1 The "hotter on-facility" finding: checked, and my position

Fable reported that the geometry-derived model runs hotter on-facility than the present
model (hot, 50 percent duty, beta +75: visible camera maximum 62.6 -> 68.6 C, Jetson
70.2 -> 77.0 C; agreement within 1.1 to 2.8 K with no surroundings), and attributed about
half to the deck and wall view and the rest to direct sunlight that the present model scales
down or spreads diffusely.

**What I checked.** I did not rebuild fable's unified model. I took the present model and
corrected it one named effect at a time (a "bridge"), and checked the geometry numbers with
a separate Monte Carlo script that does not use the `tcs` ray caster.

| # | Check | Result |
|---|---|---|
| 1 | Present model, hot, 50 percent duty, nominal, AGED | Visible camera / Jetson maximum 58.55 / 56.65 C at beta 0 and 62.58 / 70.19 C at beta +75. Equal to fable's starting values |
| 2 | What the outer faces see (own Monte Carlo, 1e6 to 2e6 rays) | `stbd_outer`: fable's wall 0.752, deck 0.136, space 0.112 (fable: 0.752 / 0.135 / 0.113). `backstop_outer` -> deck 0.233; `cover_outer` -> deck 0.208; port face -> deck 0.126 for the full face. The present strip formula gives 0.110 (+/-y) and 0.187 (+/-x). Fable's trace is right; the strip formula is a lower bound, as its docstring says |
| 3 | Gemini's round-1 `plate_exposed` example | Closed form in `radiation.py`: `stbd_outer` sees the plate at 0.239 and the plate sees it at 0.179. Fable's 0.24 / 0.18 is right; an `exposure: exterior` label would have hidden it |
| 4 | Code reading | `boundaries.build_case` does `absorbed = area * sp * (a * (sol + alb) + e * ir)`: direct Sun, albedo and Earth infrared on an outer face are all multiplied by the space share `sp` of its hemisphere, whatever the direction of the source |
| 5 | Geometry of that scaling | The deck is on the zenith side of the payload (the payload hangs toward nadir), so it cannot hide the Earth from a side face. At beta +75 the Sun is at most 15 deg behind the deck plane; a 0.045 m deck margin shades only the lowest 0.012 m of the port face, and the Jetson face starts at 0.030 m. So the present scaling removes 11 to 19 percent of loads that do arrive |
| 6 | Sun through the openings as a beam (first hit by ray cast, then diffuse reflection) against the present diffuse opening, payload alone | Beta +75: +2.08 W on the starboard kickplate, -0.17 W on the visible lens barrel, worst node -2.9 K (visible lens front). Beta 0: worst node -1.6 K. Fable reported +2.1 W, -0.2 W, 2.8 K and 1.1 K. Confirmed |
| 7 | The bridge, on-facility | Table below |

Visible camera / Jetson orbit maximum, deg C (present network; each row adds one change):

| Row | Model | Beta 0 | Beta +75 |
|---|---|---|---|
| 1 | Present model | 58.55 / 56.65 | 62.58 / 70.19 |
| 2 | + deck fractions as traced (wall share kept at 0.667) | 59.44 / 57.74 | 63.18 / 70.68 |
| 3 | + wall share raised to 0.752 (fable's stand-in) | 60.49 / 58.86 | 64.20 / 71.72 |
| 4 | + direct Sun on the port faces not scaled by the deck fraction | 60.49 / 58.86 | 65.68 / 74.41 |
| 5 | + Sun through the openings as a beam, not scaled | 60.69 / 58.47 | 65.79 / 74.94 |
| 6 | + Earth infrared and albedo on the -y, +x, -x faces and the +x opening not scaled by the deck fraction | 62.01 / 59.94 | 66.86 / 76.10 |
| - | Fable's unified model (as reported) | 62.0 / 60.0 | 68.6 / 77.0 |
| - | Rows 2, 4, 5, 6 without row 3 (the wall this seat recommends) | 60.97 / 58.83 | 65.87 / 75.11 |

**Verdict on the measurement.** Verified. An independent route reproduces fable's unified
result to 0.1 K at beta 0 and to 0.9 K (Jetson) and 1.7 K (visible camera) at beta +75. The
part I could not reproduce at beta +75 is what a per-direction bridge cannot carry (the wall
seen through the aperture, partial shading of the +/-x faces). My row 3 is 0.5 to 1.1 K below
fable's "present model with traced fractions" (61.3 / 59.4 and 65.3 / 72.7 C), for the same
reason: I could feed the present model one fraction per direction only.

**Verdict on the attribution.** Right in direction, incomplete in two places.

- "About half is the deck and wall view": rows 2 and 3 are 1.5 to 2.2 K of 3.3 to 6.9 K,
  about 60 percent at beta 0 and about 25 percent at beta +75. More important, **half of
  that step is not derived.** Row 2 (the deck as a rectangle, +0.5 to +1.1 K) follows from
  the geometry. Row 3 (+1.0 to +1.1 K) is the stand-in wall being drawn larger than the
  share the present model assumes.
- "The rest is direct sunlight": at beta +75 yes (row 4: +1.5 K camera, +2.7 K Jetson). But
  a third effect is missing from fable's list: **Earth infrared and albedo on the side
  faces** (row 6: +1.1 to +1.5 K at both betas). At beta 0 it is the largest single term.
- The beam (row 5) matters little for these two nodes on-facility (within 0.5 K either
  way). It moves the visible lens front by -2.5 K at beta +75.

**Weighing the two approaches.** Gemini's round 1 kept the analytic per-face loads with an
`exposure` label. The evidence is against that position:

1. Rows 2, 4 and 6 are errors of the present method, not of its inputs, and all three make
   the hot case look cooler than the geometry says (2 to 5 K on the two nodes checked, last
   row of the table). Keeping the method would keep a non-conservative hot case.
2. The edits this tool exists for (plate margins, fins, shades) break the "outer face sees
   only sky" assumption (check 3).
3. Fixed decision 3 says the tool derives the Sun and Earth loads from the geometry.

So this seat **concedes the method** (section 3). What it does not concede is how the change
is gated and what the owner is asked:

- **Regression gate.** R1 to R4 as agreed, R4 widened by one test (R4b: sunlight on shaded
  faces from the visibility map against an exact shadow test per time step). R5 is the
  bridge of the table above, automated in a throwaway script, with the pass numbers of D1.
  Details in 5.15.
- **Owner question.** Not "a new baseline or continuity": decision 3 has settled that, and
  continuity would keep a hot case that is 2 to 5 K too cool. The questions are (a) "do you
  accept the bridge table as the explanation of the new hot baseline" and (b) "what is to
  starboard", because that one assumed rectangle is worth 1 K. Section 4, questions 1 and 2.

## 3. Conceded in round 3

Gemini positions I checked and gave up. The first four were gemini round-1 positions that
round 2 had already dropped; I looked for grounds to reinstate them and found none.

| Gemini position | Round | Given up because |
|---|---|---|
| `exposure` labels, `openings`, analytic per-face Sun and Earth loads | 1 | Measured: the present method under-states the hot case by 2 to 5 K for three geometric reasons (2.1); the label hides a 0.24 view factor in gemini's own example; fixed decision 3 |
| `tcs/boundaries.py` kept with strip formula and blocked fractions | 1 | Follows from the line above; the strip formula is a lower bound (0.110 against 0.126 to 0.143 traced) |
| Time-stamped run folders | 1 | A design change is a new graph name, the outputs are deterministic and a run takes about a minute, so any old run can be made again from git. Folders per time stamp only pile up |
| Coatings in `tcs/coatings.py`; cases in `cases/default_cases.json` | 1 | The single value per coating is still an owner question; it is data. One shared `study.json` |
| "Within 2 K" for the present model given the traced fractions (R5b) | 2 | It fails as measured: after rows 2 and 3 the Jetson is still 4.4 K below the bridge at beta +75. Replaced by the full bridge with pass numbers (D1) |
| Surroundings inside every graph file | 2 | Round 1 had it right: they are not payload hardware. One shared copy keeps all configurations comparable; `mount.footprint` removes the copied cutout coordinates |
| `mechanisms` with `poses_deg`, surfaces written stowed | 2 | `poses` is one map instead of a list plus a field on seven nodes, and the owner thinks in the operating pose |
| Two-form `cutouts` (by surface, by rectangle) | 2 | `masked_by` plus the mount footprint covers every hole in the baseline with one form |
| `fixed_optics` / `why`; ids `st10`, `st5`; `specular`; `min_service_temp_c` | 2 | Back to the round-1 names that fable now uses (`optical_override` / `reason`, long ids). `specular` changes no result; it stays in `note`. `min_temp_c` is fable's name; no reason to differ |
| `power_w` on each node | 2 | The top-level `power` table reads like `INPUTS.md` 5.2 and keeps a tag per row |
| 16 panels (all nodes) per chart | 2 | Round 1 was right: the 8 nodes with a limit by default, `--all-nodes` on request |
| Five commands (no `plot`) | 2 | Charts drawn only from tables make `plot` nearly free, and chart code testable without a solver |
| Drag, pan, zoom and SVG download in the viewer | 1, 2 | Not needed to inspect 16 nodes on a fixed grid; a click already shows every link of a node. Less JavaScript to keep |
| `validation.json` beside `validation.md` | 1, 2 | The exit code and the rule ids in the text are enough for an agent |
| `deck_back` surface; `c_j_per_k` mass item | 2 | The traces close without the back face; the tray is the only user of a direct heat capacity and now lives in `study.json` as `heat_capacity_j_per_k` |
| Sky blue for the 5 mil tape | 1, 2 | Two blues on one chart; fable's green `#009e73` separates better |
| "About 25 s", "16 modules, 3,200 lines" | 1, 2 | The estimates do not survive the full trace of four variants or the docstring rule. I accept fable's figures (about 45 s warm, 1.5 min after a geometry edit, about 5,000 lines) and its module list with two merges (5.2) |
| A range bar from coldest to hottest in the coating chart | 1 | It spans 160 K and hides the 2 to 5 K between coatings |

Machinery in fable's design that I challenged and found worth its place: the visibility map
(it is what makes rows 4 to 6 of the bridge come out right in general); the geometry tab
(numbers in a file need a picture); `fmt` (the standard library cannot write one record per
line); `diff` (it is the owner's change review); `size_m` with rule M3 (the mass of a
resized plate is the likeliest agent slip); rule P2 (a few lines).

## 4. Open questions for the owner

Only those that change the design or the baseline numbers. Each has a default that the tool
is built with if the owner says nothing.

1. **The new hot baseline.** With loads derived from the rectangles the on-facility hot
   temperatures rise by about 2 to 3 K at beta 0 and 3 to 5 K at beta +75 (visible camera
   and Jetson, old optical properties, wall kept at the present share), for the reasons in
   the bridge table of 2.1. Do you accept that table as the explanation, on condition that
   the unexplained remainder passes the numbers of D1? **Default: yes.** The present
   numbers are low for reasons that can each be named.
2. **What is to starboard.** "Starboard blocked" is one black wall at the deck edge
   (0.23 m x 0.15 m, +50 C hot, -50 C cold), sized to the share the present model assumes.
   A larger wall adds about 1 K to the hot case. Can you give rough sizes, distances and a
   temperature of the real structure? **Default: the wall above, tagged ASSUMED.**
3. **Coating exceptions in the baseline.** (A) none: every payload surface takes the swept
   coating. (B) hardware that cannot be coated: the two lens fronts, the underside of the
   Jetson board, the motor housing. (C) B plus a dark interior (cavity walls and imaging
   group). For B and C: which absorptance and emittance? **Default: A**, as the brief says.
4. **The single 6-month value per coating.** Absorptance 0.16 / 0.10 / 0.09 (nominal) or
   0.18 / 0.11 / 0.10 (upper)? **Default: nominal.**
5. **Switched conductors.** Keep the optional `switch` element (none in the baseline; the
   kept core already integrates it; about 40 lines in the loader)? **Default: keep.**
6. **Off-facility scope.** 24 axis-aligned attitudes, cold environment, payload alone and
   on the tray. Keep the tray variant (one more traced geometry)? **Default: keep both.**
7. **Duty sweep.** Duty 0 to 100 percent at beta -75, 0 and +75, one chart per beta?
   **Default: yes.**

---

## 5. The final design from this seat

Complete enough to read alone. Where a name or a field is the same as in `r2_fable.md` it is
kept identical; the differences are D1 to D5 and the four additions of section 2.

### 5.1 The design in one page

1. **Two inputs per run.** `graphs/<name>.json`: nodes, masses, rectangles, conductors,
   power, limits, poses, mount. `study.json`: three coatings, hot and cold environment,
   surroundings of each mission phase, schedules, cases, numerical settings.
2. **One geometry.** Payload and surroundings are rectangles in the body frame. One ray
   trace per variant gives the view factors; a visibility map from the same rectangles gives
   shading of sunlight and the obstructed view of the Earth.
3. **The resolved graph is the hand-off.** Every derived number (heat capacity, conductance,
   area, what a face sees, radiation link, reference load with and without shading) is
   printed there. The owner checks it, the viewer draws it, the solver runs it, `diff`
   compares two of them.
4. **Plain outputs.** Tables, four kinds of chart, a heat-flow map. No scores, no verdicts.
5. **Small and fast.** About 5,300 lines in 28 small modules replace 15,600; a full run
   takes about a minute on 8 workers.

### 5.2 Directory and module layout

```
thermal_coating_study/
  README.md  INPUTS.md  study.json  thermal.py  pytest.ini  .gitignore
  graphs/
    README.md                 schema reference (5.3) and the agent rules (5.13)
    baseline.json             = r3_gemini_proxy_baseline_graph.json
  tcs/
    types.py   env.py   radiation.py   network.py   solve.py        physics core (kept)
    graph/
      schema.py        data classes of the graph file and of a surface                      250
      load.py          JSON to data classes; strict keys; duplicate keys; deg C to K        250
      fmt.py           canonical writer, one record per line                                100
      derive.py        heat capacity from mass items; conductance from parts                100
      validate.py      rules S, T, M, O, P                                                  300
      resolved.py      data classes and JSON of the resolved graph                          200
      resolve.py       graph + surroundings + pose + coatings -> resolved graph             250
      diff.py          differences of graphs, resolved graphs, summaries                    250
    geometry/
      rects.py         spans to patches; mask tiling; pose rotation; merge of surroundings  200
      trace.py         view factors with space; geometry key; npz cache                     220
      visibility.py    direction set, visibility map, direction lookup                      150
      checks.py        rules G                                                              150
    cases/
      study.py         data classes and loader of study.json                                250
      envload.py       resolved graph + orbit + attitude -> absorbed load per node          220
      assemble.py      schedule + loads + coating -> Network and LoadSchedule               270
      cyclic.py        kind cyclic_sweep                                                    150
      survey.py        kind attitude_survey                                                 180
      transient.py     kind transient                                                       150
      results.py       rows, summary, heat flows, energy check, point picking               250
      runner.py        work list, serial or pool, collects rows                             150
    report/
      tables.py        CSV writers and readers                                              150
      style.py         coating colours, limit line styles                                    60
      chart_time.py    chart (a)                                                            180
      chart_sweep.py   chart (b)                                                            180
      chart_bars.py    chart (c)                                                            130
      html_view.py     view.html and heat-flow pages from the template                      200
      view_template.html                                                              (about 550)
      validation_md.py findings to validation.md                                            120
    cli.py             the six commands                                                     250
  tests/               one test file per module; physics tests kept
  research/            unchanged
  archive/2026-11_design_study/   RESULTS.md, results/, core_breakdown.html
  runs/  .cache/       generated, ignored by git
```

This is fable's list with two merges (the cache has one caller, so it lives in `trace.py`;
power against time and environmental load are assembled into one `LoadSchedule`, so
`schedule.py` lives in `assemble.py`). No module is above 300 lines. The line targets
include docstrings, which the project rules make about a third of the text.

| Present file | Lines | Fate |
|---|---|---|
| `tcs/network.py`, `tcs/solve.py` | 569, 585 | keep unchanged |
| `tcs/types.py` | 488 | keep, trim: remove `Level`, `Band`, `Corner`, `FinishState`, `Finish`, `Optical` |
| `tcs/env.py` | 406 | keep, extend (5.5) |
| `tcs/radiation.py` | 490 | keep, extend (5.5) |
| `tcs/finishes.py` | 278 | delete; `coatings` in `study.json` |
| `tcs/payload.py` | 1,424 | delete; its content is `graphs/baseline.json` |
| `tcs/boundaries.py` | 1,396 | delete; surroundings are `study.json` content; `summarize`, `heat_flows`, `energy_check` re-homed in `cases/results.py` without node names |
| `tcs/studies.py` | 3,319 | delete; three case kinds |
| `tcs/duty_cycle.py` | 1,897 | delete; the duty sweep is a `cyclic_sweep` with a `duty` list |
| `tcs/design_search.py` | 1,025 | delete |
| `tcs/plots.py` | 5,051 | delete; three chart modules and one template |
| `run_study.py` | 1,171 | delete; `thermal.py` (ten lines) and `tcs/cli.py` |

Conventions as today: SI, kelvin inside and deg C in files and reports, ASCII, full
annotations under mypy strict, a docstring on every function and class,
`@dataclass(slots=True)`, no `**kwargs`, no dispatch tables (the three case kinds and the
six commands are chosen by `if / elif` on an enum), 100 columns. Everything below `cli.py`
is pure except the cache in `trace.py`, the writers in `report/`, the two loaders and the
pool in `runner.py`.

### 5.3 The graph file

JSON, standard library. `thermal.py fmt` writes the canonical layout: one record (material,
power row, mass item, surface, conductor part) per line, so a text diff shows one line per
changed thing. The full example is `r3_gemini_proxy_baseline_graph.json`.

**Units.** SI, with the unit in every numeric key: `_m`, `_kg`, `_w`, `_w_per_k`,
`_w_per_m_k`, `_j_per_kg_k`, `_j_per_k`, `_kg_per_m3`, `_deg`. Temperatures in the files
are deg C (`_c`); kelvin inside the model. (In the `power` table the key `w` is the unit.)

**Body frame** (as `tcs/types.py`). +x stowed lens direction, +y outward normal of the
starboard kickplate, +z aperture side. z = 0 is the face the payload stands on; x = 0 and
y = 0 are the centre lines of the envelope. On-facility in +XVV the body frame equals LVLH
(+x ram, +y starboard, +z nadir), so the deck is on the zenith side of the payload.

**Names.** Ids match `[a-z][a-z0-9_]*`. Node, surface and conductor ids are unique across
the graph and the surroundings. Reserved: `space`, `mount`, `mount_footprint`, and the power
mode `off` (0 W everywhere). Derived radiation links are named `rad:<a>:<b>`. The graph's
`name` equals the file stem (rule S9).

**Provenance.** `tag` is one of GIVEN, DERIVED, VERIFIED, SNIPPET, ASSUMED, OPEN (as in
`INPUTS.md`), with optional `src` (an `INPUTS.md` section or a `research/` file) and `note`.
A tag is required on every material, mass item, conductor part, switch, surface,
`optical_override`, limit set, power row and boundary temperature. The viewer shows the tag
on a click; the validation report counts them and lists every ASSUMED and OPEN value.

**Top level.**

```json
{
  "schema": "tcs-graph/1",
  "name": "baseline",
  "description": "...",
  "frame": "Body frame, metres. ... Surfaces are written in the operating pose.",
  "totals": {"mass_kg": 6.1, "power_w": {"imaging": 50.0}, "tag": "GIVEN", "src": "INPUTS 3.2, 5.2"},
  "materials": {"al6061": {"cp_j_per_kg_k": 896.0, "k_w_per_m_k": 167.0, "rho_kg_per_m3": 2700.0, "tag": "VERIFIED"}},
  "poses": { ... },
  "power": [ ... ],
  "mount": { ... },
  "nodes": [ ... ],
  "conductors": [ ... ]
}
```

`totals` is not model input; validation compares it with the sums (rules M1, M2).

**Nodes and heat capacity.**

```json
{"id": "kick_stbd", "label": "Starboard kickplate", "group": "structure", "view_xy": [11, 5],
 "mass": [
   {"what": "plate", "material": "al6061", "size_m": [0.2, 0.15, 0.0125], "tag": "GIVEN", "src": "INPUTS 3.2"},
   {"what": "quarter of the strap copper (0.29 kg)", "material": "copper", "mass_kg": 0.0725, "tag": "ASSUMED"},
   {"what": "quarter of fasteners and harness (0.30 kg)", "material": "fasteners", "mass_kg": 0.075, "tag": "ASSUMED"}
 ],
 "surfaces": [ ... ]}
```

- A mass item has a `material` and either `mass_kg` or, for a solid block, `size_m` (mass =
  density x volume). Heat capacity of the node = sum of mass x specific heat. `size_m` is
  for the plates, so that the mass of a resized plate comes from the tool.
- `limits_c` is optional: any of `cold_survival`, `min_turn_on`, `hot_operating`, plus a
  tag. A node without limits has no `limits_c`.
- `group` names a set of nodes (used by `poses` and for the colour in the drawing).
  `view_xy` is the node's cell in the drawing grid; a node without one is drawn in a spare
  row and reported.
- A node without surfaces is allowed (EPS, end fitting, the kickplate under the Jetson).

**Surfaces.** One flat, one-sided, axis-aligned rectangle owned by a node.

```json
{"id": "port_outer",   "normal": "-y", "x_m": [-0.1, 0.1],   "y_m": -0.075, "z_m": [0.0, 0.15],  "masked_by": ["jetson_outer"], "tag": "GIVEN", "src": "INPUTS 3.2"}
{"id": "jetson_outer", "normal": "-y", "x_m": [-0.05, 0.05], "y_m": -0.075, "z_m": [0.03, 0.12], "tag": "GIVEN", "src": "INPUTS 3.2"}
```

- Of `x_m`, `y_m`, `z_m`, one is a number (the plane) and two are `[low, high]` spans.
  `normal` is the emitting side. Faces that meet show the same number, and a plate is
  lengthened by one edit. The resolved graph prints centre, size and area.
- `masked_by` lists surfaces (or `mount_footprint`) that lie in the same plane inside this
  one. Their rectangles are removed and the tool tiles the rest. Move or resize the Jetson
  and the hole follows.
- List every face that radiates, inside or outside. Do not list a face in contact with
  another part. A thin plate with both faces exposed is two surfaces in one plane with
  opposite normals (the lens cover).
- Nothing says whether a face is "inside" or "outside". What it sees is found by the trace
  and printed (`sees`, 5.7).

**Poses.**

```json
"poses": {
  "operating": {"note": "as written: lens fronts face +z"},
  "stowed": {"group": "imaging", "axis": "y", "pivot_m": [0.00625, 0.0, 0.075], "angle_deg": 90.0}
}
```

A pose with a `group` turns every surface of the nodes in that group about the pivot before
the trace. Conductors do not change with pose. A case in `study.json` names its pose.

**Power.**

```json
"power": [
  {"node": "vis_camera",   "w": {"imaging": 5.0}, "tag": "GIVEN", "src": "INPUTS 5.2"},
  {"node": "swir_camera",  "w": {"imaging": 5.0}, "tag": "GIVEN", "src": "INPUTS 5.2"},
  {"node": "motor_stator", "w": {"imaging": 10.0}, "tag": "GIVEN", "src": "INPUTS 5.2 (0 W while holding)"},
  {"node": "jetson",       "w": {"imaging": 25.0, "idle": 10.0, "heater": 25.0}, "tag": "GIVEN", "src": "INPUTS 5.2, 2.2"},
  {"node": "eps",          "w": {"imaging": 5.0, "idle": 1.1111111, "heater": 2.7777778}, "tag": "DERIVED", "note": "1/9 of the power delivered to the others in the same mode"}
]
```

A mode is any name used in a `w` map; a node not listed for a mode dissipates 0 W in it.
The code knows no mode name except `off`.

**Coating exception.** Every surface without `optical_override` takes the swept coating,
inside and outside. The baseline has none on the payload. A surface that cannot carry the
coating says so in place:

```json
{"id": "vis_front", "normal": "+z", "x_m": [-0.0114745, 0.0239745], "y_m": [-0.0427245, -0.0072755], "z_m": 0.135, "tag": "ASSUMED",
 "optical_override": {"absorptance": 0.05, "emittance": 0.88, "reason": "lens glass cannot be coated", "tag": "ASSUMED"}}
```

(Placeholder values.) `reason` is required. The exception shows in four places: the line in
the graph file; the first table of the validation report (surface, node, area, share of the
radiating area, reason); `finish: "override"` in the resolved graph; a hatched fill in the
geometry drawing and a marker on the node.

**Mount.**

```json
"mount": {"node": "plate",
          "footprint": {"id": "mount_footprint", "x_m": [-0.1, 0.1], "y_m": [-0.075, 0.075], "z_m": 0.0, "tag": "GIVEN", "src": "INPUTS 3.2"},
          "g_w_per_k": {"on_facility": 0.05, "off_facility_tray": 1.0, "tag": "ASSUMED", "src": "research/conduction_network.md"}}
```

`footprint` is the rectangle of the mount plane that the payload covers; the deck and the
tray name it in `masked_by`. `g_w_per_k` gives the conductance from `node` to the mount node
of each surroundings that has one (`mount_to` in `study.json`); the derived conductor is
named `mount`. A surroundings without `mount_to` has an adiabatic mount.

**Conductors.**

```json
{"id": "strap_camera", "a": "end_fitting", "b": "backstop",
 "parts": [
   {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.2, "tag": "GIVEN", "src": "INPUTS 4"},
   {"what": "bolted end fitting on the backstop", "g_w_per_k": 0.8, "tag": "ASSUMED"}
 ]}
{"id": "backstop_port", "a": "backstop", "b": "kick_port_rest",
 "parts": [
   {"what": "M4 bolt", "g_w_per_k": 0.6, "count": 2, "tag": "ASSUMED", "src": "INPUTS 4, 8A.3"},
   {"what": "backstop, centre to joint", "material": "al6061", "section_m": [0.0125, 0.15], "length_m": 0.0625, "tag": "DERIVED"},
   {"what": "kickplate, centre to -x end", "material": "al6061", "section_m": [0.0125, 0.15], "length_m": 0.1, "tag": "DERIVED"}
 ]}
```

`parts` are in series. A part is a conductance or a bar (k A / L); `count` puts identical
parts in parallel. These two give 0.160000 and 0.739483 W/K, as the present code. One value
per conductor, no bands. Heat flow is positive from `a` to `b`. Gemini's round-1 example
("raise the strap from 0.16 to 0.50 W/K") forgot the end joint; with parts the edit is to
the line that says "strap rating" and the result (0.31 W/K) is printed in the resolved
graph.

**Switched conductor (optional; none in the baseline).** A conductor has `switch` in place
of `parts`:

```json
{"id": "heat_pipe", "a": "kick_port_jetson", "b": "kick_stbd",
 "switch": {"g_on_w_per_k": 0.37, "g_off_w_per_k": 0.016, "on_above_c": 2.0, "off_below_c": -2.0,
            "sense": "colder_end", "q_max_w": 10.0, "starts_on": false, "tag": "ASSUMED", "src": "INPUTS 8A.5"}}
```

`sense` is `colder_end`, `a` or `b`; `q_max_w` may be `null` (no limit). The fields map onto
the existing `ThermalSwitch`, which the kept solver integrates. Every kept case is a
transient or a repeating orbit, so nothing else is needed; a steady state is used only as a
starting guess with each switch in its `starts_on` state. The old heat-pipe and lens-switch
toggles of `DesignConfig` are gone; a design that wants one writes this record.

**A second configuration is a copy and a few edits.** "0.03 m^2 of exposed plate (a 0.1 m
margin at each x end) and a 0.5 W/K camera strap", saved as `graphs/plate03_strap05.json`:

```diff
-  "name": "baseline",
+  "name": "plate03_strap05",
 ...
-  "mount": {"node": "plate", "footprint": {"id": "mount_footprint", "x_m": [-0.1, 0.1], "y_m": [-0.075, 0.075], "z_m": 0.0, ...
+  "mount": {"node": "plate", "footprint": {"id": "mount_footprint", "x_m": [-0.2, 0.2], "y_m": [-0.075, 0.075], "z_m": 0.0, ...
 ...
        {"id": "plate_floor", "normal": "+z", "x_m": [-0.0875, 0.1], "y_m": [-0.0625, 0.0625], "z_m": 0.0, "tag": "GIVEN"},
+       {"id": "plate_margin_xp", "normal": "+z", "x_m": [0.1, 0.2],   "y_m": [-0.075, 0.075], "z_m": 0.0, "tag": "ASSUMED"},
+       {"id": "plate_margin_xm", "normal": "+z", "x_m": [-0.2, -0.1], "y_m": [-0.075, 0.075], "z_m": 0.0, "tag": "ASSUMED"}
 ...
-       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.2, "tag": "GIVEN", "src": "INPUTS 4"},
+       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.5, "tag": "ASSUMED", "note": "larger strap model"},
```

Four changed records (plus the plate's mass item if the plate gets heavier). What the
margins see is derived (fable traced this configuration: the wake-side margin sees the sky
at 0.69 and the backstop at 0.22). If the agent forgets the footprint the run stops:
"plate_margin_xp and deck lie in the same plane, face the same way and overlap".

**What belongs where.**

| Thing | Where |
|---|---|
| Nodes, masses, materials, surfaces, conductors, switches | graph file |
| Power per mode, temperature limits | graph file |
| Poses of the imaging group | graph file (`poses`) |
| Mount: node, footprint, conductance to each surroundings | graph file (`mount`) |
| Drawing positions (`view_xy`) | graph file |
| Coatings, orbit, hot and cold environment | `study.json` |
| Surroundings per mission phase: deck, station stand-in, tray, their temperatures | `study.json` (`surroundings`) |
| Schedules, duty values, cases, sweeps, attitudes, pose and surroundings per case | `study.json` |
| Numerical settings | `study.json` |
| Equations, solver, validation rules, chart style | Python |

### 5.4 The study file

See `r3_gemini_proxy_study.json`. Keys: `coatings`, `orbit`, `environments`,
`space_temp_k`, `guideline_c`, `surroundings`, `numerics`, `reference_loads`, `schedules`,
`cases`, `bars`, `heatflow`.

**Coatings.** Three records: `id`, `label`, `absorptance`, `emittance`, optional
`min_temp_c` (adhesive limit of the tape; reported after a solve, rule E5), tag, `src`.

**Surroundings.** A map from a phase name to nodes that carry surfaces, written with the
same surface object as in the graph file.

- `on_facility` (`mount_to: "facility"`): boundary node `facility` (30 C hot, 0 C cold)
  with the surface `deck` (0.45 x 0.24 m, masked by `mount_footprint`); boundary node
  `station` (+50 C hot, -50 C cold) with the surface `station_wall`.
- `off_facility_free`: no nodes; the payload alone in space with an adiabatic mount.
- `off_facility_tray` (`mount_to: "tray"`): diffusion node `tray`
  (`heat_capacity_j_per_k` 18000) with `tray_top` (masked by `mount_footprint`) and
  `tray_bottom`.

A boundary node has `temp_c` with one value per environment set. Every surface of the
surroundings carries an `optical_override` (rule O2). Space is implicit at `space_temp_k`.

`station_wall` is a stand-in, not real geometry (D2, question 2): `x_m` [-0.115, 0.115],
`y_m` 0.12, `z_m` [0.0, 0.15]. By my Monte Carlo the whole +y face of the payload sees it
at 0.66 (`stbd_outer` 0.64, `motor_outer` 0.80; deck 0.14; space 0.23 for `stbd_outer`),
which is the share the present model gives the station (0.667). It is no higher than the
payload, so it does not stand in front of the aperture.

**Schedules.** `constant` (one mode all the time) and `noon_window` (`on_mode` for
`duty x period`, one window centred on orbit noon, clipped to the sunlit arc; `off_mode`
otherwise).

**Case kinds.**

| Kind | What it does | Cases |
|---|---|---|
| `cyclic_sweep` | a repeating-orbit solve at every beta and, if listed, every duty; per coating | (a) `a_hot`, `a_cold`; (b) `b_duty`; (d) `d_unpowered` |
| `attitude_survey` | steady state of the orbit-mean loads for 24 axis-aligned attitudes x the listed betas, then a repeating orbit at the coldest and the warmest point; per coating | (c) `c_off`, `c_off_tray` |
| `transient` | starts from a point of another case (its end state, or a uniform temperature) and applies a schedule for a duration | (c) `c_cooldown`; (d) `d_power_on`, `d_startup` |

The owner's four cases are the nine entries of `cases`, each with a title. A point of
another case is named by value (`{"duty": 0.0, "beta_deg": 75}`) or picked by margin:
`min_hot_margin` is the point with the smallest `hot_operating - T_max` over all nodes that
have the limit; `min_cold_margin` likewise with `cold_survival`. `b_duty` runs duty 0.0 to
1.0 at beta -75, 0 and +75 (D3); a duty that the sunlit arc clips to the same window as the
previous one is not solved again.

**Numerical settings** stay at the present values (200,000 rays per surface, 360 flux
samples, 30 s steps, 0.02 K, 72 h cooldown, 24 h power-on), so old and new numbers compare.

### 5.5 Radiation and environment from the geometry

For one variant (payload + one surroundings + one pose):

1. **Patches** (`geometry/rects.py`). Each surface becomes one patch, or several around its
   masks. Surfaces of the posed group are rotated.
2. **View factors** (`radiation.py`, `geometry/trace.py`). 200,000 cosine-weighted rays from
   every surface. First hit on the front of a patch: tallied to that surface. No hit:
   tallied to `space`. First hit on a back side: a geometry error (rule G5). The matrix is
   closed with `space` as one more surface: `A_space` = the sum of the physical areas,
   `F[space, i] = A_i F[i, space] / A_space`, `F[space, space]` = the rest of its row.
   Reciprocity is imposed on physical pairs with weights of rays per unit area. Gemini's
   round 2 checked this closure on the tray variant (area ratio 2000): rows sum to 1 to
   2e-16 and the Gebhart exchange is symmetric to 2e-11, so `gebhart` and `radiation_links`
   work unchanged. One random stream per surface (seed and surface id), so an edit does not
   change the noise of unrelated factors.
3. **Infrared exchange.** Gebhart factors from F and the emittances, space black at 3 K,
   condensed to node-to-node links `rad:<a>:<b>`. Once per coating. There is no separate
   exterior model: an outer face that sees only sky gets `emittance x area` to space by
   itself.
4. **Visibility map** (`geometry/visibility.py`). For every surface and each of 2000
   directions spread evenly over the sphere: the fraction of its area (6 x 6 points per
   patch) from which a ray in that direction escapes. Deterministic. Directions are looked
   up with `scipy.spatial.cKDTree` (360 Sun directions and 14,400 Earth-cap directions per
   load case; a dense product would need 230 MB).
5. **Incident flux** (`cases/envload.py` with `env.py`). Direct Sun = S x cosine x
   visibility toward the Sun, zero in eclipse. Earth infrared and albedo = the present sums
   over the visible Earth cap, each element weighted by the visibility toward it. With
   visibility 1 this is exactly today's `face_fluxes`.
6. **Absorption with reflections.** A surface absorbs its absorptance times what lands on
   it; the rest leaves diffusely and is distributed with the Gebhart factors of that band
   (solar band with absorptances, infrared band with emittances). What reaches space is
   lost. Bookkeeping closes per band (rule E3).

Known limits, stated in `README.md`: diffuse gray surfaces in two bands (silver Teflon is
largely specular); one temperature per node; a diffuse Earth; shadow edges resolved to
about 4 deg and one sixth of a patch edge. Gemini's round 2 measured the last one: at beta
0 the map gives 0.35 W less incident sunlight on the cavity floor than an exact shadow test
(4.02 against 4.36 W; about 0.06 W absorbed with AZ-93) and less than 0.06 W on any other
face. Gate R4b (5.15) keeps that bound under test.

Changes to the kept core:

| Module | Change |
|---|---|
| `tcs/solve.py`, `tcs/network.py` | none |
| `tcs/radiation.py` | `view_factors` takes a `space_name`; misses are tallied to it; back-side hits are returned per surface; one random stream per surface; weighted reciprocity with the closure of step 2; `_cast` made public as `first_hits`. `gebhart`, `radiation_links` and the closed forms are unchanged |
| `tcs/env.py` | `face_fluxes` takes two optional visibility arrays; omitted, the result is bit-for-bit today's. `_sun_lvlh` and `_earth_cap` made public. The `ENV_*` constants and pair tables leave the code (the two sets used are in `study.json`; the tables stay in `research/orbital_heating.md`) |
| `tcs/types.py` | remove `Level`, `Band`, `Corner`, `FinishState`, `Finish`, `Optical` |

### 5.6 Nonlinear elements

Decision: the schema supports one nonlinear element, the switched conductor of 5.3, and the
baseline uses none. It costs nothing in the kept core (`ThermalSwitch` is already integrated
and tested) and about 40 lines in the loader and the validation. The heat pipe and the
paraffin switch of the old model are no longer toggles in code; either one is a record in a
graph file. Left out: enumeration of steady branches and any "which branch" report.

### 5.7 The resolved graph

One file per variant used by the study, plus the full surface matrix as CSV:

```
runs/<graph>/resolved/on_facility__operating.json
runs/<graph>/resolved/on_facility__operating.view_factors.csv
```

```json
{
  "schema": "tcs-resolved/1",
  "graph": {"name": "baseline", "sha256": "..."},
  "study": {"sha256": "..."},
  "variant": {"surroundings": "on_facility", "pose": "operating"},
  "trace": {"rays_per_surface": 200000, "seed": 20261125, "geometry_key": "...", "surfaces": 40, "patches": 81, "worst_back_hit": 0.0},
  "totals": {"mass_kg": 6.1, "c_j_per_k": 4834.74, "area_swept_m2": 0.25605, "area_override_m2": 0.0, "power_w": {"imaging": 50.0, "idle": 11.11, "heater": 27.78}},
  "nodes": [
    {"id": "kick_stbd", "kind": "diffusion", "mass_kg": 1.16, "c_j_per_k": 980.11, "area_m2": 0.0595, "power_w": {}, "limits_c": {}}
  ],
  "conductors": [
    {"id": "backstop_port", "a": "backstop", "b": "kick_port_rest", "g_w_per_k": 0.739483, "parts_w_per_k": [1.2, 5.01, 3.13125]},
    {"id": "mount", "a": "plate", "b": "facility", "g_w_per_k": 0.05}
  ],
  "surfaces": [
    {"id": "stbd_outer", "node": "kick_stbd", "normal": [0, 1, 0], "center_m": [0.0, 0.075, 0.075], "size_m": [0.2, 0.15],
     "area_m2": 0.0251, "masked_m2": 0.0049, "finish": "swept", "back_hit": 0.0,
     "sees": {"station_wall": 0.636, "space": 0.228, "deck": 0.136},
     "sky_from_visibility": 0.228, "earth_view_xvv": 0.07},
    {"id": "port_outer", "node": "kick_port_rest", "normal": [0, -1, 0], "center_m": [0.0, -0.075, 0.075], "size_m": [0.2, 0.15],
     "area_m2": 0.021, "masked_m2": 0.009, "finish": "swept", "back_hit": 0.0,
     "sees": {"space": 0.857, "deck": 0.143},
     "sky_from_visibility": 0.857, "earth_view_xvv": 0.294}
  ],
  "radiation": [
    {"id": "rad:kick_stbd:space", "a": "kick_stbd", "b": "space",
     "ea_m2": {"az93": 0.0125, "silver_teflon_10mil": 0.0118, "silver_teflon_5mil": 0.011},
     "g300_w_per_k": {"az93": 0.077, "silver_teflon_10mil": 0.072, "silver_teflon_5mil": 0.067}}
  ],
  "reference_loads_w": [
    {"env": "hot", "attitude": "XVV_POS", "beta_deg": 0, "surface": "port_outer",
     "incident": {"solar": 0.0, "albedo": 0.975, "earth_ir": 1.69},
     "incident_clear": {"solar": 0.0, "albedo": 0.975, "earth_ir": 1.69},
     "absorbed": {"az93": 1.69, "silver_teflon_10mil": 1.53, "silver_teflon_5mil": 1.41}}
  ],
  "checks": {"row_sum_error": 1.1e-16, "reciprocity_error": 6.0e-11, "largest_move_from_raw": 0.0015, "sky_agreement": 0.0045}
}
```

(Real numbers: totals, the node, the conductors, the `sees` of `port_outer` and its incident
loads from fable's trace; the `sees` of `stbd_outer` from my Monte Carlo with the wall of
5.4. Illustrative: `earth_view_xvv` and `sky_from_visibility` of `stbd_outer`, the
`radiation` entry, the absorbed loads, the `checks`.)

Content rules:

- `sees`: every target with a view factor of 0.001 or more, largest first, and always
  `space`. This is the line the owner reads to check a face.
- `earth_view_xvv`: the obstructed Earth view factor in +XVV. Checked references are 0.891
  for a clear nadir face and 0.294 for a clear side face (`INPUTS.md` 8A.2). Note that
  `port_outer` keeps 0.294 although it sees the deck at 0.143: the deck is on the zenith
  side. That is the effect of row 6 in the bridge table, visible in one line.
- `g300_w_per_k`: the link linearized at 300 K (`4 sigma T^3 x ea`), to compare with
  conductors.
- `reference_loads_w`: orbit-mean incident Sun, albedo and Earth infrared per surface at the
  points listed under `reference_loads` in `study.json` (hot set, +XVV, beta 0 and +75),
  and absorbed per coating. `incident_clear` is the load on the same face with a full view
  (today's `face_fluxes`); the ratio is the shading. `incident` above `incident_clear` is
  rule G8.
- No time stamp and no cache-hit flag: the same inputs give the same bytes.

How the owner uses it: read `totals` and `checks`; scan `surfaces` for area, `sees` and the
two incident columns; and run `thermal.py diff` between two configurations, which prints
only what changed.

### 5.8 Validation

Each finding has a rule id, a severity (ERROR stops the run, WARN, INFO), the object id and
a sentence that says what to do. Output: `runs/<graph>/validation.md` and the same list in
the viewer. Rules are plain functions that return findings.

| Id | Rule | Severity |
|---|---|---|
| S1 | JSON parses; no key twice in one object | ERROR |
| S2 | No unknown key; required keys present; types right | ERROR |
| S3 | Ids well formed and unique; reserved names not used | ERROR |
| S4 | Every reference resolves: conductor ends, materials, `masked_by`, `power` nodes, pose group, `mount.node`; and from `study.json`: poses, surroundings, modes, `mount_to` | ERROR |
| S5 | Ranges: mass, conductance, lengths > 0; absorptance and emittance in [0, 1]; temperatures above -273.15 C; `cold_survival <= min_turn_on < hot_operating`; switch `off_below_c <= on_above_c`, `q_max_w` > 0 or null | ERROR |
| S6 | Tags present and valid where required; `optical_override` has `reason` | ERROR |
| S7 | Conductance above 100 W/K (unit slip?); two conductors between the same pair | WARN |
| S8 | File not in canonical layout (run `fmt`) | WARN |
| S9 | `name` differs from the file stem | ERROR |
| T1 | Node with no conductor and no surface (orphan) | ERROR |
| T2 | Diffusion node with no mass item | ERROR |
| T3 | Every diffusion node reaches space or a boundary node through links that carry heat (per variant; the present `network.validate`) | ERROR |
| T4 | Node with no surface; node tied to the rest by radiation only | INFO |
| M1 | Sum of masses against `totals.mass_kg`: more than 1 percent off | WARN |
| M2 | Sum of power per mode against `totals.power_w`: more than 1 percent off | WARN |
| M3 | On a node that owns surfaces: a `size_m` mass item whose two largest dimensions match no surface of the node (before masks) | WARN |
| M4 | `mount.g_w_per_k` has no entry for a surroundings with `mount_to`, or an entry for none | ERROR |
| G1 | Surface well formed: one plane, two spans, `low < high`, normal along the plane axis | ERROR |
| G2 | A mask lies in the plane of its surface and inside it, in every pose used; masks of one surface do not overlap | ERROR |
| G3 | Two surfaces in one plane, facing the same way, overlap (after masks) | ERROR |
| G4 | Coordinate beyond +/- 5 m; area below 1e-6 m^2 | WARN |
| G5 | More than 0.1 percent of the rays of a surface first hit the back of another surface. The message names both: "add a mask, add the missing face, or remove a contact face" | ERROR |
| G6 | View-factor rows sum to 1 and are reciprocal; the correction moved a factor by more than 0.01 | ERROR / WARN |
| G7 | Sky fraction from the visibility map and escape fraction from the trace differ by more than 0.01 | WARN |
| G8 | A reference load `incident` above its `incident_clear` | ERROR |
| O1 | Table of surfaces with `optical_override`: node, area, share, reason | INFO, printed first |
| O2 | A surface of the surroundings without `optical_override` | ERROR |
| P1 | Count of values by tag; list of every ASSUMED and OPEN value | INFO |
| P2 | `src` names an `INPUTS.md` section that does not exist | WARN |
| E1 | After a solve: energy balance off by more than 0.1 percent of the load | ERROR |
| E2 | A repeating orbit did not converge | ERROR on that row; the row is kept and flagged |
| E3 | Environmental bookkeeping: absorbed plus lost equals incident, per band | ERROR |
| E4 | A solved temperature outside 3 K to 1000 K | ERROR |
| E5 | A node with coated surfaces below the coating's `min_temp_c` | INFO: coating, node, lowest temperature, case |

G3 with G5 is what makes derived geometry safe: a contact face listed by mistake, a
forgotten mask, a part moved into another, a plate with one face missing each puts some
surface in view of a back side or on top of another in its plane.

When it runs: S, T, M, O, P and G1 to G4 on every command that loads a graph (under a
second). G5 to G8 when a geometry is traced (`check`, `run`, `diff`; cached). E after
solving. `run` does not solve a graph with an ERROR.

### 5.9 The interactive view and the heat-flow map

`runs/<graph>/view.html`: one self-contained file. The data are in a
`<script type="application/json">` block; plain HTML, CSS, inline SVG and about 500 lines of
dependency-free JavaScript from `report/view_template.html`. No server, no CDN, no build
step; it opens from the file explorer. Selectors at the top: variant (surroundings and
pose) and coating.

1. **Graph tab.** Nodes as boxes on a fixed grid at their `view_xy`. Authored positions,
   because the owner compares the picture between iterations and it must not move. The
   example is laid out like the hardware: port left, starboard right, imaging group in the
   middle, plate below, surroundings at the edge, space as a band at the top.
   - Conductors: solid, width by the logarithm of W/K, value on the line; a switch symbol
     on a switched one.
   - Radiation links: dashed, width by `g300_w_per_k`, so they compare by eye with the
     conductors. A slider hides links below a threshold (default 2 percent of the larger
     node's total coupling); two checkboxes hide conductors or radiation.
   - Boundary nodes hatched; markers for power, limits, optical override.
2. **Geometry tab.** Three orthographic views and one isometric view of every rectangle of
   the selected variant, coloured by node, masks cut out, overrides hatched. Hover
   highlights the surface in all views.
3. **Tables tab.** Nodes, conductors, surfaces, radiation links; sortable.
4. **Validation tab.** The findings, the override table first.

A click opens a side panel. On a node: mass items with tags, heat capacity, power by mode,
limits, surfaces (area, finish, `sees`) and all of its links. On a conductor: its parts and
the series result. On a radiation link: `ea_m2` and `g300_w_per_k` per coating and the
surface pairs that contribute most. On a surface: spans, area, masks, finish, `sees`,
reference loads with and without shading.

**The heat-flow map reuses the page.** `runs/<graph>/heatflow/<case>__<point>.html` is the
same template with one more data block (temperatures and watts, three coatings). The graph
tab then draws an arrow with watts on every link (width by watts), fills nodes by
temperature with a colour bar, and shows power and absorbed environmental heat as arrows
into the node. The tables tab gains the flow table: every conductor, every radiation link,
and per surface the absorbed Sun, albedo and Earth infrared and the net heat to space;
orbit mean, minimum and maximum. The same table goes to
`tables/flows_<case>__<point>.csv`. A click on a node shows its heat budget.

Dependencies of the whole tool: numpy, scipy, matplotlib. Left out of the viewer: dragging,
pan, zoom, SVG download.

### 5.10 The four chart types

matplotlib (`Figure` directly, no `pyplot`), PNG at 150 dpi. One colour per coating
everywhere: AZ-93 blue `#0072b2`, 10 mil orange `#e69f00`, 5 mil green `#009e73`. No text
that judges. Panels: the nodes that have a limit, in graph-file order (8 in the baseline,
2 x 4); `--all-nodes` gives all 16. Charts are drawn from the tables on disk, never from
solver objects, so `plot` can redraw them. A `<point>` in a file name is `beta+75`,
`beta+0_duty50` or `att07_beta-45`.

| Chart | One file per | Content |
|---|---|---|
| (a) Temperature against time: `charts/time_<case>__<point>.png` | entry of a case's `time_charts`, and each `transient` case | x: minutes from orbit noon (one orbit) or hours (transient). y: deg C. Three lines, one per coating. In each panel the node's own limits (`hot_operating` solid red, `cold_survival` solid blue, `min_turn_on` dashed blue) and the provider guideline as grey dotted lines. Eclipse as a grey band; the `on_mode` window as a bar on the top edge |
| (b) Orbit minimum and maximum against the swept variable: `charts/sweep_<case>.png`; for the duty sweep `charts/sweep_b_duty__beta+75.png` | `cyclic_sweep` or `attitude_survey` case (and beta, for the duty sweep) | x: beta in deg, or duty in percent with a dotted vertical line where the window meets the sunlit arc. y: deg C. Per coating two lines: orbit maximum solid, orbit minimum dashed. Limit lines as in (a). For an attitude survey the solid line is the warmest attitude's maximum and the dashed line the coldest attitude's minimum |
| (c) Coating comparison bars: `charts/bars_<id>.png` | entry of `bars` (`on_facility`, `installed_unpowered`, `off_facility`) | Two panels with separate scales: highest orbit maximum over the entry's `hot_cases`, lowest orbit minimum over its `cold_cases` (a panel with no cases is omitted). x: the nodes with a limit. Three bars per node, value printed, the node's limit as a black tick across its bars |
| (d) Heat-flow map: `heatflow/<case>__<point>.html` and `tables/flows_<case>__<point>.csv` | entry of `heatflow`; any other point on demand | 5.9 |

A run of the example writes 7 time charts, 8 sweep charts, 3 bar charts and 3 heat-flow
pages.

### 5.11 Output per run, caching, run time

```
runs/<graph name>/
  run.json                 graph and study sha256, tool version, times, convergence per case
  input/graph.json         exact copies of what was run
  input/study.json
  validation.md
  view.html
  resolved/<surroundings>__<pose>.json
  resolved/<surroundings>__<pose>.view_factors.csv
  tables/<case>.csv        one row per coating, sweep point and node
  tables/<case>__<point>_history.csv
  tables/flows_<case>__<point>.csv
  tables/summary.csv       per case, coating and node: highest maximum, lowest minimum, where
  charts/*.png
  heatflow/*.html
.cache/geometry_<key>.npz  view factors and visibility map; shared by all runs
```

- `tables/<case>.csv` columns: `graph, case, coating, beta_deg, duty, duty_actual,
  attitude, node, t_min_c, t_max_c, t_mean_c, cold_survival_c, min_turn_on_c,
  hot_operating_c, converged, cycle_error_k, energy_imbalance`, and on the first row of
  each point the mean heat into each boundary node (`q_to_<node>_w`).
- **Separate and comparable.** The folder is named after the graph's `name` (= file stem,
  S9). A changed design is a new graph file with a new name, so the folder name identifies
  the configuration and `run.json` records the hashes. Every graph runs the same
  `study.json`, so the tables of two runs have the same rows and `diff` subtracts them.
- **Replaced as a whole, safely.** A run writes `runs/<name>.tmp/`, moves the old folder to
  `runs/<name>.old/`, renames, then deletes the old one. If a file is locked, the swap stops
  with a message that names it and the old folder stays. `run --quick` and `run --only`
  write to `runs/<name>__quick/` and never replace a full run. `--out DIR` writes elsewhere.
- **Cache.** Key: hash of the patch list of the variant (after pose and masks, rounded to
  1e-9 m), ray count, seed, visibility settings and a version number of the trace code.
  Stored as `.npz`, no pickle. Masses, conductors, power, limits and coatings are not in the
  key, so most edits re-use it. Editing the payload geometry re-traces the four variants;
  editing a surroundings re-traces only the variants that use it.
- **Run time.** These are fable's estimates, added up from pieces that fable and gemini
  measured in round 2 (trace 20 to 35 s and visibility 7 to 11 s per variant, a repeating
  orbit 0.34 s at 30 s steps, a load case 0.11 s). I did not time them again.

  | | 1 worker | 8 workers |
  |---|---|---|
  | `check`, geometry unchanged | < 1 s | < 1 s |
  | `check`, geometry changed | about 3 min | about 45 s |
  | `run`, geometry unchanged | about 2.5 min | about 45 s |
  | `run`, geometry changed | about 5.5 min | about 1.5 min |
  | `run --quick` (20,000 rays, 500 directions, three betas, three duties) | about 1 min | about 20 s |

  The pool is a `ProcessPoolExecutor` over pure work items (one variant to trace; one case,
  coating and sweep point to solve). Results do not depend on the worker count.

### 5.12 Command line

One entry script, `thermal_coating_study/thermal.py` (argparse; replaces `run_study.py`):

```
uv run python thermal_coating_study/thermal.py check    graphs/baseline.json
uv run python thermal_coating_study/thermal.py run      graphs/baseline.json [--only a_hot,b_duty] [--quick]
uv run python thermal_coating_study/thermal.py plot     runs/baseline [--all-nodes]
uv run python thermal_coating_study/thermal.py heatflow graphs/baseline.json --case a_hot --beta 30 --coating az93 [--duty 0.5]
uv run python thermal_coating_study/thermal.py diff     graphs/baseline.json graphs/plate03_strap05.json
uv run python thermal_coating_study/thermal.py fmt      graphs/plate03_strap05.json
```

| Command | Does | Writes |
|---|---|---|
| `check` | load, validate, trace (cached), resolve | `validation.md`, `resolved/`, `view.html`; exit code 1 on an ERROR |
| `run` | `check`, then the cases, tables, charts, heat-flow pages | the whole run folder |
| `plot` | redraw the charts from the tables of a run | `charts/` |
| `heatflow` | solve one point (under a second) and draw its map | one page in `heatflow/`, one table |
| `diff` | what changed between two graphs: records; then their resolved graphs (areas, heat capacities, conductances, `sees`, links and reference loads that moved by more than 2 percent); then, if both have run, `summary.csv` | terminal and `runs/<b>/diff_against_<a>.md` |
| `fmt` | rewrite a graph file in canonical layout | the file |

Common options: `--study FILE` (default `study.json`), `--out DIR`, `--workers N` (default:
the smaller of 8 and the core count; 1 runs in-process), `--no-cache`.

### 5.13 The agent edit workflow

Rules for the agent (in `graphs/README.md`):

1. Never edit `baseline.json` for a design change. Copy it to `graphs/<new name>.json`, set
   `name` to the new stem, change `description`, edit the copy. Never edit `study.json` for
   a design change.
2. Change records, not results: use `size_m`, bar parts, `count` and `masked_by` where they
   exist, so the tool does the arithmetic.
3. Every new or changed value gets a `tag`, and a `src` or a `note` that says why.
4. After every edit: `fmt`, then `check`. Fix every ERROR. For every WARN, fix it or say in
   the hand-over why it stands.
5. Hand over: the text diff of the graph file, the output of `diff` against the parent, and
   the path of `view.html`.

| Edit | Steps |
|---|---|
| **Resize a plate** | change the spans of its faces and edges; change `size_m` of its mass item; change `section_m` or `length_m` of bar parts that run through it; add or remove a face of a neighbour that became exposed or covered. M3 flags a mass not updated; G3 and G5 flag faces that overlap or show a back side |
| **Move or resize a part set into a face** (Jetson, motor, lens front) | change the spans of that part's surface. The hole follows through `masked_by` |
| **Add a node** | add it with `mass`, its exposed `surfaces`, `view_xy`, optional `limits_c`; add a `power` row if it dissipates; add at least one conductor; add its surface to `masked_by` of a face it sits in. T1 and T2 stop an orphan or a massless node |
| **Delete a node** | remove the node, its `power` row, every conductor that names it and its surface ids from every `masked_by` (S4 stops the run otherwise). M1 then reports the missing kilograms |
| **Change a link** | edit the part that changed (strap rating, bolt count), or add or remove a conductor |
| **Add exposed plate area** | add the margin surfaces to the plate; enlarge `mount.footprint`; update the plate mass item |
| **Exempt a surface from the coating** | add `optical_override` with `reason` |

Owner review, in order:

1. The text diff of the graph file (a few lines, one record each).
2. `thermal.py diff parent child`: which areas, heat capacities, conductances, `sees`
   lists, radiation links and reference loads changed, old and new value.
3. `view.html`: geometry tab for placement, graph tab for links, validation tab for
   findings, exceptions and assumed values.
4. After `run`: the charts, and the last part of `diff`, which subtracts the parent's
   `summary.csv`.

### 5.14 Tests

One test file per module. Kept: `test_env.py`, `test_radiation.py`, `test_network.py`,
`test_solve.py`, the core part of `test_review_m1.py`. Deleted with their modules:
`test_finishes.py`, `test_payload.py`, `test_boundaries.py`, `test_studies.py`,
`test_plots.py`, `test_review_m2.py`.

| Area | Tests |
|---|---|
| `graph/load`, `validate` | the baseline loads clean; one test per rule, each made by one in-memory mutation of the baseline that must give exactly that finding |
| `graph/derive` | heat capacity; series, bar and count conductance against hand values; baseline totals (6.1 kg, 4834.74 J/K) |
| `graph/fmt` | `fmt` of a formatted file is the same bytes; load of the output equals the input |
| `geometry/rects` | area conserved by tiling; mask at an edge, at a corner, two masks; the stowed pose is the operating pose turned by 90 deg |
| `geometry/trace` | parallel and perpendicular rectangles against the closed forms in `radiation.py`; a convex box alone sees only space; rows sum to 1; same seed, same result; a far surface added does not change factors between near ones; cache hit and miss |
| `geometry/visibility` | no blocker: 1 in the front hemisphere; behind a large wall: sky fraction = 1 minus the closed-form view factor; agreement with the trace on the baseline |
| `cases/envload` | a convex box alone: absorbed load = absorptance x area x today's `face_fluxes`, exactly; a plate under a nadir-facing box keeps its full Earth view on the side faces; no direct Sun on a face when a wall is between it and the Sun; bookkeeping closes (E3) |
| `cases/assemble` | duty x period integrates to the right energy; clipping to the sunlit arc |
| `cases/*` | a two-node network with an analytic answer through each kind; point picking by margin; pool and serial give identical rows |
| `report/*` | each chart has one panel per requested node and the expected lines; the HTML holds the data block and no `http` reference |
| end to end | `run --quick --workers 1` on the baseline writes every expected file with no ERROR; `plot` on that folder reproduces the charts |
| golden (permanent, after the old code is gone) | resolved graph of the baseline: areas, heat capacities, conductances to 1e-9; view factors and links inside the Monte Carlo band; the anchor temperatures of 5.15 to 0.05 K |

### 5.15 Regression and migration

The old code stays untouched until the gates pass and the owner signs the report. New
modules live in new sub-packages, so both import side by side.

The brief asks that the example graph reproduce the present model at its nominal corner.
Part of the present model is method that decision 3 replaces. So: **exact where nothing
changes; a number on every step where the method changes.**

Reference: `migration/export_legacy.py` (throwaway) runs the present code with
`finish_state = AGED` and `CORNER_NOMINAL` and writes `tests/data/legacy_reference.json`.
The comparison graph `tests/data/legacy_baseline.json` is `baseline.json` plus
`optical_override` 0.70 / 0.855 on the surfaces that are black anodize today (cavity walls,
imaging group, Jetson and motor faces). Anchors: hot at beta 0, +75 and -75 with 50 percent
duty; cold idle at beta -45; off-facility alone at beta 0.

| Gate | What is compared | Pass |
|---|---|---|
| R1 data | heat capacities, conductances, power per mode, limits from the graph file against the present code | 1e-5 relative for heat capacity, 1e-9 for conductances. Met by the example file (1e-6 and 0.0) |
| R2 case layer | the new schedule, assemble, solve and summary code, fed the present model's links and environmental loads, against the present temperatures on the anchors | 0.01 K |
| R3 radiation links | payload alone; new surfaces merged into the present model's radiosity groups (a few lines in the test); then dark sky, full power, steady state | every node-pair factor within 1 percent or 3e-5 m^2 (fable measured 2.6e-5); every node within 0.5 K |
| R4a clear faces | environmental load on every surface with a clear view | equal to the present value to 1e-6 relative |
| R4b shaded faces | direct sunlight per surface from the visibility map against an exact shadow test at every time step (a ray per grid point toward the Sun) | orbit mean within 0.4 W incident on every surface, at beta 0, +75, -75 (gemini measured 0.35 W on the cavity floor and under 0.06 W elsewhere). A failure is answered by more `visibility_directions`, not by a wider bound |
| R5 bridge | on-facility anchors: the new model against the present model corrected, one row at a time, for (1) the deck and wall shares from the resolved graph, (2) direct Sun on the outer faces with its real shadow instead of the space share, (3) Sun through the openings as a beam, (4) Earth infrared and albedo by visibility instead of the space share | every node with a limit, orbit maximum and minimum: within 1.0 K at beta 0 and 2.5 K at beta +75 and -75. The table of rows goes into `migration/regression_report.md` for the owner |

On R5: the script is throwaway (my prototype is about 200 lines on top of the present
`build_case`); it is deleted with the old code. The thresholds are proposals from the two
nodes I could compare (2.1: 0.1 K at beta 0, 0.9 and 1.7 K at beta +75); they are fixed when
both models run in one test. With the wall of 5.4 the first row is the deck alone. If a
remainder is larger, the difference is unexplained and the old code is not deleted until it
is explained. That is the whole dispute D1: fable's table stays; it gets a number that can
fail.

Order of building, tests green at each step: (1) `graph/` loader, derive, static validation,
`fmt`, the baseline file (R1); (2) `cases/` on a hand-fed resolved graph (R2); (3)
`geometry/` and the core extensions (R3, R4); (4) `resolve`, `envload`, `diff`, the viewer
(R5); (5) charts and heat-flow pages; (6) owner sign-off; freeze the golden test; delete the
old modules, their tests and `migration/` except the report; archive the old documents; run
the baseline; commit `graphs/baseline.json` and `study.json`.

### 5.16 The other files in the folder

| File | Fate |
|---|---|
| `INPUTS.md` | stays the record of what the owner stated and what research found. Edits: 8A.1 names the three candidates and their 6-month values; a short new section maps each section to `graphs/baseline.json` or `study.json`; "single source of truth for every input" becomes "source of every GIVEN and researched value; the numbers the model runs are in the graph and study files, each with a `src` that points here". Rule P2 keeps the pointers valid |
| `RESULTS.md` | move to `archive/2026-11_design_study/`. It reports the old study (five finishes, corners, design search). The new tool writes charts and tables; conclusions are the owner's |
| `results/` | archive `summary.json` and `figures/` beside it (the tables are already deleted in the working tree) |
| `research/` | unchanged |
| `core_breakdown.html` | archive beside `RESULTS.md`. Its points on cutouts, back-hit accounting, weighted reciprocity and traced sunlight are taken up; its solver proposals are not |
| `README.md` | rewritten: what the tool is, the six commands, the layout, the known simplifications of 5.5 |
| `.gitignore` | add `runs/` and `.cache/` |

### 5.17 Deliberately left out

- Bands, corners, new-against-aged finishes; any finish other than the three coatings.
- Design search, sensitivity tornado, lever sweeps, decision matrix, any score or verdict.
- `exposure` labels, `openings`, fractions per body direction for the surroundings.
- Non-rectangular or tilted surfaces in the file; lens fronts stay equal-area squares.
- Automatic contact detection and automatic footprints. `masked_by` and the footprint are
  written; validation proves the result.
- A cutout that is not another surface (not needed by the baseline; easy to add).
- Specular reflection; more than two wavelength bands.
- Neighbour payloads on the tray; a hot off-facility survey; random attitudes.
- Multi-window duty patterns, a Jetson eclipse-heater schedule, a Jetson power search.
- Enumeration of steady branches for switches.
- Dragging, pan, zoom and SVG download in the viewer; a web server; any JavaScript library.
- Time-stamped run folders; a database of runs; a JSON copy of the validation report.
- Changes to the Newton iteration, the switch event timing and the periodic solver.
