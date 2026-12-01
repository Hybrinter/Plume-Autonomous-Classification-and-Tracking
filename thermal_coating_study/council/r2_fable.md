# Round 2 (fable): critique of the gemini proposal, and my revised design

Sibling files (both machine-checked, see A.6):

- `r2_fable_baseline_graph.json` -- the present payload in the revised schema (267 lines).
- `r2_fable_study.json` -- the shared study file, now including the surroundings (65 lines).

This file has three parts: A, the critique; B, what I changed and why; C, the revised
proposal, complete enough to read alone.

---

# Part A. Critique of `r1_gemini.md`

## A.1 Where the two proposals already agree

Graph as JSON, one file per configuration. Mass items with a material. Axis-aligned
rectangles. A pose as a rotation of the imaging group about the motor axis. An explicit,
reasoned optical exception on a surface. An optional switched conductor mapped onto the
existing `ThermalSwitch`. A resolved graph with radiation links also given as W/K at 300 K.
A self-contained HTML view reused for the heat-flow map, with a fixed (not force-directed)
layout. The same four chart types. A geometry-keyed view-factor cache on disk. A
`runs/` folder ignored by git. Physics core kept; the same seven files deleted;
`RESULTS.md` and `core_breakdown.html` archived; `research/` untouched.

So the disagreement is narrow. It is about **how much of the radiation and environment
model is derived from the rectangles, and how much is asserted by the author or by code.**

## A.2 What is better in the gemini proposal (I adopt all of these)

| Gemini idea | Why it is better than my round 1 |
|---|---|
| `masked_by`: a face is cut by naming the coplanar surface that sits in it | My `cutouts` repeated the rectangle of the Jetson, motor and lens fronts as numbers. With `masked_by` a part is resized in one place. I had a validation rule to catch a mismatch; not needing the rule is better |
| Rule "flight hardware in the graph, mission phase outside" | My round 1 put the deck, the station wall and the tray inside every graph file. They are the same for every configuration; a correction to them should be one edit, and all graphs then stay comparable |
| `mount` block in the graph | The mount conductance is a payload choice; the thing it connects to is not. Gemini separates them |
| `poses` as a top-level map; the operating pose is the one written | Simpler than my `mechanisms` list plus a `mechanism` field on seven nodes. The owner thinks in the operating pose |
| One top-level power table | Reads like `INPUTS.md` 5.2; mode totals are checkable at a glance. I use rows per node so each row keeps its tag |
| `plot` command; charts built only from tables on disk | Re-draw without solving; chart code is testable without a solver |
| `heatflow` takes any operating point and solves it | Mine only drew points that were already solved |
| Worker pool (`--workers`) | The sweep points are independent; about 40 lines buy a factor of 4 to 5 |
| Reference Sun and Earth loads per surface in the resolved graph | Decision 3 asks that the owner can check the derived loads. I only printed an Earth view factor |
| Adhesive limit of the silver Teflon tape as coating data, reported when a coated node goes below it | It is in `INPUTS.md` 8A.1 and I missed it |
| Chart panels default to the 8 nodes that have a limit; `--all-nodes` for all 16 | 16 panels per figure is too many to read |
| Warnings for a conductance of 0 or above 100 W/K; post-solve temperature bounds | Cheap, catches unit slips |
| The three-option form of the coating-exception question | Clearer for the owner than my open list |
| A regression that aims at an exact match | It made me add an exact gate for everything that is not geometry (C.16, gate R2) |

## A.3 What is wrong or risky

**1. `exposure` and `openings` are assertions, not derived geometry.** Every surface must
be labelled `"exterior"` (treated as convex: full view of the sky, full Sun, sees no other
part) or `"cavity"`, and the author must draw `openings` that close the cavity. Nothing
checks that an `"exterior"` face really sees nothing. The proposal's own copy-and-edit
example breaks this: `plate_exposed` (0.20 x 0.20 m, `+z`, centre `[0, 0.175, 0]`) lies
along the bottom edge of the starboard kickplate. By the closed form already in
`radiation.py`, `stbd_outer` sees that plate with a view factor of **0.24** and the plate
sees the kickplate with **0.18**. The tool would give both a full sky view, with no
warning. The edits this tool exists for (plate margins, a radiator fin, a sun shade, a
hood on the aperture, a taller kickplate) are exactly the ones that make the outside
non-convex or change the openings. Decision 3 says the tool derives view factors and
loads from the rectangles; here the author still decides what sees what.

**2. Surroundings stay as numbers per body direction, in code and a presets file.**
`tcs/boundaries.py` survives (320 lines) with the strip formula for the deck, a "blocked"
fraction per direction, and the reserved node names `hw_sink`, `facility`, `tray`.
Three problems:

- The strip formula is, in the present code's own words, "a lower bound" (the plane
  beside the wall is ignored). A ray trace of the same 0.45 x 0.24 m deck gives 0.13
  instead of 0.11 for the kickplates and 0.21 to 0.23 instead of 0.19 for the backstop
  and cover. Fed back into the present model, the traced deck and wall fractions raise
  the hot on-facility temperatures by 2.5 to 3.5 K (A.6).
- The present model multiplies direct sunlight by the "space share" of a face. At beta
  +75 the Jetson face then absorbs 8.4 W instead of 9.4 W, because 12.6 percent of its
  hemisphere is deck, although the deck barely shades it (the Jetson starts 30 mm above
  the deck and the Sun is nearly side-on). A fraction cannot know where the Sun is.
- The tray's heat capacity and its 1 W/K link have no home in the schema
  (`mount.on_facility_g_w_per_k` covers one phase only).

**3. Sunlight through an opening is treated as diffuse at the opening plane.** This is
the present model's method, kept. At beta +75 the beam that enters the aperture lands on
the upper strip of the far kickplate, not on the cameras. In my prototype (payload alone,
so no surroundings are involved) this moves 2.1 W onto the starboard kickplate and takes
0.2 W off the visible lens barrel: starboard kickplate +2.7 K, lens front -2.8 K (A.6).

**4. The "< 0.05 K" regression claim rests on things the schema does not contain.**

- The resolved example lists radiosity surfaces `vis_barrel_group`, `assembly_group`,
  `vis_cam_group`. The schema has one id per rectangle and no grouping field. The present
  model merges those rectangles into one surface each; without the same merge the small
  radiation links move by up to 6 percent (measured in round 1). So either there is an
  unwritten merge rule, or the gate will not pass.
- Five of the 20 conductors in `r1_gemini_example_graph.json` are rounded (`0.7395`,
  `0.9872`, `0.1333`) and differ from the present code by 8e-6 to 3e-5 W/K. The
  proposal's own gate is "< 1e-6 W/K".
- The numerical settings are changed (`dt_s` 15 instead of 30, `tol_k` 0.01 instead of
  0.02, `max_orbits` 60 instead of 150 to 400, cooldown 24 h instead of 72 h, power-on
  8 h instead of 24 h) in the same step that is supposed to reproduce the old numbers.

More important than these slips: an exact match is reachable only because the design
keeps the present approximations (points 1 to 3). It proves the port is faithful. It
does not show the tool derives anything from geometry.

**5. One number per conductor hides the series arithmetic.** The copy-and-edit example
"upgrades the camera strap from 0.16 to 0.50 W/K". 0.16 is not the strap; it is the
0.20 W/K strap in series with the 0.8 W/K end joint. A 0.50 W/K strap gives 0.31 W/K.
The example makes the mistake that a single number invites, and the owner cannot see it
in the file.

**6. The code-size figure does not add up.** The line counts in the proposal's own
layout sum to about 3,670 for the new modules, not 2,700, and the kept core adds 2,410.
"16,500 to 2,700" is really "18,100 to about 6,100". I also do not believe 350 lines for
`html_view.py` with drag, pan, zoom, three toggles, two selectors, a threshold slider,
an inspector drawer, a sortable flow table and SVG download, under a rule that every
function carries a docstring. My own honest figure is about 5,300 lines of Python plus
a 600-line HTML template (C.13). The two designs are the same size within the error of
either estimate.

**7. The 25 seconds is the worker pool, not the design.** See A.5.

**8. Smaller points.**

- The example graph is 874 lines for 16 nodes (eight lines per surface, three `null`
  limits on eight nodes). The owner is supposed to read this file. The same content
  fits in 267 lines at one record per line.
- `center_m` + `size_m` needs an ordering rule ("alphabetical pair of the non-normal
  axes") and two edits to lengthen a plate from a fixed edge. Spans need neither.
- The baseline ships four `optical_override` entries at the old black-anodize values
  (0.70 / 0.855), on lens glass among others. The brief's default reading is "every
  exposed surface takes the swept finish"; exceptions are the owner's call.
- Coatings live in `tcs/coatings.py`. The one-value-per-coating choice is still an open
  owner question; it is data and belongs in a file.
- The four mode names (`unpowered`, `idle`, `imaging`, `heater`), three boundary names
  and the layout zones ("motor_stator, jetson, eps, cover" in zone 2, although the
  example gives them the same `group` as the kickplates) are known to the code.
- `resolved_graph.json` contains `generated_utc` and `vf_cache_hit`, so two runs of the
  same graph do not give the same file and every diff starts with noise.
- Run folders carry a time stamp. They pile up, and "the run of `baseline`" is no
  longer one folder.
- `validate` and `view` are two commands for one step.
- "Governing beta" is used for charts and heat-flow maps but not defined (worst for
  which node?).

## A.4 What it misses

- A drawing of the geometry. The viewer shows the network only. Once rectangles are
  data, a wrong coordinate is easiest to find in a picture.
- What each surface sees (a per-surface list of view factors to named targets). The
  resolved example gives cavity factors only; an outer face has no entry to check.
- Any check that the outside of the payload is consistent (see A.3 point 1).
- Where the tray lives, and how a second surroundings would be added.
- A formatter. Hand-edited JSON drifts; a canonical layout keeps diffs to the lines
  that changed.

## A.5 Run time and code size, weighed

Gemini: about 110 s on one core, about 25 s with 8 to 16 workers, view factors cached.
Mine in round 1: about 3 minutes warm, 5 minutes after a geometry edit, one process.

| Item | Gemini | Mine (measured this round) |
|---|---|---|
| Ray trace per geometry | 5.5 s (cavity only, 14 surfaces) | 26 to 35 s (everything, 38 to 40 surfaces) |
| Geometries per run | 2 | 4 (on-facility in two poses; off-facility alone and on the tray) |
| Visibility map | none | 8 to 11 s per geometry |
| Environmental loads per attitude and beta | 22 ms (`face_fluxes`, measured) | 110 ms |
| One repeating-orbit solve | 0.8 s at 15 s steps | 0.34 s at the present 30 s steps |
| Solves per run | 144 repeating orbits, 6,720 steady | about 200 repeating orbits, 720 steady |

Reading: on one core the two designs solve in about the same time (roughly 1.5 to 2.5
minutes). Mine pays about 2.5 minutes more when the geometry changed, because it traces
all surfaces of four geometries instead of the cavity of two. With the pool adopted
(geometries traced in parallel, sweep points in parallel) my estimate is **about 45 s
with a warm cache and about 1.5 minutes after a geometry edit** on 8 workers. Gemini's
own off-facility estimate is low: 224 attitudes x 5 betas x 2 environments is 2,240 flux
evaluations, about 49 s on one core by my timing, against their 22 s for the whole case.

Both are 40 to 100 times faster than today. I do not think 25 s against 45 s should
decide anything. What should decide is whether the numbers respond correctly to a
geometry edit.

## A.6 Experiments made for this round

All with throwaway scripts outside the repository; nothing was written into it except my
own council files.

| Check | Result |
|---|---|
| Gemini example graph: totals | 16 nodes, 20 conductors, 38 surfaces; 6.100 kg; 4834.74 J/K; all limits equal to `payload.LIMITS`. Correct |
| Gemini example graph: conductors against the present code | 15 exact; 5 rounded, off by 8e-6 to 3e-5 W/K |
| View factor between `stbd_outer` and gemini's `plate_exposed` | 0.24 one way, 0.18 the other (closed form); ignored by `exposure: exterior` |
| `r2_fable_baseline_graph.json` with `r2_fable_study.json`: all five geometry variants traced | zero back-side hits; surface areas identical to round 1; 6.100000 kg; 4834.74 J/K; 50.00 / 11.11 / 27.78 W |
| The copy-and-edit second configuration of C.3.10 (two plate margins, larger footprint), traced on-facility | 42 surfaces, zero back-side hits. `plate_margin_xm` sees space 0.69, `backstop_outer` 0.22, the wall 0.05. `backstop_outer` now sees the margin at 0.18 and the deck at 0.06 (was 0.23). Nothing was labelled; all of it is derived |
| What the outer faces see on-facility (traced) | `stbd_outer`: wall 0.752, deck 0.135, space 0.113. `port_outer`: deck 0.143, space 0.857. `backstop_outer`: deck 0.233 |
| **Environmental loads through the visibility map, end to end** (not done in round 1) | works; 0.11 s per attitude and beta. A face with a clear view gets exactly the present value (Jetson face: 0.912 W at beta 0, 9.392 W at beta +75, both models) |

And the experiment that matters most: the whole unified-geometry model against the
present model, same nodes, same conductors, same power, same old optical properties
(AZ-93 outside, black anodize inside), hot environment, 50 percent duty.

| Comparison | Beta 0 | Beta +75 |
|---|---|---|
| Payload alone in space (no surroundings): worst node difference | 1.1 K | 2.8 K |
| On-facility: unified minus present, visible camera orbit maximum | 58.6 -> 62.0 C (+3.4 K) | 62.6 -> 68.6 C (+6.0 K) |
| On-facility: unified minus present, Jetson orbit maximum | 56.7 -> 60.0 C (+3.3 K) | 70.2 -> 77.0 C (+6.9 K) |
| On-facility: worst node difference | 5.0 K | 8.9 K |
| On-facility: present model given the traced deck and wall fractions, visible camera maximum | 61.3 C | 65.3 C |
| On-facility: what then remains to the unified model, worst node | 1.7 K | 5.5 K |

So the geometric model runs **hotter** than the present one on-facility: about half of
the shift is the deck and wall view (the present deck fraction is a lower bound; a face
that sees 30 C deck instead of 3 K space runs warmer), and the rest, at high beta, is
sunlight that the present model scales down by the deck fraction (1.0 W on the Jetson
face) or spreads diffusely instead of onto the wall it hits (2.1 W on the starboard
kickplate). A second stand-in for "starboard blocked" (a 0.64 m wall 0.20 m away instead
of a 0.26 m wall at the deck edge) moved these numbers by about 1 K.

Two consequences. First, my round-1 regression thresholds were too optimistic (I wrote
"within 2 K"); they are corrected in C.16. Second, this is the real choice between the
two designs, and it is the owner's: **continuity with the present numbers, or a model
whose loads follow the rectangles.** It is the first open question (C.19).

## A.7 My position on each disputed point

| Point | Position |
|---|---|
| One graph file, or graph plus shared file | Two inputs. Graph file = payload hardware only (gemini's rule, adopted). One shared `study.json` = coatings, environment, surroundings, schedules, cases, numerics. Both designs have a second file; gemini's is `cases/default_cases.json` plus `coatings.py` |
| Surroundings and mission phase | Rectangles on boundary nodes, the same surface object as on the payload, in `study.json` under `surroundings`. Not fractions per direction. The graph's `mount` block gives the footprint and the conductance |
| Imaging-assembly pose | Gemini's form, adopted: `poses` map, operating pose written, `stowed` = rotation of group `imaging` |
| Sun and Earth loads | From the same ray-traced geometry (visibility map). Measured cost 8 to 11 s per geometry and 0.11 s per load case; measured effect up to 2.8 K with no surroundings at all |
| Cutouts | Gemini's `masked_by`, adopted. No `exposure`, no `openings` |
| Mass and heat capacity | Gemini's item list with `mass_kg` and `material`; I keep one extra form, `size_m` for a solid plate, so that a resized plate gets its mass from the tool |
| Conductors | Parts in series (mine). See A.3 point 5 |
| Coating exception | Same mechanism in both. I take gemini's names (`optical_override`, `reason`) and keep the baseline free of exceptions |
| Output layout and cache | `runs/<graph name>/`, replaced as a whole, no time stamp. Cache keyed by geometry hash in `.cache/` |
| Command line | `check`, `run`, `plot`, `heatflow`, `diff`, `fmt` |
| Regression | Exact where nothing changes (data; the whole case layer on the present network). Measured and explained where the method changes. C.16 |
| Code size and run time | About 5,300 lines of Python; about 45 s warm and 1.5 min after a geometry edit on 8 workers |

---

# Part B. What I changed in my design, and why

1. **Surroundings moved out of the graph file into `study.json`.** Gemini's rule is
   right: they are not payload hardware and they must be identical for every
   configuration. The graph keeps a small `mount` block (node, footprint, conductance
   per surroundings).
2. **`masked_by` replaces `cutouts`.** One source for each rectangle.
3. **`poses` replaces `mechanisms`;** surfaces are written in the operating pose.
4. **A top-level `power` table replaces `power_w` on nodes.**
5. **`fixed_optics` / `why` renamed to `optical_override` / `reason`.** No reason to
   differ.
6. **Coatings carry `min_temp_c`** (tape adhesive), reported after a solve.
7. **New commands and options:** `plot`; `heatflow` for any point; `--workers`;
   `--all-nodes`. Cache folder renamed `.cache/`.
8. **Resolved graph gains reference Sun and Earth loads per surface.**
9. **Regression plan rewritten around measurements.** New exact gate for the case
   layer. Thresholds for the method change replaced by the measured table of A.6.
10. **Estimates corrected.** Code about 5,300 lines (was 4,500). Run time about 45 s to
    1.5 min with the pool (was 3 to 5 min in one process).
11. **Dropped:** the `j_per_k` mass form, `mechanisms`, explicit cutout rectangles, the
    `deck_back` surface, per-node `power_w`, the `--coating` filter on `run`.
12. **Not changed, and why:** the unified ray trace and the visibility map (A.3 points
    1 to 3, A.6); spans instead of centre and size; conductor parts; one record per
    line with `fmt`; authored `view_xy`; three generic case kinds; the geometry tab.

---

# Part C. Revised proposal

## C.0 The design in one page

1. **Two inputs per run.** `graphs/<name>.json` is one payload configuration: nodes,
   masses, rectangles, conductors, power, limits, poses, mount. `study.json` is shared by
   all configurations: three coatings, hot and cold environment, the surroundings of each
   mission phase, power schedules, the kept cases. No size, connection or part name is in
   Python.
2. **One geometry, one ray trace.** Every radiating face, of the payload or of its
   surroundings, is an axis-aligned rectangle in the body frame. A ray that hits nothing
   has gone to space. No surface is labelled inside or outside; no opening is drawn.
3. **Sun and Earth loads from the same geometry.** A visibility map (per surface, the
   fraction of its area with a clear line of sight in each of 2000 directions) gives
   shading of sunlight and the obstructed view of the Earth.
4. **The resolved graph is the hand-off.** It lists every node, conductance, surface
   (area, what it sees, reference loads) and radiation link. The owner checks it, the
   viewer draws it, the solver runs it, `diff` compares two of them.
5. **The code knows no part names.** Limits, modes, poses, surroundings and chart panels
   come from the files.
6. **Small and fast.** About 5,300 lines in 30 modules replace 15,600. A full run is
   about a minute.

## C.1 Principles

- **P1. Data in files, physics in code.**
- **P2. Derived, not asserted.** If the rectangles determine something (what a face
  sees, whether it is shaded, how much area is hidden), the tool computes it and prints
  it. The author does not state it a second time.
- **P3. One mechanism per need.** One surface type, one way to cut a face
  (`masked_by`), one coating exception (`optical_override`), one conductor form (parts).
- **P4. Every derived number is printed** in the resolved graph and the viewer.
- **P5. Plain outputs.** No scores, rankings or verdict text.

## C.2 What lives where

| Thing | Where |
|---|---|
| Nodes, masses, materials, surfaces, conductors, switches | graph file |
| Power per mode (`power` table), temperature limits | graph file |
| Poses of the imaging group | graph file (`poses`) |
| Mount: which node, footprint, conductance to each surroundings | graph file (`mount`) |
| Drawing positions (`view_xy`) | graph file |
| Coatings: three, one absorptance and one emittance each, adhesive limit | `study.json` |
| Orbit, hot and cold environment | `study.json` |
| Surroundings per mission phase: deck, station stand-in, tray, their temperatures | `study.json` (`surroundings`) |
| Power schedules, duty values, cases, sweeps, attitudes, pose and surroundings per case | `study.json` |
| Numerical settings | `study.json` |
| Equations, solver, validation rules, chart style | Python |

## C.3 The graph file

JSON, standard library only. `thermal.py fmt` writes the canonical layout: one record
(material, power row, mass item, surface, conductor part) per line.

### C.3.1 Units, frame, names, provenance

- **Units.** SI, with the unit in the key (`_m`, `_kg`, `_w`, `_w_per_k`, `_j_per_k`,
  `_deg`). Temperatures in the files are deg C (`_c`); kelvin inside the model.
- **Body frame** (as `tcs/types.py`). +x stowed lens direction, +y outward normal of the
  starboard kickplate, +z aperture side. z = 0 is the face the payload stands on; x = 0
  and y = 0 are the centre lines of the envelope. On-facility in +XVV the body frame
  equals LVLH (+x ram, +y starboard, +z nadir).
- **Names.** Ids match `[a-z][a-z0-9_]*`. Node, surface and conductor ids are unique
  across the graph and the surroundings. Reserved: `space`, `mount`, `mount_footprint`,
  and the power mode `off` (0 W everywhere). Derived radiation links are named
  `rad:<a>:<b>`.
- **Provenance.** Any object may carry `tag` (GIVEN, DERIVED, VERIFIED, SNIPPET,
  ASSUMED, OPEN, as in `INPUTS.md`), `src` and `note`. A tag is required on every mass
  item, conductor part, surface, limit set, power row and boundary temperature.

### C.3.2 Top level

```json
{
  "schema": "tcs-graph/2",
  "name": "baseline",
  "description": "...",
  "frame": "Body frame, metres. +x = stowed lens direction ... Surfaces are written in the operating pose.",
  "totals": {"mass_kg": 6.1, "power_w": {"imaging": 50.0}, "tag": "GIVEN", "src": "INPUTS 3.2, 5.2"},
  "materials": { "al6061": {"cp_j_per_kg_k": 896.0, "k_w_per_m_k": 167.0, "rho_kg_per_m3": 2700.0, "tag": "VERIFIED"} },
  "poses": { ... },
  "power": [ ... ],
  "mount": { ... },
  "nodes": [ ... ],
  "conductors": [ ... ]
}
```

`totals` is not model input; validation compares it with the sums.

### C.3.3 Nodes and mass

```json
{"id": "kick_stbd", "label": "Starboard kickplate", "group": "structure", "view_xy": [11, 5],
 "mass": [
   {"what": "plate", "material": "al6061", "size_m": [0.2, 0.15, 0.0125], "tag": "GIVEN", "src": "INPUTS 3.2"},
   {"what": "quarter of the strap copper (0.29 kg)", "material": "copper", "mass_kg": 0.0725, "tag": "ASSUMED"},
   {"what": "quarter of fasteners and harness (0.30 kg)", "material": "fasteners", "mass_kg": 0.075, "tag": "ASSUMED"}
 ],
 "surfaces": [ ... ]}
```

- A mass item has a `material` and either `mass_kg` or, for a solid block, `size_m`
  (mass = density x volume). Heat capacity of the node = sum of mass x specific heat.
- Why keep `size_m` beside `mass_kg`: when a kickplate is resized, its mass must follow.
  With `mass_kg` alone the agent does that multiplication off the file and writes
  `1.0125`; nobody can check it. With `size_m` the tool does it, and a rule compares the
  two largest dimensions with the node's surfaces. It is used for the four plates only.
- `limits_c` is optional: any of `cold_survival`, `min_turn_on`, `hot_operating`. A node
  without limits has no `limits_c` (no nulls).
- `group` names a set of nodes (used by `poses` and for the colour in the drawing).
  `view_xy` is the node's cell in the drawing grid.

### C.3.4 Surfaces

A surface is one flat, one-sided, axis-aligned rectangle owned by a node.

```json
{"id": "port_outer", "normal": "-y", "x": [-0.1, 0.1], "y": -0.075, "z": [0.0, 0.15], "masked_by": ["jetson_outer"], "tag": "GIVEN", "src": "INPUTS 3.2"}
{"id": "jetson_outer", "normal": "-y", "x": [-0.05, 0.05], "y": -0.075, "z": [0.03, 0.12], "tag": "GIVEN", "src": "INPUTS 3.2"}
```

- Of `x`, `y`, `z`, one is a number (the plane) and two are `[low, high]` spans.
  `normal` is the emitting side. Spans rather than centre and size: faces that meet show
  the same number, a plate is lengthened by one edit, and there is no ordering rule to
  remember. The resolved graph prints centre, size and area.
- `masked_by` lists surfaces (or `mount_footprint`) that lie in the same plane inside
  this one. Their rectangles are removed from it. The tool tiles the rest; nobody tiles
  by hand. Move or resize the Jetson and the hole follows.
- `optical_override` (C.3.7) exempts the surface from the swept coating.
- **List every face that radiates**, inside or outside. **Do not list** a face in
  contact with another part. A thin plate with both faces exposed is two surfaces in one
  plane with opposite normals (the lens cover).
- There is no `exposure` field and there are no openings. Whether a face sees the sky,
  another part, the deck or the inside of the cavity is found by the ray trace and
  printed (`sees`, C.6).
- A node without surfaces is allowed (EPS, end fitting, the kickplate under the Jetson)
  and is listed in the validation report.

### C.3.5 Poses

```json
"poses": {
  "operating": {"note": "as written: lens fronts face +z"},
  "stowed": {"group": "imaging", "axis": "y", "pivot_m": [0.00625, 0.0, 0.075], "angle_deg": 90.0}
}
```

A pose with a `group` turns every surface of the nodes in that group about the pivot
(right-handed angle about the axis) before the ray trace. Conductors do not change with
pose (GIVEN). A case in `study.json` names its pose. Other angles need no code.

### C.3.6 Power and limits

```json
"power": [
  {"node": "vis_camera",   "w": {"imaging": 5.0}, "tag": "GIVEN", "src": "INPUTS 5.2"},
  {"node": "swir_camera",  "w": {"imaging": 5.0}, "tag": "GIVEN", "src": "INPUTS 5.2"},
  {"node": "motor_stator", "w": {"imaging": 10.0}, "tag": "GIVEN", "src": "INPUTS 5.2 (0 W while holding)"},
  {"node": "jetson",       "w": {"imaging": 25.0, "idle": 10.0, "heater": 25.0}, "tag": "GIVEN", "src": "INPUTS 5.2, 2.2"},
  {"node": "eps",          "w": {"imaging": 5.0, "idle": 1.1111111, "heater": 2.7777778}, "tag": "DERIVED", "note": "1/9 of the power delivered to the others in the same mode"}
]
```

A mode is any name used in a `w` map. A node not listed for a mode dissipates 0 W in it.
The code knows no mode name except `off`. Schedules in `study.json` say which mode
applies when.

### C.3.7 Coatings and the exception

Every surface without `optical_override` takes the swept coating, inside and outside.
The example graph has no exception on any payload surface (the brief's default
reading). A surface that cannot carry the coating says so in place:

```json
{"id": "vis_front", "normal": "+z", "x": [-0.0114745, 0.0239745], "y": [-0.0427245, -0.0072755], "z": 0.135, "tag": "ASSUMED",
 "optical_override": {"absorptance": 0.05, "emittance": 0.88, "reason": "lens glass cannot be coated", "tag": "ASSUMED"}}
```

(The glass values are placeholders.) `reason` is required. The exception shows in four
places: the line in the graph file; the first table of the validation report (surface,
node, area, share of the radiating area, reason); `finish: "override"` in the resolved
graph; a hatched fill in the geometry drawing and a marker on the node. Every surface of
the surroundings must carry an override (the deck is not ours to coat).

### C.3.8 Mount

```json
"mount": {"node": "plate",
          "footprint": {"id": "mount_footprint", "x": [-0.1, 0.1], "y": [-0.075, 0.075], "z": 0.0, "tag": "GIVEN", "src": "INPUTS 3.2"},
          "g_w_per_k": {"on_facility": 0.05, "off_facility_tray": 1.0, "tag": "ASSUMED", "src": "research/conduction_network.md"}}
```

- `footprint` is the rectangle of the mount plane that the payload covers. The deck and
  the tray name it in `masked_by`, so they have a hole where the payload stands. A
  payload with an exposed plate margin has a larger footprint: one edit, here.
- `g_w_per_k` gives the conductance from `node` to the mount node of each surroundings
  that has one (`mount_to` in `study.json`). The derived conductor is named `mount`. A
  surroundings without `mount_to` (payload alone in space) has an adiabatic mount.

### C.3.9 Conductors

```json
{"id": "strap_camera", "a": "end_fitting", "b": "backstop", "parts": [
   {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.2, "tag": "GIVEN", "src": "INPUTS 4"},
   {"what": "bolted end fitting on the backstop", "g_w_per_k": 0.8, "tag": "ASSUMED"}]}
{"id": "backstop_port", "a": "backstop", "b": "kick_port_rest", "parts": [
   {"what": "M4 bolt", "g_w_per_k": 0.6, "count": 2, "tag": "ASSUMED", "src": "INPUTS 4, 8A.3"},
   {"what": "backstop, centre to joint", "material": "al6061", "section_m": [0.0125, 0.15], "length_m": 0.0625, "tag": "DERIVED"},
   {"what": "kickplate, centre to -x end", "material": "al6061", "section_m": [0.0125, 0.15], "length_m": 0.1, "tag": "DERIVED"}]}
```

- `parts` are in series. A part is a conductance (`g_w_per_k`) or a bar (`material`,
  `section_m`, `length_m`: k A / L). `count` puts identical parts in parallel. These two
  examples give 0.160000 and 0.739483 W/K, as the present code.
- Why not one number: see A.3 point 5. "Fit a 0.5 W/K strap" is an edit to the line
  that says "strap rating"; the joint stays; the result (0.31 W/K) is printed in the
  resolved graph. A thicker kickplate changes `section_m` and the bolts stay.
- One value per conductor, no bands. Heat flow is positive from `a` to `b`.
- A conductor has either `parts` or `switch` (C.5).

### C.3.10 A second configuration is a copy and a few edits

"0.03 m^2 of exposed plate (a 0.1 m margin at each x end) and a 0.5 W/K camera strap":

```diff
-  "name": "baseline",
+  "name": "plate03_strap05",
 ...
-  "mount": {"node": "plate", "footprint": {"id": "mount_footprint", "x": [-0.1, 0.1], "y": [-0.075, 0.075], "z": 0.0, ...
+  "mount": {"node": "plate", "footprint": {"id": "mount_footprint", "x": [-0.2, 0.2], "y": [-0.075, 0.075], "z": 0.0, ...
 ...
        {"id": "plate_floor", "normal": "+z", "x": [-0.0875, 0.1], "y": [-0.0625, 0.0625], "z": 0.0, "tag": "GIVEN"},
+       {"id": "plate_margin_xp", "normal": "+z", "x": [0.1, 0.2],   "y": [-0.075, 0.075], "z": 0.0, "tag": "ASSUMED"},
+       {"id": "plate_margin_xm", "normal": "+z", "x": [-0.2, -0.1], "y": [-0.075, 0.075], "z": 0.0, "tag": "ASSUMED"}
 ...
-       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.2, "tag": "GIVEN", "src": "INPUTS 4"},
+       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.5, "tag": "ASSUMED", "note": "larger strap model"},
```

Four changed records (plus the plate's mass item if the plate gets heavier). What the new
margins see is derived; I traced this configuration (A.6): the wake-side margin sees the
sky at 0.69 and the backstop at 0.22, and the ram-side margin sees a little of the
cavity through the +x opening. If the agent forgets the footprint, the run stops:
"plate_margin_xp and deck lie in the same plane, face the same way and overlap by
0.0150 m^2".

## C.4 Radiation and environment from the geometry

### C.4.1 Method

For one variant (payload + one surroundings + one pose):

1. **Patches.** Each surface becomes one patch, or several around its masks
   (`geometry/rects.py`). Surfaces of the posed group are rotated.
2. **View factors.** The present Monte Carlo ray caster sends 200,000 cosine-weighted
   rays from every surface. First hit on the front of a patch: tallied to that surface.
   No hit: tallied to `space`. First hit on the back of a patch: a geometry error
   (C.7, rule G5). Result: the matrix F over all surfaces plus space.
3. **Infrared exchange.** Gebhart factors from F and the emittances, as today, with
   space black at 3 K, condensed to node-to-node links. Once per coating (three small
   linear solves). There is no separate exterior model: an outer face that sees only
   sky gets `emittance x area` to space by itself.
4. **Visibility map.** For every surface and each of 2000 directions spread evenly over
   the sphere: the fraction of the surface from which a ray in that direction escapes.
   Deterministic (a 6 x 6 point grid per patch).
5. **Incident flux** per surface and time (`cases/envload.py` with `tcs/env.py`): direct
   Sun = S x cosine x visibility toward the Sun, zero in eclipse; Earth infrared and
   albedo = the present sums over the visible Earth cap, each element weighted by the
   visibility toward it. With visibility 1 this is exactly today's `face_fluxes`.
6. **Absorption with reflections.** A surface absorbs its absorptance times what lands
   on it; the rest leaves diffusely and is distributed with the Gebhart factors of that
   band (solar band built with absorptances, infrared band with emittances). What
   reaches space is lost.

### C.4.2 Why this and not the present split

| Present model, kept by gemini | Proposal |
|---|---|
| author labels each face exterior or cavity | found by the trace |
| author draws openings; cavity must close | none; a miss is space |
| sunlight through an opening spread diffusely | lands on the faces it hits, then reflects diffusely |
| deck view from a strip formula (lower bound) | the deck is a rectangle |
| station blockage as a fraction per direction | a rectangle of a boundary node |
| all fluxes scaled by the space share | visibility per direction |
| reserved boundary names and 320 lines of boundary code | none |

A single sky fraction per surface would be 20 lines instead of 150, but it is wrong for
every cavity face: the inner face of the port kickplate has its normal toward starboard
and would be given sunlight from starboard, through the starboard kickplate. The
visibility map is the smallest thing that is right, and it is now measured: 8 to 11 s
per geometry (cached), 0.11 s per load case, and exact agreement with `face_fluxes` on
unobstructed faces.

What it costs: a new baseline. The numbers move (A.6), mostly upward on-facility, and
the owner has to accept that. The independent review in `core_breakdown.html` names the
diffuse aperture treatment and the missing cutout helper as the geometry weaknesses of
the present core; this removes both.

### C.4.3 Changes to the kept physics core

| Module | Verdict | Change |
|---|---|---|
| `tcs/solve.py`, `tcs/network.py` | keep | none |
| `tcs/radiation.py` | keep, extend | `view_factors` takes a `space_name`: misses are tallied to that passive surface; back-side hits are returned per surface. One random stream per surface (seed and surface name), so an edit does not change the noise of unrelated factors. Reciprocity imposed with weights of rays per unit area (space has weight 0). `_cast` made public as `first_hits`. `gebhart`, `radiation_links`, closed forms: unchanged |
| `tcs/env.py` | keep, extend | the `ENV_*` constants and pair tables leave the code (the two sets used are in `study.json`; the tables are in `research/orbital_heating.md`). `face_fluxes` takes two optional visibility arrays; omitted, the result is bit-for-bit today's. `_sun_lvlh` and `_earth_cap` made public |
| `tcs/types.py` | keep, trim | remove `Level`, `Band`, `Corner`, `FinishState`, `Finish`, `Optical` |
| `tcs/finishes.py` | delete | coatings are in `study.json` |

Stated simplifications that remain: diffuse, gray surfaces in two bands (silver Teflon
is largely specular); one temperature per node; a diffuse Earth; shadow edges resolved
to about 4 deg and to one sixth of a patch edge.

## C.5 Nonlinear elements

**Decision (same as gemini): an optional switched conductor; none in the baseline.**

```json
{"id": "heat_pipe", "a": "kick_port_jetson", "b": "kick_stbd",
 "switch": {"g_on_w_per_k": 0.37, "g_off_w_per_k": 0.016, "on_above_c": 2.0, "off_below_c": -2.0,
            "sense": "colder_end", "q_max_w": 10.0, "starts_on": false, "tag": "ASSUMED", "src": "INPUTS 8A.5"}}
```

The fields map onto the existing `ThermalSwitch`, which the kept solver integrates. Every
kept case is a transient or a repeating orbit, so nothing else is needed. Left out:
enumeration of steady branches and any "which branch" report; a steady state is used
only as a starting guess with each switch in its `starts_on` state.

## C.6 The resolved graph

One file per variant used by the study, plus the full surface matrix as CSV:

```
runs/<graph>/resolved/on_facility__operating.json
runs/<graph>/resolved/on_facility__operating.view_factors.csv
```

```json
{
  "schema": "tcs-resolved/2",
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
     "sees": {"station_wall": 0.752, "deck": 0.135, "space": 0.113},
     "sky_from_visibility": 0.112, "earth_view_xvv": 0.09},
    {"id": "port_outer", "node": "kick_port_rest", "normal": [0, -1, 0], "center_m": [0.0, -0.075, 0.075], "size_m": [0.2, 0.15],
     "area_m2": 0.021, "masked_m2": 0.009, "finish": "swept", "back_hit": 0.0,
     "sees": {"space": 0.857, "deck": 0.143},
     "sky_from_visibility": 0.857, "earth_view_xvv": 0.294}
  ],
  "radiation": [
    {"id": "rad:kick_stbd:space", "a": "kick_stbd", "b": "space",
     "ea_m2": {"az93": 0.0101, "silver_teflon_10mil": 0.0096, "silver_teflon_5mil": 0.009},
     "g300_w_per_k": {"az93": 0.062, "silver_teflon_10mil": 0.059, "silver_teflon_5mil": 0.055}}
  ],
  "reference_loads_w": [
    {"env": "hot", "attitude": "XVV_POS", "beta_deg": 0, "surface": "port_outer",
     "incident": {"solar": 0.0, "albedo": 0.975, "earth_ir": 1.69},
     "absorbed": {"az93": 1.69, "silver_teflon_10mil": 1.53, "silver_teflon_5mil": 1.41}}
  ],
  "checks": {"row_sum_error": 1.1e-16, "reciprocity_error": 6.0e-11, "largest_move_from_raw": 0.0015, "sky_agreement": 0.0045}
}
```

(Real numbers from the prototype: totals, the two node values, the conductors, both
`sees` lists, the incident loads on `port_outer`. Illustrative: the node area, the
`radiation` entry, the `absorbed` loads, `sky_from_visibility` and `earth_view_xvv` of
`stbd_outer`.)

Content rules:

- `sees`: every target with a view factor of 0.001 or more, largest first, and always
  `space`. This is the line the owner reads to check a face.
- `earth_view_xvv`: the obstructed Earth view factor in +XVV. Checked references are
  0.891 for a clear nadir face and 0.294 for a clear side face (`INPUTS.md` 8A.2).
- `g300_w_per_k`: the link linearized at 300 K (`4 sigma T^3 x ea`), to compare with
  conductors.
- `reference_loads_w`: orbit-mean incident Sun, albedo and Earth infrared per surface,
  and absorbed per coating, for the hot set in +XVV at beta 0 and +75 (the points are
  listed in `study.json`).
- No time stamp, no cache-hit flag: the same inputs give the same bytes.

How the owner uses it: read `totals` and `checks`; scan `surfaces` for area and `sees`;
and run `thermal.py diff` between two configurations, which prints only what changed.

## C.7 Validation

Each finding has a rule id, a severity (ERROR stops the run, WARN, INFO), the object id
and a sentence that says what to do. Output: `runs/<graph>/validation.md` and the same
list in the viewer. Rules are plain functions returning findings.

| Id | Rule | Severity |
|---|---|---|
| S1 | JSON parses; no key twice in one object | ERROR |
| S2 | No unknown key; required keys present; types right | ERROR |
| S3 | Ids well formed and unique; reserved names not used | ERROR |
| S4 | Every reference resolves: conductor ends, materials, `masked_by`, `power` nodes, pose group, `mount.node`; and from `study.json`: poses, surroundings, modes, `mount_to` | ERROR |
| S5 | Ranges: mass, conductance, lengths > 0; absorptance and emittance in [0, 1]; temperatures above -273.15 C; `cold_survival <= min_turn_on < hot_operating`; switch `off_below_c <= on_above_c` | ERROR |
| S6 | Tags present and valid where required; `optical_override` has `reason` | ERROR |
| S7 | Conductance above 100 W/K (unit slip?); two conductors between the same pair | WARN |
| S8 | File not in canonical layout | WARN |
| T1 | Node with no conductor and no surface | ERROR |
| T2 | Diffusion node with no mass item | ERROR |
| T3 | Every diffusion node reaches space or a boundary node through links that carry heat (per variant; the present `network.validate`) | ERROR |
| T4 | Node with no surface; node tied to the rest by radiation only | INFO |
| M1 | Sum of masses against `totals.mass_kg`: more than 1 percent off | WARN |
| M2 | Sum of power per mode against `totals.power_w`: more than 1 percent off | WARN |
| M3 | A `size_m` mass item whose two largest dimensions match no surface of the node | WARN |
| M4 | `mount.g_w_per_k` has no entry for a surroundings with `mount_to`, or an entry for none | ERROR |
| G1 | Surface well formed: one plane, two spans, `low < high`, normal along the plane axis | ERROR |
| G2 | A mask lies in the plane of its surface and inside it, in every pose used; masks of one surface do not overlap | ERROR |
| G3 | Two surfaces in one plane, facing the same way, overlap (after masks) | ERROR |
| G4 | Coordinate beyond +/- 5 m; area below 1e-6 m^2 | WARN |
| G5 | More than 0.1 percent of the rays of a surface first hit the back of another surface. The message names both: "add a mask, add the missing face, or remove a contact face" | ERROR |
| G6 | View-factor rows sum to 1 and are reciprocal; the correction moved a factor by more than 0.01 | ERROR / WARN |
| G7 | Sky fraction from the visibility map and escape fraction from the trace differ by more than 0.01 | WARN |
| O1 | Table of surfaces with `optical_override`: node, area, share, reason | INFO, printed first |
| O2 | A surface of the surroundings without `optical_override` | ERROR |
| P1 | Count of values by tag; list of every ASSUMED and OPEN value | INFO |
| P2 | `src` names an `INPUTS.md` section that does not exist | WARN |
| E1 | After a solve: energy balance off by more than 0.1 percent of the load | ERROR |
| E2 | A repeating orbit did not converge | ERROR on that row; the row is kept and flagged |
| E3 | Environmental bookkeeping: absorbed plus lost equals incident, per band | ERROR |
| E4 | A solved temperature outside 3 K to 1000 K | ERROR |
| E5 | A node with coated surfaces below the coating's `min_temp_c` | INFO: coating, node, lowest temperature, case |

G5 with G3 is what makes derived geometry safe. A contact face listed by mistake, a
forgotten mask, a part moved into another, a plate with one face missing: each puts some
surface in view of a back side, or overlaps another in its plane.

When it runs: S, T, M, O, P and G1 to G4 on every command that loads a graph (under a
second). G5 to G7 when a geometry is traced (`check`, `run`, `diff`; cached). E after
solving. `run` does not solve a graph with an ERROR.

## C.8 The interactive view

`runs/<graph>/view.html`: one self-contained file. Data in a
`<script type="application/json">` block; plain HTML, CSS, inline SVG and about 500 lines
of dependency-free JavaScript from `report/view_template.html`. No server, no CDN.
Selectors at the top: variant (surroundings and pose) and coating.

1. **Graph tab.** Nodes as boxes on a fixed grid at their `view_xy` (a node without one
   goes to a spare row and is reported). Authored positions, because the owner compares
   the picture between iterations and it must not move. The example is laid out like the
   hardware: port left, starboard right, imaging group in the middle, plate below,
   surroundings at the edge, space as a band at the top.
   - Conductors: solid, width by log of W/K, value on the line; a switch symbol on a
     switched one.
   - Radiation links: dashed, width by `g300_w_per_k`. A slider hides links below a
     threshold (default 2 percent of the larger node's total coupling); two checkboxes
     hide conductors or radiation. Clicking a node shows all of its links.
   - Boundary nodes hatched; markers for power, limits, optical override.
2. **Geometry tab.** Three orthographic views and one isometric view of every rectangle
   of the selected variant, coloured by node, masks cut out, overrides hatched. Hover
   highlights the surface in all views.
3. **Tables tab.** Nodes, conductors, surfaces, radiation links; sortable.
4. **Validation tab.** The findings.

A click opens a side panel: on a node, its mass items with tags, heat capacity, power by
mode, limits, surfaces (area, finish, `sees`) and all links; on a conductor, its parts
and the series result; on a radiation link, `ea_m2` and `g300_w_per_k` per coating and
the surface pairs that contribute most; on a surface, spans, area, masks, finish, `sees`,
reference loads.

**The heat-flow map reuses the page.** `runs/<graph>/heatflow/<case>__<point>.html` is
the same template with one more data block (temperatures and watts, three coatings). The
graph tab then draws an arrow with watts on every link (width by watts), fills nodes by
temperature with a colour bar, and shows power and absorbed environmental heat as arrows
into the node. The tables tab gains the flow table: every conductor, every radiation
link, and per surface the absorbed Sun, albedo and Earth infrared and the net heat to
space; orbit mean, minimum and maximum. The same table goes to
`tables/flows_<case>__<point>.csv`. Clicking a node shows its heat budget.

Left out of the viewer: dragging nodes, pan and zoom, SVG download. They are easy to add
and none is needed to inspect 16 nodes.

## C.9 The study file and the cases

See `r2_fable_study.json`: `coatings`, `orbit`, `environments`, `space_temp_k`,
`guideline_c`, `surroundings`, `numerics`, `schedules`, `cases`, `bars`, `heatflow`.

**Coatings.**

```json
{"id": "az93", "label": "AZ-93", "absorptance": 0.16, "emittance": 0.91, "tag": "VERIFIED", "src": "INPUTS 8A.1", "note": "6-month value; upper value 0.18"},
{"id": "silver_teflon_10mil", "label": "Silver Teflon 10 mil", "absorptance": 0.1, "emittance": 0.85, "min_temp_c": -40.0, ...},
{"id": "silver_teflon_5mil", "label": "Silver Teflon 5 mil", "absorptance": 0.09, "emittance": 0.78, "min_temp_c": -40.0, ...}
```

**Surroundings.** A map from a phase name to nodes that carry surfaces, the same surface
object as in the graph file.

```json
"on_facility": {"description": "Bolted to the TAMU-SPIRIT carrier on ELC-3 ...", "mount_to": "facility",
 "nodes": [
   {"id": "facility", "label": "Carrier deck", "kind": "boundary", "view_xy": [6, 10], "temp_c": {"hot": 30.0, "cold": 0.0, "tag": "GIVEN", "src": "INPUTS 2.2"},
    "surfaces": [
      {"id": "deck", "normal": "+z", "x": [-0.225, 0.225], "y": [-0.12, 0.12], "z": 0.0, "masked_by": ["mount_footprint"], "optical_override": {"absorptance": 1.0, "emittance": 1.0, "reason": "not a payload surface; black as in the present model", "tag": "ASSUMED"}, "tag": "SNIPPET"}
    ]},
   {"id": "station", "label": "Station structure, starboard", "kind": "boundary", "view_xy": [13, 5], "temp_c": {"hot": 50.0, "cold": -50.0, "tag": "ASSUMED"},
    "surfaces": [
      {"id": "station_wall", "normal": "-y", "x": [-0.13, 0.13], "y": 0.12, "z": [0.0, 0.2], "optical_override": {...}, "tag": "ASSUMED", "note": "stand-in for 'starboard blocked' ..."}
    ]}
 ]},
"off_facility_free": {"description": "... payload alone in space ...", "nodes": []},
"off_facility_tray": {"mount_to": "tray", "nodes": [ {"id": "tray", "kind": "diffusion", "heat_capacity_j_per_k": 18000.0, "surfaces": [ tray_top (masked by mount_footprint), tray_bottom ]} ]}
```

- A boundary node has `temp_c`, one value per environment set. A diffusion node of the
  surroundings has `heat_capacity_j_per_k`.
- "Starboard blocked" is known only as a statement. The wall is a stand-in sized so that
  the starboard kickplate sees it with a view factor of 0.75, the number the present
  model assumes. It is tagged ASSUMED and is an owner question. Its shape matters by
  about 1 K (A.6).
- Space is implicit, at `space_temp_k`.

**Schedules.** Two kinds: `constant` (one mode all the time) and `noon_window` (`on_mode`
for `duty x period`, one window centred on orbit noon, clipped to the sunlit arc;
`off_mode` otherwise).

**Case kinds.** Three functions, chosen by `if / elif` on an enum:

| Kind | What it does | Cases |
|---|---|---|
| `cyclic_sweep` | a repeating-orbit solve at every beta and, if listed, every duty; per coating | (a) `a_hot`, `a_cold`; (b) `b_duty`; `d_unpowered` |
| `attitude_survey` | steady state of the orbit-mean loads for 24 axis-aligned attitudes x the listed betas, then a repeating orbit at the coldest and the warmest point; per coating | (c) `c_off`, `c_off_tray` |
| `transient` | starts from a point of another case (its end state, or a uniform temperature) and applies a schedule for a duration | (c) `c_cooldown`; (d) `d_power_on`, `d_startup` |

Why three kinds and not gemini's four case modules: cases (a), (b) and the installed
unpowered case are the same computation with a different sweep list; four modules would
repeat it. The owner's four cases are the nine entries of `cases`, each with a title.

A point of another case is named by value (`{"duty": 0.0, "beta_deg": 75}`) or picked by
margin: `min_hot_margin` is the point with the smallest `hot_operating - T_max` over all
nodes that have the limit; `min_cold_margin` likewise with `cold_survival`. That is the
definition of "governing"; no node name appears in the study file or the code.

Numerical settings stay at the present values (30 s steps, 0.02 K, 360 flux samples,
72 h cooldown, 24 h power-on) so that old and new numbers can be compared.

## C.10 Charts

matplotlib (`Figure` directly, no `pyplot`), PNG at 150 dpi. One colour per coating
everywhere, from the Okabe-Ito set: AZ-93 blue `#0072b2`, 10 mil orange `#e69f00`, 5 mil
green `#009e73`. No text that judges. Panels: the nodes that have a limit, in graph-file
order (8 in the baseline, 2 x 4); `--all-nodes` gives all. Charts are drawn from the
tables on disk, never from solver objects, so `plot` can redraw them.

**(a) Temperature against time** -- `charts/time_<case>__<point>.png`; one per entry of
a case's `time_charts` and one per `transient` case.
x: minutes from orbit noon (one orbit) or hours (transient). y: deg C. Three lines, one
per coating. In each panel the node's own limits (`hot_operating` solid red,
`cold_survival` solid blue, `min_turn_on` dashed blue) and the Aegis guideline as grey
dotted lines. Eclipse as a grey band; the `on_mode` window as a bar on the top edge.

**(b) Orbit minimum and maximum against the swept variable** --
`charts/sweep_<case>.png`; for the duty sweep one file per beta
(`sweep_b_duty__beta+75.png`).
x: beta in deg, or duty in percent with a dotted vertical line where the window meets
the sunlit arc. y: deg C. Per coating two lines: orbit maximum solid, orbit minimum
dashed. Limit lines as in (a). For an attitude survey the solid line is the warmest
attitude's maximum and the dashed line the coldest attitude's minimum.

**(c) Coating comparison bars** -- `charts/bars_<id>.png`, one per entry of `bars`
(`on_facility`, `unpowered`).
Two panels with separate scales: highest orbit maximum over the entry's `hot_cases`, and
lowest orbit minimum over its `cold_cases`. x: the nodes with a limit. Three bars per
node, value printed, the node's limit as a black tick across its bars. (Gemini's single
range bar from coldest to hottest would span 160 K and hide the 2 to 5 K between
coatings, which is what this chart is for.)

**(d) Heat-flow map** -- C.8. One per entry of `heatflow`; any other point on demand.

A run of the example writes 7 time charts, 8 sweep charts, 2 bar charts and 3 heat-flow
pages.

## C.11 Output per run, run time, caching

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
- **Separate and comparable.** The folder is named after the graph's `name`; a run
  replaces it as a whole (written beside it, then renamed). No time stamp: a changed
  design is a new graph file with a new name, so the folder name already identifies the
  configuration, and `run.json` records the hashes. Every graph runs the same
  `study.json`, so the tables of two runs have the same rows and `diff` subtracts them.
  `--out` writes elsewhere when wanted.
- **Cache.** Key: hash of the patch list of the variant (after pose and masks, rounded
  to 1e-9 m), ray count, seed, visibility settings and a version number of the trace
  code. Stored as `.npz`, no pickle. Masses, conductors, power, limits and coatings are
  not in the key, so most edits re-use it. Editing the payload geometry re-traces the
  four variants; editing a surroundings re-traces only the variants that use it.
- **Run time** (measured pieces: A.5). Per variant 26 to 35 s trace and 8 to 11 s
  visibility; about 200 repeating orbits at 0.34 to 0.7 s; 240 load cases at 0.11 s;
  720 steady solves at 1 ms; nine long transients; charts.

  | | 1 worker | 8 workers |
  |---|---|---|
  | `check`, geometry unchanged | < 1 s | < 1 s |
  | `check`, geometry changed | about 3 min | about 45 s |
  | `run`, geometry unchanged | about 2.5 min | about 45 s |
  | `run`, geometry changed | about 5.5 min | about 1.5 min |
  | `run --quick` (20,000 rays, 500 directions, three betas, three duties) | about 1 min | about 20 s |

  These are estimates added up from the measured pieces, not timings of a finished tool.

  The pool is a `ProcessPoolExecutor` over pure work items (one variant to trace; one
  case, coating and sweep point to solve). Results do not depend on the worker count.

## C.12 Command line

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

Common options: `--study FILE` (default `study.json`), `--out DIR` (default `runs/`),
`--workers N` (default: the smaller of 8 and the core count; 1 runs in-process),
`--no-cache`.

## C.13 Directory and module layout

```
thermal_coating_study/
  README.md  INPUTS.md  study.json  thermal.py  pytest.ini  .gitignore
  graphs/
    README.md                 schema reference (C.3) and the agent rules (C.14)
    baseline.json
  tcs/
    types.py   env.py   radiation.py   network.py   solve.py        physics core
    graph/
      schema.py        data classes of the graph file and of surfaces (shared with study)   250
      load.py          JSON to data classes; strict keys; duplicate keys; deg C to K        250
      fmt.py           canonical writer                                                     100
      derive.py        heat capacity from mass items; conductance from parts                100
      validate.py      rules S, T, M, O, P                                                  300
      resolved.py      data classes and JSON of the resolved graph                          200
      resolve.py       graph + surroundings + pose + coatings -> resolved graph             250
      diff.py          differences of graphs, resolved graphs, summaries                    250
    geometry/
      rects.py         spans to patches; mask tiling; pose rotation; merge of surroundings  200
      trace.py         view factors with space, through the cache                           120
      visibility.py    direction set and visibility map                                     150
      cache.py         geometry key; npz read and write                                     100
      checks.py        rules G                                                              150
    cases/
      study.py         data classes and loader of study.json                                250
      schedule.py      schedule + orbit -> power per node against time                      120
      envload.py       resolved graph + orbit + attitude -> absorbed load per node          220
      assemble.py      resolved graph + coating + loads -> Network and LoadSchedule         150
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
      view_template.html                                                              (about 600)
      validation_md.py findings to validation.md                                            120
    cli.py             the six commands                                                     250
  tests/
  research/            unchanged
  archive/2026-11_design_study/   RESULTS.md, results/, core_breakdown.html
  runs/  .cache/       generated, ignored by git
```

About 5,300 lines of new Python at these targets (docstrings are a third of that under
the project rules), no module above 300, against 15,561 deleted.

| Present file | Lines | Fate |
|---|---|---|
| `tcs/types.py` | 488 | keep, trim |
| `tcs/env.py` | 406 | keep, extend |
| `tcs/radiation.py` | 490 | keep, extend |
| `tcs/network.py`, `tcs/solve.py` | 569, 585 | keep unchanged |
| `tcs/finishes.py` | 278 | delete; `coatings` in `study.json` |
| `tcs/payload.py` | 1,424 | delete; content is `graphs/baseline.json` |
| `tcs/boundaries.py` | 1,396 | delete; surroundings are `study.json` content; `summarize`, `heat_flows`, `energy_check` re-homed in `cases/results.py` without node names |
| `tcs/studies.py` | 3,319 | delete; three case kinds |
| `tcs/design_search.py` | 1,025 | delete |
| `tcs/duty_cycle.py` | 1,897 | delete; the duty sweep is a `cyclic_sweep` with a `duty` list |
| `tcs/plots.py` | 5,051 | delete; three chart modules and one template |
| `run_study.py` | 1,171 | delete; `thermal.py` and `tcs/cli.py` |

Conventions as today: SI, kelvin inside, ASCII, full annotations under mypy strict,
docstrings everywhere, `@dataclass(slots=True)`, no `**kwargs`, no dispatch tables, 100
columns. Everything below `cli.py` is pure except `geometry/cache.py`, `report/*`, the
loaders and the pool in `runner.py`.

## C.14 The agent edit workflow

Rules for the agent (in `graphs/README.md`):

1. Never edit `baseline.json` for a design change. Copy it, change `name` and
   `description`, edit the copy. Never edit `study.json` for a design change.
2. Change records, not results: use `size_m`, bar parts, `count` and `masked_by` where
   they exist, so the tool does the arithmetic.
3. Every new or changed value gets a `tag`, and a `src` or a `note` that says why.
4. After every edit: `fmt`, then `check`. Fix every ERROR. For every WARN, fix it or say
   in the hand-over why it stands.
5. Hand over: the text diff of the graph file, the output of `diff` against the parent,
   and the path of `view.html`.

| Edit | Steps |
|---|---|
| **Resize a plate** | change the spans of its faces and edges; change `size_m` of its mass item; change `section_m` or `length_m` of bar parts that run through it; add or remove a face of a neighbour that became exposed or covered. M3 flags a mass not updated; G3 and G5 flag faces that overlap or show a back side |
| **Move or resize a part set into a face** (Jetson, motor, lens front) | change the spans of that part's surface. The hole follows through `masked_by` |
| **Add a node** | add it with `mass`, its exposed `surfaces`, `view_xy`, optional `limits_c`; add a `power` row if it dissipates; add at least one conductor; add it to `masked_by` of a face it sits in. T1 and T2 stop an orphan or a massless node |
| **Delete a node** | remove the node, its `power` row, every conductor that names it and its id from every `masked_by` (S4 stops the run otherwise). M1 then reports the missing kilograms |
| **Change a link** | edit the part that changed (strap rating, bolt count) |
| **Add exposed plate area** | add the margin surfaces to the plate; enlarge `mount.footprint`; update the plate mass item |
| **Exempt a surface from the coating** | add `optical_override` with `reason` |

Owner review, in order:

1. The text diff of the graph file (a few lines, one record each).
2. `thermal.py diff parent child`. For C.3.10 it would read like: "plate: area 0.0234 ->
   0.0534 m^2; `strap_camera` 0.160 -> 0.308 W/K; deck: area 0.078 -> 0.048 m^2; new
   surface `plate_margin_xm`: sees space 0.69, backstop_outer 0.22, station_wall 0.05;
   `backstop_outer`: deck 0.233 -> 0.056, plate_margin_xm 0 -> 0.178; `cover_outer`: deck
   0.207 -> 0.066, plate_margin_xp 0 -> 0.143; radiation links of `plate`, `backstop` and
   `cover` changed (listed with old and new values)". (The areas, the strap value and
   the view factors are from a trace of this configuration; the wording is a sketch.)
3. `view.html`: geometry tab for placement, graph tab for links, validation tab for
   findings, exceptions and assumed values.
4. After `run`: the charts, and the last part of `diff`, which subtracts the parent's
   `summary.csv`.

## C.15 Tests

One test file per module. Kept apart from imports: `test_env.py`, `test_radiation.py`,
`test_network.py`, `test_solve.py`, the core part of `test_review_m1.py`. Deleted with
their modules: `test_finishes.py`, `test_payload.py`, `test_boundaries.py`,
`test_studies.py`, `test_plots.py`, `test_review_m2.py`.

| Area | Tests |
|---|---|
| `graph/load`, `validate` | the baseline loads clean; one test per rule, each made by one in-memory mutation of the baseline that must give exactly that finding |
| `graph/derive` | heat capacity; series, bar and count conductance against hand values; baseline totals (6.1 kg, 4834.74 J/K) |
| `graph/fmt` | `fmt` of a formatted file is the same bytes; load of the output equals the input |
| `geometry/rects` | area conserved by tiling; mask at an edge, at a corner, two masks; the stowed pose is the operating pose turned by 90 deg |
| `geometry/trace` | parallel and perpendicular rectangles against the closed forms in `radiation.py`; a convex box alone sees only space; rows sum to 1; same seed, same result; a far surface added does not change factors between near ones |
| `geometry/visibility` | no blocker: 1 in the front hemisphere; behind a large wall: sky fraction = 1 minus the closed-form view factor; agreement with the trace on the baseline |
| `cases/envload` | a convex box alone: absorbed load = absorptance x area x today's `face_fluxes`, exactly; bookkeeping closes (E3); no direct Sun on a face when a wall is between it and the Sun |
| `cases/schedule` | duty x period integrates to the right energy; clipping to the sunlit arc |
| `cases/*` | a two-node network with an analytic answer through each kind; point picking by margin; pool and serial give identical rows |
| `report/*` | each chart has one panel per requested node and the expected lines; the HTML holds the data block and no `http` reference |
| end to end | `run --quick --workers 1` on the baseline writes every expected file with no ERROR; `plot` on that folder reproduces the charts |
| golden | resolved graph of the baseline: areas, heat capacities, conductances to 1e-9; view factors and links inside the Monte Carlo band |

## C.16 Migration and regression

The old code stays untouched until the owner signs the regression report. New modules
live in new sub-packages, so both import side by side.

The brief asks that the example graph reproduce the present model at its nominal corner.
Part of the present model is method that decision 3 replaces. So the regression is split:
**exact where nothing changes, measured and explained where the method changes.**

Reference: `migration/export_legacy.py` (throwaway) runs the present code with
`finish_state = AGED` and `CORNER_NOMINAL` and writes `tests/data/legacy_reference.json`:
heat capacities, conductances, radiation links, environmental loads per node against
time, and node temperatures for four anchor cases (hot at beta 0 and +75, cold at beta
-45, off-facility at beta 0). The comparison graph `tests/data/legacy_baseline.json` is
`baseline.json` plus `optical_override` 0.70 / 0.855 on the surfaces that are black
anodize today.

| Gate | What is compared | Pass | Status |
|---|---|---|---|
| R1 data | heat capacities, conductances, power per mode, limits from the graph file against the present code | 1e-5 relative for heat capacity (masses written to 7 digits), 1e-9 for conductances | met by the example |
| R2 case layer | the new schedule, assemble, solve and summary code, fed the present model's links and environmental loads, against the present temperatures on the four anchors | 0.01 K | to build; proves everything that is not geometry |
| R3 radiation links | payload alone; new surfaces merged into the present model's radiosity groups (a few lines in the test) | every node-pair factor within 1 percent or 3e-5 m^2 | met: worst 2.6e-5 m^2 (0.9 percent) |
| R4 unobstructed loads | environmental load on every surface with a clear view | equal to the present value to 1e-6 relative | met for the faces checked (Jetson face 0.912 and 9.392 W) |
| R5 method report | payload alone, then on-facility: old and new temperature of every node, with the difference attributed | no pass number; the owner signs the table | measured, below |

R5 as measured in the prototype (hot, 50 percent duty, old optical properties):

| Step | Visible camera maximum, beta 0 / +75 | Jetson maximum, beta 0 / +75 |
|---|---|---|
| Present model | 58.6 / 62.6 C | 56.7 / 70.2 C |
| Present model with the traced deck and wall fractions | 61.3 / 65.3 C | 59.4 / 72.7 C |
| Unified model | 62.0 / 68.6 C | 60.0 / 77.0 C |

Attribution: first step = the deck seen at 0.13 to 0.23 instead of the lower-bound 0.11
to 0.19, and the wall at 0.75 of the hemisphere instead of 0.75 of what the deck leaves.
Second step = sunlight no longer scaled by the deck fraction (+1.0 W on the Jetson face
at beta +75) and the beam through the aperture landing on the starboard kickplate
(+2.1 W there) instead of being spread. With no surroundings at all the two models agree
within 1.1 K at beta 0 and 2.8 K at beta +75.

After the owner accepts R5: delete the old modules and their tests, delete `migration/`
except the report, move `RESULTS.md`, `results/` and `core_breakdown.html` to `archive/`,
update `README.md` and `INPUTS.md`, run the baseline, commit `graphs/baseline.json` and
`study.json`.

Order of building, tests green at each step: (1) `graph/` loader, derive, static
validation, `fmt`, the baseline file (R1); (2) `cases/` on a hand-fed resolved graph
(R2); (3) `geometry/` and the core extensions (R3); (4) `resolve`, `envload`, `diff`,
the viewer (R4, R5); (5) charts and heat-flow pages; (6) owner sign-off and switch over.

If the owner prefers continuity with the present numbers over derived loads (open
question 1), gemini's method is the one to build. I would then still keep steps 1, 2, 5
and the schema without `exposure` as far as possible, and record the three known
approximations (A.3 points 1 to 3) in `README.md`.

## C.17 The other files in the folder

| File | Fate |
|---|---|
| `INPUTS.md` | stays the record of what the owner stated and what research found. Edits: 8A.1 names the three candidates and their 6-month values; a short new section maps each section to `graphs/baseline.json` or `study.json`; "single source of truth for every input" becomes "source of every GIVEN and researched value; the numbers the model runs are in the graph and study files, each with a `src` that points here". Rule P2 keeps the pointers valid |
| `RESULTS.md` | archive. It reports the old study; the new tool writes charts and tables, and conclusions are the owner's |
| `results/` | archive `summary.json`, `figures/`, `tables/` (the tables are already deleted in the working tree) |
| `research/` | unchanged |
| `core_breakdown.html` | archive beside `RESULTS.md`; its points on cutouts, back-hit accounting, weighted reciprocity and traced sunlight are taken up; its solver proposals are not |
| `README.md` | rewritten: what the tool is, the six commands, the layout, the known simplifications |

## C.18 Deliberately left out

- Bands, corners, new-against-aged finishes; any finish other than the three coatings.
- `exposure` labels and `openings`.
- Fractions per body direction for surroundings; a partly transparent blocker.
- Non-rectangular or tilted surfaces in the file; lens fronts stay equal-area squares.
- Automatic contact detection and automatic footprints. `masked_by` and the footprint
  are written; validation proves the result.
- Explicit cutout rectangles (a hole that is not another surface). Not needed by the
  baseline; easy to add.
- Specular reflection; more than two wavelength bands.
- Neighbour payloads on the tray; a hot off-facility survey; 200 random attitudes.
- Jetson-as-eclipse-heater schedule, multi-window duty patterns, Jetson power search.
- A formula for the EPS loss (the watts per mode are numbers with the rule in `note`).
- Steady-branch enumeration for switches.
- Dragging, pan, zoom and SVG download in the viewer.
- Time-stamped run folders; a database of runs; a JSON copy of the validation report.
- Changes to the Newton iteration, switch event timing and the periodic solver.

## C.19 Open questions for the owner

1. **A new baseline, or continuity?** With loads derived from the rectangles, the hot
   on-facility temperatures come out 3 to 5 K higher at beta 0 and up to 9 K higher at
   beta +75 than in `RESULTS.md` (prototype numbers, C.16), for reasons that can each be
   named. Do you accept that, after reviewing the R5 table? The alternative keeps the
   present method (faces labelled exterior or cavity, openings, fractions) and the
   present numbers.
2. **Coating exceptions in the baseline.** (A) none: every surface takes the swept
   coating, as in my example. (B) hardware that cannot be coated: the two lens fronts,
   the underside of the Jetson board, the motor housing. (C) B plus a dark interior
   (cavity walls and imaging group) if stray light forbids white paint or tape there.
   For B and C, with what absorptance and emittance?
3. **The single 6-month value per coating.** I used 0.16, 0.10 and 0.09 with emittance
   0.91, 0.85 and 0.78. `INPUTS.md` also gives upper values 0.18, 0.11 and 0.10. Which?
4. **"Starboard blocked" as geometry.** It is now one black wall at the deck edge that
   the starboard kickplate sees at 0.75. Is that acceptable, or can you give rough sizes
   and distances of the real structure?
5. **Switched conductors.** Keep the element (unused in the baseline), or remove it?
6. **Off-facility scope.** 24 axis-aligned attitudes, cold environment, payload alone and
   on the tray. Keep the tray variant?
7. **Duty sweep chart.** Is chart (b) with duty on the x axis, one file per beta (-75,
   0, +75), what you want?

## C.20 Trade-offs I weighed (for round 3)

- **Derived geometry against labelled geometry.** Gemini's method is exactly the
  present one, so its regression is trivial and its numbers are familiar. It costs the
  author two assertions per surface that nothing checks, and the tool cannot answer the
  question "what happens if I add this plate". Mine costs a visibility map (150 lines,
  about 10 s, cached), a new baseline and an owner sign-off. Given that the tool exists
  to change geometry, I keep mine and make the cost explicit as question 1.
- **Surroundings as rectangles against fractions.** The deck is a known rectangle; the
  strip formula is a lower bound of it. The station is not known as geometry, and for
  that one item a rectangle invents shape. I accept that for the sake of one mechanism,
  and measured that the invented shape matters by about 1 K.
- **Surroundings in the shared file against in the graph (my round 1).** Shared wins:
  one correction, all configurations stay comparable. The price is one cross-file
  name (`mount_footprint`) and the `mount` block.
- **`masked_by` against explicit cutouts.** By reference wins for every hole in the
  baseline. A hole that is not another surface is left out until needed.
- **Parts against one number; `size_m` against `mass_kg` only.** Both keep arithmetic
  on the file where the owner can see it. Gemini's strap example is the case for parts.
  `size_m` is the weaker of the two and I would give it up if it blocks agreement.
- **Three case kinds against four case modules.** Less repeated code against an easier
  mapping to the owner's four cases. Titles in `study.json` give the mapping.
- **Fixed run folder against time stamps.** A folder per configuration name is what
  `diff` and the owner's memory both want. History is in git (the graph files) and in
  `run.json` (the hashes).
- **A pool against one process.** Adopted: the work items are pure, the gain is a
  factor of 4, the cost is one module. The serial path stays for tests.
- **Authored `view_xy` against layout by zones.** Zones need the code to know which
  node belongs where; coordinates in the file do not, and the picture never moves.
