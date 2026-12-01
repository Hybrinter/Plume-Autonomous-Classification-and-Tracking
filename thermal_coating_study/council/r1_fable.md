# Round 1 proposal (fable): the thermal tool rebuilt around a graph file

Sibling files:

- `r1_fable_baseline_graph.json` -- the present payload written in the proposed schema
  (all 16 nodes, all 20 conductors, all 38 payload surfaces, three surroundings).
- `r1_fable_study.json` -- the shared study file (coatings, environment, schedules, cases).

## 0. The design in one page

1. **Two inputs per run.** A graph file (`graphs/<name>.json`, one payload configuration,
   edited by the agent, read by the owner) and one shared study file (`study.json`:
   three coatings, hot and cold environment, power schedules, the kept cases). Nothing
   that sizes or connects a part is in Python.
2. **One geometry, one ray trace.** Every radiating face is an axis-aligned rectangle in
   the body frame. Payload faces, the carrier deck, a station wall and a transfer tray
   are all the same kind of object. A ray that hits nothing has gone to space. There is
   no hand-made "cavity enclosure", no opening patches to re-tile and no per-direction
   view fractions.
3. **Sun and Earth loads from the same geometry.** A visibility map (per surface, the
   fraction of its area with a clear line of sight in each of 2000 directions) gives
   shadowing of direct sunlight, obstructed Earth infrared and obstructed albedo. Light
   reflected inside the payload is spread with the solar-band exchange factors.
4. **The resolved graph is the hand-off between geometry and solving.** It lists every
   node, every conductance, every surface with its areas and what it sees, and every
   radiation link per coating. The owner checks it, the viewer draws it, the solver runs
   it, the regression compares it.
5. **The code knows no part names.** No "lens", "Jetson" or "kickplate" in Python.
   Limits, power modes, mechanisms and chart panels all come from the files. Governing
   points are picked by limit margin, not by node name.
6. **Small and fast.** The solver core is kept. The 15,600 lines of payload, boundary,
   study, search, duty and plot code go; about 4,500 lines in about 30 modules replace
   them. A full run is a few minutes in one process (no process pool).

What I checked by experiment (throwaway scripts outside the repository, present code
used as the reference):

| Check | Result |
|---|---|
| Example graph against `node_capacitances()` | 16 nodes, worst relative difference 1e-6 (masses are written to 7 digits); total mass 6.100000 kg |
| Example graph against `conductor_table(DesignConfig())` at the nominal corner | 20 conductors, identical |
| Power by mode | imaging 50.0 W, idle 11.11 W, heater 27.78 W |
| Unified ray trace of the example, payload alone, operating pose | 38 surfaces, 72 patches, 200,000 rays per surface, 29 s, zero back-side hits |
| Same, on-facility (deck and station wall added) | 41 surfaces, 82 patches, zero back-side hits |
| Radiation links against the present model (payload alone, same emittances), surfaces merged the way the present model merges them | sum of all node-pair factors 0.170164 against 0.170166 m^2; worst link 2.6e-5 m^2 (0.9 percent) |
| Same, each rectangle kept as its own surface (the proposal) | small links move by up to 6 percent (plate to space 0.00355 against 0.00377 m^2); this is the finer radiosity resolution, not noise |
| Visibility map, 2000 directions, 6 x 6 points per patch | 8 s; sky fraction agrees with the ray-trace escape fraction within 0.005 for every surface |
| One repeating-orbit solve with the present solver | 0.35 s (5 to 6 orbits); steady solve 1 ms; unpowered repeating orbit from a steady start 0.7 s |

The 65 minutes of today are the design search and the lever sweeps (thousands of
solves), not the physics. View factors are 7 s per geometry today and about 30 s in the
unified form.

Not prototyped: the environmental-load path through the visibility map end to end, the
viewer, and the charts.

## 1. Principles

- **P1. Data in files, physics in code.** If the owner would change it to try a design,
  it is in the graph file. If it defines the study, it is in `study.json`. Python holds
  equations only.
- **P2. One mechanism per need.** One surface type (rectangle), one way to remove area
  (cutout), one way to exempt a surface from the swept coating (`fixed_optics`), one way
  to describe a conductor (parts in series).
- **P3. Explicit over automatic.** The tool never guesses hidden area, contact faces or
  footprints. The author writes them; validation proves the result is watertight.
- **P4. Every derived number is printed.** Areas, capacitances, series conductances,
  view factors and radiation links appear in the resolved graph and in the viewer.
- **P5. Plain outputs.** Temperatures against time, against the swept variable, bars per
  coating, and watts on the graph. No scores, no rankings, no verdict text.

## 2. What lives where

| Thing | Where | Why |
|---|---|---|
| Nodes, masses, materials, surfaces, conductors, switches | graph file | payload configuration |
| Heat sources: watts per power mode, per node | graph file (`power_w` on the node) | sizing of the electronics is configuration |
| Temperature limits | graph file (`limits_c` on the node) | they belong to parts |
| Imaging-assembly poses (stowed, operating) | graph file (`mechanisms`) | a pose is a rotation of some of the surfaces |
| Surroundings per mission phase: deck, station wall, tray, mount conductor, boundary temperatures | graph file (`surroundings`) | they are geometry and links, and their cutouts depend on the payload footprint (see 3.7) |
| Layout hints for the drawing (`view_xy`) | graph file | the drawing must not move between runs |
| Coatings (three, one absorptance and emittance each) | `study.json` | the swept parameter, the same for every graph |
| Orbit, hot and cold environment set | `study.json` | same for every graph |
| Power schedules (which mode when), duty values | `study.json` | operations, not hardware |
| Cases, sweeps, attitudes, which pose and surroundings each case uses | `study.json` | the study definition |
| Numerical settings (rays, steps, tolerances) | `study.json` | reproducibility |
| Equations, solver, validation rules, chart style | Python | not design content |

One file is one payload configuration, including what it is bolted to. A second
configuration is a copy with edits (section 3.9).

## 3. The graph file

Format: JSON, read and written with the standard library. Reasons: the owner named it,
it needs no dependency, and the same writer produces the resolved graph. JSON has no
comments, so every object may carry `note`. A canonical layout (`thermal.py fmt`) keeps
one leaf record per line, so a text diff reads "one line per surface, per mass item, per
conductor part".

### 3.1 Units, frame, names, provenance

- **Units.** SI. Lengths m, mass kg, power W, conductance W/K, heat capacity J/K. The
  unit is in the key name (`_m`, `_kg`, `_w`, `_w_per_k`, `_j_per_k`). Temperatures in
  the files are deg C (keys end in `_c`), as in `INPUTS.md`; the loader converts to
  kelvin and everything inside the model stays kelvin.
- **Body frame.** As today (`tcs/types.py`): +x stowed lens direction, +y outward normal
  of the starboard kickplate, +z open aperture side. z = 0 is the mounting-plate face,
  x = 0 and y = 0 are the centre lines of the envelope. On-facility in +XVV the body
  frame equals LVLH (+x ram, +y starboard, +z nadir). The file states this in `frame`.
- **Names.** `id` values match `[a-z][a-z0-9_]*`. Node ids, surface ids and conductor
  ids are each unique in the file (payload and surroundings together). `space` is
  reserved. `off` is the reserved power mode (0 W everywhere). Derived radiation links
  are named `rad:<node_a>:<node_b>` with the ids in alphabetical order.
- **Provenance.** Any object may carry `tag`, `src` and `note`. `tag` is one of the six
  tags of `INPUTS.md`: GIVEN, DERIVED, VERIFIED, SNIPPET, ASSUMED, OPEN. `src` names the
  `INPUTS.md` section or research note. A tag is required on every mass item, conductor
  part, surface, limit set, power set and boundary temperature. Where the tool does the
  arithmetic (plate mass from its size, a bar conductance from its section), the tag
  describes the inputs; the derived value is printed in the resolved graph. The
  validation report counts values by tag and lists every ASSUMED and OPEN item.

### 3.2 Top level

```json
{
  "schema": "tcs-graph/1",
  "name": "baseline",
  "description": "...",
  "frame": "Body frame, metres. +x = stowed lens direction ...",
  "totals": {"mass_kg": 6.1, "power_w": {"imaging": 50.0}, "tag": "GIVEN", "src": "INPUTS 3.2, 5.2"},
  "materials": { "al6061": {"cp_j_per_kg_k": 896.0, "k_w_per_m_k": 167.0, "rho_kg_per_m3": 2700.0, "tag": "VERIFIED"} },
  "mechanisms": [ ... ],
  "nodes": [ ... ],
  "conductors": [ ... ],
  "surroundings": { "on_facility": {...}, "off_facility_free": {...}, "off_facility_tray": {...} }
}
```

`totals` is not model input. It holds GIVEN totals that validation compares with the
sums over the nodes.

### 3.3 Nodes

```json
{"id": "kick_stbd", "label": "Starboard kickplate", "group": "structure", "view_xy": [11, 5],
 "mass": [
   {"what": "plate", "material": "al6061", "size_m": [0.200, 0.150, 0.0125], "tag": "GIVEN", "src": "INPUTS 3.2"},
   {"what": "quarter of the strap copper (0.29 kg)", "material": "copper", "kg": 0.0725, "tag": "ASSUMED"},
   {"what": "quarter of fasteners and harness (0.30 kg)", "material": "fasteners", "kg": 0.075, "tag": "ASSUMED"}
 ],
 "surfaces": [ ... ]}
```

- `mass` is a list of items. Each item is one of: `kg` and `material`; `size_m` and
  `material` (a solid block, mass = density x volume); or `j_per_k` alone (heat capacity
  with no mass, used for the tray). Node heat capacity is the sum of mass x specific
  heat. The list form keeps the GIVEN 6.1 kg total checkable and shows the owner what
  was lumped into each node.
- `power_w` (optional): watts by power mode, for example
  `{"imaging": 25.0, "idle": 10.0, "heater": 25.0}`. A mode that is not listed is 0 W.
- `limits_c` (optional): any of `cold_survival`, `min_turn_on`, `hot_operating`.
- `mechanism` (optional): the node's surfaces move with that mechanism.
- `kind` (optional): `diffusion` (default) or `boundary`. A boundary node has `temp_c`
  (one number, or one per environment set: `{"hot": 30.0, "cold": 0.0}`) and no mass.
- `group` and `view_xy` only affect the drawing (section 8).

### 3.4 Surfaces

A surface is one flat, one-sided, axis-aligned rectangle owned by a node.

```json
{"id": "port_outer", "normal": "-y", "x": [-0.1, 0.1], "y": -0.075, "z": [0.0, 0.15], "tag": "GIVEN", "src": "INPUTS 3.2",
 "cutouts": [
   {"x": [-0.05, 0.05], "z": [0.03, 0.12], "why": "jetson_outer"}
 ]}
```

- Of `x`, `y`, `z`, exactly one is a number (the plane) and two are `[low, high]`
  spans. `normal` is the emitting side and must be along the plane axis.
- This is "position, size, normal" written as spans. I chose spans over centre and size
  because faces that should meet then show the same number (`0.1` appears on both), a
  plate is lengthened by changing one number, and no half-size arithmetic is needed.
  The resolved graph prints centre, size and area for every surface.
- `cutouts` remove rectangles from the surface: a footprint in contact with another
  part, or a face of another node set into this one. The removed area neither emits nor
  intercepts. The tool tiles the remainder into patches; the author never tiles by
  hand. (The present code tiles the +x opening around the lens cover and the assembly
  front around the lens fronts in Python; that is what made geometry un-editable.)
- `fixed_optics` (optional) exempts the surface from the swept coating (3.6).
- **What to list:** every face that radiates, inside or outside. **What not to list:**
  a face in contact with another part. A thin plate with both faces exposed is two
  surfaces in the same plane with opposite normals (the lens cover, the carrier deck).
- A node without surfaces is allowed (the EPS, the copper end fitting, the plate under
  the Jetson) and is reported.

### 3.5 Mechanisms and poses

```json
"mechanisms": [
  {"id": "imaging", "axis": "y", "pivot_m": [0.00625, 0.0, 0.075], "poses_deg": {"stowed": 0.0, "operating": -90.0}}
]
```

Surfaces of a node with `"mechanism": "imaging"` are written in the pose whose angle is
0 (stowed, lens fronts toward +x). A case names a pose; the tool rotates those surfaces
about the pivot before the ray trace (right-handed angle about the axis). The present
two boxes of `assembly_box()` are exactly this rotation. Conductors do not change with
pose (GIVEN: the heat path does not change with pointing angle). The ray tracer takes
any rectangle, so other angles work without a schema change.

### 3.6 Coatings and the exception

Default, as the owner decided: **every surface without `fixed_optics` takes the swept
coating**, inside and outside, on every payload node. The example graph has no
exception on any payload surface.

A surface that cannot carry the coating says so in place:

```json
{"id": "vis_front", "normal": "+x", "x": 0.06625, "y": [-0.0427245, -0.0072755], "z": [0.0572755, 0.0927245], "tag": "ASSUMED",
 "fixed_optics": {"absorptance": 0.05, "emittance": 0.88, "why": "lens glass cannot be coated", "tag": "ASSUMED"}}
```

`why` is required. The exception is visible in four places: the graph file line, the
top of the validation report ("Surfaces that do not take the swept coating", with area
and share of the total), the `finish` column of the resolved graph (`swept` or `fixed`),
and a hatched fill in the viewer. Surfaces of the surroundings (deck, wall, tray) always
carry `fixed_optics`; validation requires it there.

There are no per-surface finish names and no finish table in code. `tcs/finishes.py` is
deleted. The numbers above for glass are placeholders; which payload surfaces are
exceptions is owner question 1.

### 3.7 Surroundings

`surroundings` is a map from a phase name to a small graph fragment with the same node,
surface and conductor objects. A case in `study.json` names one of them. When a case
runs, the fragment is merged with the payload.

```json
"on_facility": {
  "nodes": [
    {"id": "facility", "kind": "boundary", "temp_c": {"hot": 30.0, "cold": 0.0, "tag": "GIVEN", "src": "INPUTS 2.2"},
     "surfaces": [
       {"id": "deck", "normal": "+z", "x": [-0.225, 0.225], "y": [-0.12, 0.12], "z": 0.0, "tag": "SNIPPET",
        "fixed_optics": {"absorptance": 1.0, "emittance": 1.0, "why": "not a payload surface; black as in the present model", "tag": "ASSUMED"},
        "cutouts": [ {"x": [-0.1, 0.1], "y": [-0.075, 0.075], "why": "payload footprint"} ]},
       {"id": "deck_back", "normal": "-z", "x": [-0.225, 0.225], "y": [-0.12, 0.12], "z": 0.0, "...": "..."}
     ]},
    {"id": "station", "kind": "boundary", "temp_c": {"hot": 50.0, "cold": -50.0, "tag": "ASSUMED"},
     "surfaces": [ {"id": "station_wall", "normal": "-y", "x": [-0.32, 0.32], "y": 0.275, "z": [-0.245, 0.395], "...": "..."} ]}
  ],
  "conductors": [
    {"id": "mount", "a": "plate", "b": "facility", "parts": [
       {"what": "isolating washers at the interface", "g_w_per_k": 0.05, "tag": "ASSUMED"}]}
  ]
}
```

- **Why inside the graph file and not a shared site file.** The deck and the tray have
  a cutout where the payload stands. Add exposed plate area and that cutout must grow.
  The mount conductance is a payload design choice. Keeping them in one file means one
  file is the whole network the solver sees, which is what the owner inspects. The cost
  is that a copy carries the surroundings along; `thermal.py diff` shows any drift.
- **The present per-direction fractions are replaced by rectangles.** Today
  `boundaries.py` gives each body direction a mount-plane fraction (a closed-form strip
  formula), a "blocked by station hardware" fraction and a neighbour fraction. Now the
  deck is a rectangle and "starboard blocked" is a wall. With the example sizes the ray
  trace gives, for the starboard kickplate: deck 0.137, wall 0.682, space 0.181 (the
  present model: 0.110, 0.667, 0.222). For the port kickplate: deck 0.144, space 0.856
  (present 0.110 and 0.890). For the backstop: deck 0.232 (present 0.187). The strip
  formula was a stated lower bound; the trace sees the whole deck.
- The wall also shades the Sun and hides part of the Earth, consistently, with no extra
  rule. Today blockers scale every flux by one number.
- `off_facility_free` has no nodes: the payload alone, adiabatic mount, the cold bound.
  `off_facility_tray` adds a tray node (a diffusion node, 18 kJ/K, two faces of 1 m^2,
  1 W/K to the plate) as today.
- Space is implicit. Its temperature (3 K) is in `study.json`.

### 3.8 Conductors

```json
{"id": "backstop_port", "a": "backstop", "b": "kick_port_rest", "parts": [
   {"what": "M4 bolt", "g_w_per_k": 0.6, "count": 2, "tag": "ASSUMED", "src": "INPUTS 4, 8A.3"},
   {"what": "backstop, centre to joint", "material": "al6061", "section_m": [0.0125, 0.150], "length_m": 0.0625, "tag": "DERIVED"},
   {"what": "kickplate, centre to -x end", "material": "al6061", "section_m": [0.0125, 0.150], "length_m": 0.100, "tag": "DERIVED"}]}
```

- A conductor joins two nodes and has one value. `parts` are in series. A part is either
  a conductance (`g_w_per_k`) or a bar (`material`, `section_m`, `length_m`, giving
  k A / L). `count` puts identical parts in parallel. The example reproduces the
  present 0.739483 W/K for this joint and 0.16 W/K for the camera strap (0.20 rating in
  series with the 0.8 end joint).
- Why parts and not one number: today the strap rating, the end joint and the plate
  spreading are combined in Python where the owner cannot see them. With parts, "use a
  0.5 W/K strap" is one edit on the line that says "strap rating", and the bolts stay.
- No low and high values anywhere. Sign convention as today: heat flow is positive
  from `a` to `b`.
- A conductor to a node of the surroundings (the mount) is written in that
  surroundings fragment, so the payload part of the file never refers to a node that
  may be absent.

### 3.9 A second configuration is a copy and a few edits

"0.04 m^2 of exposed plate and a 0.5 W/K camera strap" as a text diff of the copy:

```diff
-  "name": "baseline",
+  "name": "plate04_strap05",
 ...
        {"id": "plate_floor", "normal": "+z", "x": [-0.0875, 0.1], "y": [-0.0625, 0.0625], "z": 0.0, "tag": "GIVEN"}
+       ,{"id": "plate_margin_xp", "normal": "+z", "x": [0.1, 0.2],   "y": [-0.1, 0.1], "z": 0.0, "tag": "ASSUMED"}
+       ,{"id": "plate_margin_xm", "normal": "+z", "x": [-0.2, -0.1], "y": [-0.1, 0.1], "z": 0.0, "tag": "ASSUMED"}
 ...
-       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.20, "tag": "GIVEN", "src": "INPUTS 4"},
+       {"what": "copper strap, rating between end fittings", "g_w_per_k": 0.50, "tag": "ASSUMED", "note": "larger strap model"},
 ...
               {"x": [-0.1, 0.1], "y": [-0.075, 0.075], "why": "payload footprint"}
+              ,{"x": [0.1, 0.2],   "y": [-0.1, 0.1], "why": "plate_margin_xp"}
+              ,{"x": [-0.2, -0.1], "y": [-0.1, 0.1], "why": "plate_margin_xm"}
```

(The deck cutout lines repeat for the tray. `fmt` puts the commas where they belong.)
If the agent forgets the deck cutout, rule G3 stops the run: "plate_margin_xp and deck
lie in the same plane, face the same way and overlap by 0.0200 m^2".

## 4. Radiation and environment from the geometry

### 4.1 Method

For one variant (payload + one surroundings + one pose):

1. **Patches.** Each surface becomes one patch, or several if it has cutouts
   (`geometry/rects.py`). Surfaces of a mechanism are rotated to the pose.
2. **View factors.** The present Monte Carlo ray caster traces 200,000 cosine-weighted
   rays from every surface. A ray whose first hit is the front of a patch is tallied to
   that surface. A ray that hits nothing is tallied to `space`. A ray whose first hit is
   the back of a patch is a geometry error (section 7, rule G5). The result is the
   matrix F over all surfaces plus space, rows summing to 1, reciprocal.
3. **Infrared exchange.** Gebhart factors from F and the emittances, as today, with
   space as a black surface at 3 K. Condensed to node-to-node links
   `rad:<a>:<b>` with factor `sum(eps A B)`, as today. This is done once per coating
   (three cheap linear solves). There is no separate exterior model: an outer face that
   sees only sky comes out as `eps A` to space by itself (checked: all 13 exterior faces
   of the example see space with a factor of exactly 1 when the payload is alone).
4. **Visibility map.** For every surface and each of 2000 directions spread evenly over
   the sphere: the fraction of the surface's area from which a ray in that direction
   reaches infinity. Deterministic (a 6 x 6 point grid per patch, no random numbers).
   It answers "does this face see the Sun now" and "how much of the Earth disk does it
   see" for any attitude and any beta without tracing again.
5. **Incident flux per surface and time** (`cases/envload.py`, using `tcs/env.py`):
   direct solar = S x cos(angle) x visibility toward the Sun, zero in eclipse; Earth
   infrared and albedo = the present plate-to-sphere and visible-cap sums of `env.py`
   with each cap element weighted by the visibility toward it. With visibility 1
   everywhere this is exactly today's `face_fluxes`.
6. **Absorption with reflections.** A surface absorbs `alpha` of what lands on it. The
   reflected rest leaves diffusely and is spread with the Gebhart factors of the solar
   band (built from F and the absorptances); the Earth infrared part uses the infrared
   band. What reaches space is lost. The sum per node is the environmental load.

### 4.2 What this replaces, and why it is not over-built

| Today | Proposal |
|---|---|
| Exterior treated as convex, by rule | follows from the trace |
| Cavity closed with black opening patches, tiled in Python | no opening patches; a miss is space |
| Flux through an opening treated as diffuse at the opening plane | traced to the faces it lands on, then reflected diffusely |
| Mount-plane fraction from a strip formula | the deck is a rectangle |
| Station blockage and neighbours as fractions per body direction | rectangles of a boundary node |
| Environmental flux scaled by the "space share" | visibility per direction |

Decision 3 of the brief requires the Sun and Earth loads to come from the geometry. A
single number per surface (its sky fraction) is not enough: the inner face of the port
kickplate has its normal toward starboard but sees the sky only through the +z
aperture, so a scalar would give it sunlight when the Sun is to starboard, behind the
starboard plate. The visibility map is the smallest object that gets this right, and
it is about 150 lines. The independent review in `core_breakdown.html` lists the
diffuse-only aperture treatment and the missing cutout helper as the two geometry
weaknesses of the present core; this removes both.

### 4.3 Changes to the kept physics core

| Module | Verdict | Change |
|---|---|---|
| `tcs/solve.py` | keep | none |
| `tcs/network.py` | keep | none |
| `tcs/radiation.py` | keep, extend | `view_factors` gets a `space_name` argument: misses are tallied to that passive surface instead of being dropped; back-side hits are returned per surface and are the only leak. Each surface gets its own random stream (seed and surface name), so editing one part does not change the noise of unrelated view factors. Reciprocity is imposed with weights of rays per unit area (a surface that emits no rays, such as space, has weight 0). `_cast` becomes public as `first_hits` for the visibility map. `gebhart`, `radiation_links`, the closed-form checks: unchanged |
| `tcs/env.py` | keep, extend | the `ENV_*` constants and the paired-set tables leave the code (the two sets used are in `study.json`; the tables stay in `research/orbital_heating.md`). `face_fluxes` gains two optional arrays: visibility toward the Sun per time and face, and toward each Earth-cap element per face. Omitted, the result is bit-for-bit today's |
| `tcs/types.py` | keep, trim | remove `Level`, `Band`, `Corner`, `FinishState`, `Finish`, `Optical` and the corner constants. Keep the network, schedule, result, patch, view-factor, orbit and flux types |
| `tcs/finishes.py` | delete | three coatings in `study.json` |

Stated simplifications that remain: surfaces are diffuse and gray in two bands (silver
Teflon is largely specular); one temperature per node; the Earth is a diffuse sphere;
the visibility map is sampled at 2000 directions (about 4 deg spacing), so a shadow edge
moves in steps of that size.

## 5. Nonlinear elements

**Decision: the schema supports a switched conductor; the example has none.**

```json
{"id": "heat_pipe", "a": "kick_port_jetson", "b": "kick_stbd",
 "switch": {"g_on_w_per_k": 0.37, "g_off_w_per_k": 0.016, "on_above_c": 2.0, "off_below_c": -2.0,
            "sense": "colder_end", "q_max_w": 10.0, "starts_on": false, "tag": "ASSUMED", "src": "INPUTS 8A.5"}}
```

A conductor has either `parts` or `switch`. The fields map one to one onto the existing
`ThermalSwitch`, which the kept solver already integrates (latching, hysteresis, power
limit).

Reasons to keep it: the owner made the heat pipe and the paraffin switch graph content
rather than deleting them; a switch in the camera strap is the only passive measure
aimed at the off-facility lens problem; and the cost outside the core is small, because
every kept case is a transient or a repeating orbit, which the solver handles with
switches as it is. What I drop with it: enumeration of steady branches
(`solve_steady_branches`) and all "which branch" reporting. A steady state is used only
as a starting guess, with each switch in its `starts_on` state. The viewer draws a
switched conductor with a switch symbol, and the time chart shades the time a switch is
on in the panels of its two end nodes.

If the owner does not want heat pipes or switches at all, this is one schema field, one
validation rule and about 40 lines to remove (owner question 5).

## 6. The resolved graph

One file per variant used by the study:
`runs/<graph>/resolved/<surroundings>__<pose>.json`, written in the same
one-record-per-line layout, plus the full surface-to-surface matrix as
`<surroundings>__<pose>.view_factors.csv`.

```json
{
  "schema": "tcs-resolved/1",
  "graph": {"name": "baseline", "sha256": "..."},
  "variant": {"surroundings": "on_facility", "pose": "operating"},
  "trace": {"rays_per_surface": 200000, "seed": 20261125, "geometry_key": "...", "surfaces": 41, "patches": 82, "worst_back_hit": 0.0},
  "totals": {"mass_kg": 6.1, "c_j_per_k": 4834.7, "area_swept_m2": 0.2203, "area_fixed_m2": 0.0, "power_w": {"imaging": 50.0, "idle": 11.11, "heater": 27.78}},
  "nodes": [
    {"id": "kick_stbd", "kind": "diffusion", "mass_kg": 1.16, "c_j_per_k": 980.11, "area_m2": 0.05948, "power_w": {}, "limits_c": {}}
  ],
  "conductors": [
    {"id": "backstop_port", "a": "backstop", "b": "kick_port_rest", "g_w_per_k": 0.739483, "parts_w_per_k": [1.2, 5.01, 3.13125]}
  ],
  "surfaces": [
    {"id": "stbd_outer", "node": "kick_stbd", "normal": [0, 1, 0], "center_m": [0.0, 0.075, 0.075], "size_m": [0.2, 0.15],
     "area_m2": 0.0251, "cut_m2": 0.0049, "finish": "swept", "back_hit": 0.0,
     "sees": {"station_wall": 0.682, "space": 0.181, "deck": 0.137}, "sky_from_visibility": 0.180, "earth_view_xvv": 0.07}
  ],
  "radiation": [
    {"id": "rad:kick_stbd:space", "a": "kick_stbd", "b": "space",
     "ea_m2": {"az93": 0.0101, "st10": 0.0096, "st5": 0.0090}, "g300_w_per_k": {"az93": 0.062, "st10": 0.059, "st5": 0.055}}
  ],
  "checks": {"row_sum_error": 1.1e-16, "reciprocity_error": 6.0e-11, "largest_move_from_raw": 0.0015, "sky_agreement": 0.0045}
}
```

(The view factors of `stbd_outer` and the conductor values are real numbers from the
prototype or the example; the `radiation` values, `earth_view_xvv`, `sky_from_visibility`,
the node area and the area totals are illustrative.)

Content rules:

- `sees` lists every target with a view factor of 0.001 or more, largest first, and
  always `space`. This is the line the owner reads to check a face: "the starboard
  plate sees mostly the wall".
- `earth_view_xvv` is the obstructed Earth view factor in the +XVV attitude. The checked
  references are 0.891 for a clear nadir face and 0.294 for a clear side face
  (`INPUTS.md` 8A.2), so a wrong normal or a forgotten blocker is visible at once.
- `g300_w_per_k` is the radiation link linearized at 300 K (`4 sigma T^3 x ea`). It puts
  radiation on the same scale as the conductors, so the owner can see, for example,
  that radiation from the imaging assembly to the cavity is comparable to the 0.16 W/K
  strap.
- Per-coating values appear only where the coating matters (`ea_m2`, `g300_w_per_k`).

How the owner uses it: read the `totals` and `checks` blocks; scan `surfaces` for areas
and `sees`; and use `thermal.py diff` (section 12) between two configurations, which
prints only what changed, with old and new values.

## 7. Validation

Each finding has a rule id, a severity (ERROR stops the run, WARN, INFO), the object id
and a sentence that says what to do. Output: `runs/<graph>/validation.md` and the same
list in the viewer. Rules are plain functions that return findings; no rule raises.

| Id | Rule | Severity |
|---|---|---|
| S1 | JSON parses; no key appears twice in one object | ERROR |
| S2 | No unknown key anywhere (catches typing errors); required keys present; types right | ERROR |
| S3 | Ids match the naming rule and are unique; `space` and `off` not used as ids | ERROR |
| S4 | Every reference resolves: conductor ends, materials, mechanisms, poses, power modes used by `study.json`, surroundings used by `study.json` | ERROR |
| S5 | Ranges: mass, heat capacity, conductance, lengths > 0; absorptance and emittance in [0, 1]; temperatures above -273.15 C; `cold_survival <= min_turn_on < hot_operating` | ERROR |
| S6 | Every mass item, part, surface, limit set, power set and boundary temperature has a valid `tag`; `fixed_optics` has `why` | ERROR |
| S7 | The file is in canonical layout | WARN |
| T1 | Orphan node: no conductor and no surface | ERROR |
| T2 | Diffusion node with no mass item | ERROR |
| T3 | Every diffusion node reaches space or a boundary node through links that carry heat (the present `network.validate`) | ERROR |
| T4 | Conductor from a node to itself; two conductors with the same id | ERROR |
| T5 | Two conductors between the same pair of nodes | INFO |
| T6 | Node with no surface; node tied to the rest by radiation only | INFO |
| M1 | Sum of payload masses against `totals.mass_kg`: more than 1 percent off | WARN |
| M2 | Sum of `power_w` per mode against `totals.power_w` where given: more than 1 percent off | WARN |
| M3 | A `size_m` mass item whose two largest dimensions match no surface of the node (a resized plate whose mass was not updated, or the reverse) | WARN |
| G1 | Surface well formed: one plane and two spans, `low < high`, normal along the plane axis | ERROR |
| G2 | Cutout lies inside its surface; cutouts do not overlap | ERROR |
| G3 | Two surfaces in the same plane, facing the same way, overlap (after cutouts) | ERROR |
| G4 | Coordinates outside +/- 5 m; surface area below 1e-6 m^2 | WARN |
| G5 | Back-side hits: more than 0.1 percent of the rays of a surface first hit the back of another surface. The message names both and says "add a cutout, a back face, or remove a contact face" | ERROR |
| G6 | View-factor rows sum to 1 and are reciprocal after the correction; the correction moved a factor by more than 0.01 | ERROR / WARN |
| G7 | Sky fraction from the visibility map and escape fraction from the ray trace differ by more than 0.01 for a surface | WARN |
| O1 | Table of surfaces with `fixed_optics`: area and share of the total radiating area | INFO, printed first |
| O2 | A surface of the surroundings without `fixed_optics` | ERROR |
| P1 | Count of values by tag; list of every ASSUMED and OPEN value | INFO |
| P2 | `src` that names an `INPUTS.md` section that does not exist | WARN |
| E1 | After every solve: energy balance (loads minus heat to boundaries minus storage) above 0.1 percent of the load | ERROR |
| E2 | After every repeating-orbit solve: not converged to the tolerance | ERROR on that row; the row is kept and flagged |
| E3 | Environmental bookkeeping: absorbed plus lost to space equals incident, per band | ERROR |

G5 is the rule that makes explicit geometry safe. Every way to get the geometry wrong
that I could construct (a contact face listed by mistake, a forgotten cutout, a part
moved into another, a plate with one face missing) puts some surface in view of a back
side, and G3 catches the coplanar case that G5 cannot.

When validation runs: S, T, M, O, P and G1 to G4 on every command that loads a graph
(under a second). G5 to G7 when the geometry is traced (`check`, `run`, `diff`; cached).
E after solving. `run` refuses to solve a graph with an ERROR.

## 8. The interactive view

`runs/<graph>/view.html`: one self-contained file. Data sits in a
`<script type="application/json">` block; the page is plain HTML, CSS, inline SVG and
about 500 lines of dependency-free JavaScript from `report/view_template.html`. No
server, no CDN, opens from disk. Selectors at the top: variant (surroundings and pose)
and coating.

Tabs:

1. **Graph.** Nodes as boxes on a fixed grid. Position comes from `view_xy` in the graph
   file; a node without it is placed in a spare row and reported. I chose fixed,
   authored positions over an automatic force layout because the owner compares the
   picture between iterations, and an automatic layout moves everything when one node is
   added. The example lays the payload out like the hardware: port to the left,
   starboard to the right, the imaging assembly in the middle, the plate below, the
   surroundings at the edge, space as a band at the top.
   - Conductors: solid lines, width by log of W/K, value printed on the line.
     Switched conductors carry a switch symbol.
   - Radiation links: dashed lines, width by `g300_w_per_k`, so they compare with the
     conductors by eye. There are about 90 node pairs; a slider hides links below a
     threshold (default: below 2 percent of the larger node's total coupling). Clicking
     a node shows all of its links whatever the threshold.
   - Node fill by group; boundary nodes hatched; a small marker for power and for
     limits.
2. **Geometry.** Three orthographic views (x-y, x-z, y-z) and one isometric view of
   every rectangle, coloured by node, `fixed_optics` surfaces hatched, cutouts shown.
   Hovering a rectangle highlights it in all views and its node in the graph tab. This
   tab exists because geometry is now data and a wrong span is easiest to see drawn.
3. **Tables.** Nodes, conductors, surfaces, radiation links; click a header to sort.
4. **Validation.** The findings.

A click shows, in a side panel:

- on a node: label, mass items with tags, heat capacity, power by mode, limits, its
  surfaces (area, finish, what each sees), and every link with its value;
- on a conductor: its parts with values and tags, and the series result;
- on a radiation link: `ea_m2` and `g300_w_per_k` per coating and the surface pairs that
  contribute most;
- on a surface: spans, area, cutouts, finish and optical values, `sees`, Earth view.

**The heat-flow map reuses the page.** `runs/<graph>/heatflow/<case>__<point>.html` is
the same template with one more data block (temperatures and watts for the three
coatings). The graph tab then draws an arrow on every link with its watts (width by
watts), fills each node by temperature with a colour bar, and shows power and absorbed
environmental heat as arrows into the node. The tables tab gains the flow table:
every conductor, every radiation link, and for every surface the absorbed solar, albedo
and Earth infrared and the net heat radiated to space. Values are means over the
orbit, with the minimum and maximum over the orbit in the table. The same table is
written to `tables/flows_<case>__<point>.csv`.

## 9. The study file and the cases

See `r1_fable_study.json`. Structure: `coatings`, `orbit`, `environments` (hot, cold),
`numerics`, `schedules`, `cases`, `bars`, `heatflow`.

**Schedules.** Two kinds only:

- `constant`: one power mode all the time (`off`, `idle`, `heater`).
- `noon_window`: `on_mode` for `duty x period`, one window centred on orbit noon,
  clipped to the sunlit arc; `off_mode` otherwise. This is the present hot schedule
  (46.4 min at duty 0.5).

**Case kinds.** Three, handled by three functions (`if / elif` on an enum, no table of
callables):

| Kind | What it does | Kept case of the brief |
|---|---|---|
| `cyclic_sweep` | repeating-orbit solve at every beta and, if listed, every duty; per coating | (a) `a_hot`, `a_cold`; (b) `b_duty`; and `d_unpowered` |
| `attitude_survey` | steady state of the orbit-average loads for 24 axis-aligned attitudes x the listed betas, then a repeating-orbit solve at the coldest and warmest point; per coating | (c) `c_off`, `c_off_tray` |
| `transient` | starts from a point of another case (`from`), with its end state or a uniform temperature, applies a schedule for a duration | (c) `c_cooldown`; (d) `d_power_on`, `d_startup` |

A point of another case is named by value (`{"duty": 0.0, "beta_deg": 75}`) or picked
by margin: `min_hot_margin` is the point where `hot_operating - T_max` is smallest over
all nodes that have the limit, `min_cold_margin` likewise with `cold_survival`. No node
name appears in the study file or in the code.

Cases removed: design search, sensitivity screening, lever sweeps, decision matrix,
absorptance-emittance maps, pattern variants of the duty cycle (two and four windows,
every second orbit), cold Jetson-power search, beta step, off-facility warm side, 200
random attitudes.

## 10. Charts

matplotlib, PNG at 150 dpi. One colour per coating in every chart. No text that judges.

**(a) Temperature against time** -- `charts/time_<case>__<point>.png`. One per charted
point (`time_charts` of the case, and every `transient` case).

- A grid of panels, one per payload node in graph-file order, shared time axis.
- x: minutes from orbit noon for a repeating orbit (one orbit), hours for a transient.
- y: deg C. Three lines, one per coating.
- In each panel the node's own limits: `hot_operating` solid red, `cold_survival` solid
  blue, `min_turn_on` dashed blue. The Aegis guideline as two grey dotted lines.
- Eclipse as a grey band; the `on_mode` window as a bar along the top edge.
- Title: graph name, case title, point (for example "beta +75 deg").

**(b) Orbit minimum and maximum against the swept variable** --
`charts/sweep_<case>.png`; for a case swept in duty and beta, one file per beta:
`sweep_b_duty__beta+75.png`.

- Same grid of panels. x: beta in deg, or duty (0 to 1). y: deg C.
- Per coating two lines: orbit maximum (solid) and orbit minimum (dashed). Limit lines
  as in (a).
- For an attitude survey: x is beta; the solid line is the warmest attitude's maximum
  and the dashed line the coldest attitude's minimum.
- The brief words this chart "against beta". I use the same chart for the duty sweep
  with duty on the axis, because the brief keeps the duty sweep and lists no other
  chart for it (owner question 4).

**(c) Coating comparison bars** -- `charts/bars_<id>.png`, one per entry of `bars` in
the study file (`on_facility`, `unpowered`).

- Two panels: "highest temperature" (largest orbit maximum over the entry's
  `hot_cases`) and "lowest temperature" (smallest orbit minimum over its `cold_cases`).
- x: the nodes that have a limit, in graph-file order. Three bars per node, one per
  coating, value printed above. The node's limit as a black tick across its three bars.

**(d) Heat-flow map** -- section 8. One per entry of `heatflow` in the study file.

A run of the example writes 7 time charts, 8 sweep charts, 2 bar charts and 3
heat-flow pages.

## 11. Output per run, run time, caching

```
runs/<graph name>/
  run.json                 graph and study sha256, tool version, times, convergence per case
  input/graph.json         exact copies of what was run
  input/study.json
  validation.md
  view.html
  resolved/<surroundings>__<pose>.json
  resolved/<surroundings>__<pose>.view_factors.csv
  tables/<case>.csv        one row per coating, sweep point and node (columns below)
  tables/<case>__<point>_history.csv
  tables/flows_<case>__<point>.csv
  tables/summary.csv       per case, coating and node: highest maximum, lowest minimum, where
  charts/*.png
  heatflow/*.html
cache/geometry_<key>.npz   view factors and visibility map; shared by all runs
```

- `tables/<case>.csv` columns: `graph, case, coating, beta_deg, duty, duty_actual,
  attitude, node, t_min_c, t_max_c, t_mean_c, cold_survival_c, min_turn_on_c,
  hot_operating_c, solver, converged, cycle_error_k, energy_imbalance`, and for the
  first node row of each point the mean heat into each boundary node
  (`q_to_<node>_w`), which reports the heat into the facility with no special code.
- **Separate and comparable.** The folder is named after the graph's `name`. A run
  replaces the folder as a whole (written beside it, then renamed), so a folder never
  mixes two versions of a graph; `run.json` records the graph hash. Because every graph
  runs the same `study.json`, the tables of two runs have the same rows and
  `thermal.py diff` can subtract them. `runs/` and `cache/` are ignored by git; `graphs/`
  and `study.json` are tracked.
- **Cache.** The key is a hash of the patch list of the variant (after pose and
  cutouts, rounded to 1e-9 m), the ray count, the seed, the visibility settings and a
  version number of the trace code. Masses, conductors, power, limits and coatings do
  not enter the key, so most edits re-use the cache.
- **Run time** (from the timings in section 0). Geometry, when it changed: four
  variants x (about 30 s trace + 8 s visibility) = about 2.5 min. Solving: about 230
  repeating orbits x 0.35 s, 720 steady solves x 1 ms, nine long transients = about
  2 min. Charts and pages: under 1 min. **About 5 min after a geometry edit, about
  3 min otherwise**, single process. `--quick` (20,000 rays, three betas) is for the
  edit loop and the tests: about 30 s.

## 12. Command line

One entry script, `thermal_coating_study/thermal.py` (argparse only; replaces
`run_study.py`). From the repository root:

```
uv run python thermal_coating_study/thermal.py check   graphs/baseline.json
uv run python thermal_coating_study/thermal.py run     graphs/baseline.json [--case a_hot ...] [--coating az93 ...] [--quick]
uv run python thermal_coating_study/thermal.py diff    graphs/baseline.json graphs/plate04_strap05.json
uv run python thermal_coating_study/thermal.py heatflow runs/baseline --case a_hot --beta 30 --coating az93
uv run python thermal_coating_study/thermal.py fmt     graphs/plate04_strap05.json
```

| Command | Does | Writes |
|---|---|---|
| `check` | load, validate, trace (cached), resolve | `validation.md`, `resolved/`, `view.html`; exit code 1 on an ERROR |
| `run` | `check`, then every case, tables, charts, heat-flow pages | the whole run folder |
| `diff` | semantic difference of two graphs: nodes, masses, conductors, surfaces added, removed or changed; then of their resolved graphs (areas, heat capacities, conductances, `sees`, radiation links that moved by more than 2 percent); then, if both have run folders, of `summary.csv` | text to the terminal and `runs/<b>/diff_against_<a>.md` |
| `heatflow` | one more heat-flow page for a point already solved | `heatflow/` |
| `fmt` | rewrite a graph file in canonical layout | the file |

All take `--study` (default `study.json` beside the script) and `--out` (default
`runs/`). Graph paths are relative to the study folder or absolute.

## 13. Directory and module layout

```
thermal_coating_study/
  README.md  INPUTS.md  study.json  thermal.py  pytest.ini
  graphs/
    README.md                 schema reference: this section 3, kept short
    baseline.json
  tcs/
    types.py   env.py   radiation.py   network.py   solve.py        physics core
    graph/
      schema.py        data classes of the graph file; no logic
      load.py          JSON to data classes; strict keys; duplicate keys; deg C to K
      fmt.py           canonical writer
      derive.py        heat capacity from mass items; conductance from parts
      validate.py      rules S, T, M, O, P
      resolved.py      data classes and JSON of the resolved graph
      resolve.py       graph + surroundings + pose + coatings -> resolved graph
      diff.py          semantic difference of graphs, resolved graphs, summaries
    geometry/
      rects.py         spans to patches; cutout tiling; pose rotation; merge of surroundings
      trace.py         view factors with space, through the cache
      visibility.py    direction set and visibility map
      cache.py         geometry key; npz read and write
      checks.py        rules G
    cases/
      study.py         data classes and loader of study.json
      schedule.py      schedule + orbit -> power per node against time
      envload.py       resolved graph + orbit + attitude -> absorbed load per node against time
      assemble.py      resolved graph + coating + loads -> Network and LoadSchedule
      cyclic.py        kind cyclic_sweep
      survey.py        kind attitude_survey
      transient.py     kind transient
      results.py       rows, per-node summary, heat flows, energy check, point picking
    report/
      tables.py        CSV writers
      style.py         coating colours, limit line styles
      chart_time.py    chart (a)
      chart_sweep.py   chart (b)
      chart_bars.py    chart (c)
      html_view.py     view.html and heat-flow pages from the template
      view_template.html
      validation_md.py findings to validation.md
    cli.py             the five commands
  tests/
  research/            unchanged
  archive/2026-11_design_study/   RESULTS.md, results/, core_breakdown.html
  runs/  cache/        generated, ignored by git
```

| Present file | Lines | Fate |
|---|---|---|
| `tcs/types.py` | 488 | keep, trim (4.3) |
| `tcs/env.py` | 406 | keep, extend (4.3) |
| `tcs/radiation.py` | 490 | keep, extend (4.3) |
| `tcs/network.py` | 569 | keep |
| `tcs/solve.py` | 585 | keep |
| `tcs/finishes.py` | 278 | delete; `coatings` in `study.json` |
| `tcs/payload.py` | 1,424 | delete; content is `graphs/baseline.json`; arithmetic is `graph/derive.py` and `geometry/rects.py` |
| `tcs/boundaries.py` | 1,396 | delete; surroundings are graph content; `build_case` becomes `cases/schedule.py`, `envload.py`, `assemble.py`; `summarize`, `heat_flows`, `energy_check` move to `cases/results.py` without node names |
| `tcs/studies.py` | 3,319 | delete; three case kinds in `cases/` |
| `tcs/design_search.py` | 1,025 | delete |
| `tcs/duty_cycle.py` | 1,897 | delete; the duty sweep is a `cyclic_sweep` with a `duty` list |
| `tcs/plots.py` | 5,051 | delete; three chart modules and one HTML template |
| `run_study.py` | 1,171 | delete; `thermal.py` and `tcs/cli.py` |

Size targets: no module above 300 lines except the HTML template; about 4,500 lines of
new Python against 15,600 deleted. Conventions as today: SI, kelvin inside, ASCII, full
annotations under mypy strict, docstrings everywhere, `@dataclass(slots=True)`, no
`**kwargs`, no dispatch tables, 100 columns, relative imports inside `tcs`. Everything
below `cli.py` is pure except `geometry/cache.py`, `report/*` and the loaders; only
`cli.py` decides where files go.

## 14. The agent edit workflow

Rules for the agent (they go in `graphs/README.md`):

1. Never edit `baseline.json` for a design change. Copy it, change `name` and
   `description`, edit the copy.
2. Change numbers and records only in the graph file. Never compute a derived value by
   hand if a form exists that lets the tool compute it (`size_m`, a bar part, `count`).
3. Every new or changed value gets a `tag`, and a `src` or a `note` that says why.
4. After every edit: `fmt`, then `check`. Fix every ERROR. Read every WARN and either
   fix it or say in the hand-over why it stands.
5. Hand over: the text diff of the graph file, the output of `diff` against the parent
   configuration, and the path of `view.html`.

Recipes:

| Edit | Steps |
|---|---|
| **Resize a plate** | change the spans of its faces and edges; change `size_m` of its mass item; change `section_m` or `length_m` of any bar part that runs through it; if a neighbour's face was in contact and is now exposed (or the reverse), add or remove that face. Rule M3 flags a mass that was not updated; G3 and G5 flag faces that now overlap or show a back side |
| **Move a part set into a face** (Jetson, motor, lens front) | change the spans of the part's surface and the matching `cutouts` entry of the host face. G3 (overlap) or G5 (gap) stops a mismatch |
| **Add a node** | add the node with `mass`, its exposed `surfaces`, optional `power_w` and `limits_c`, and `view_xy`; add at least one conductor; add cutouts where it covers other faces. T1 and T2 stop an orphan or a massless node |
| **Delete a node** | remove the node, every conductor that names it (S4 stops the run otherwise) and every cutout made for it. If its mass was real, M1 now reports the missing kilograms |
| **Change a link** | edit the part that changed (strap rating, bolt count), not the series result |
| **Add exposed plate area** | add `plate_margin_*` surfaces to the plate; add the same rectangles as cutouts of `deck` and `tray_top`; update the plate mass item |
| **Exempt a surface from the coating** | add `fixed_optics` with `why` |

Owner review of a change, in order:

1. The text diff of the graph file (a few lines; one record per line).
2. `thermal.py diff parent child`: what the edit did to the network. Example for 3.9:
   "plate: area 0.0234 -> 0.0634 m^2; `rad:plate:space` 0.0036 -> 0.031 m^2 (az93);
   `strap_camera` 0.160 -> 0.308 W/K; deck: area 0.078 -> 0.038 m^2; no other link moved
   by more than 2 percent". (The areas and the strap value follow from the edit; the
   radiation numbers are illustrative.)
3. `view.html`: the geometry tab for placement, the graph tab for the links, the
   validation tab for findings and for the list of exceptions and assumed values.
4. After `run`: the four chart types, and the last part of the `diff` output, which
   subtracts `summary.csv` of the parent.

## 15. Tests

One test file per module, mirroring `tcs/`. Kept as they are apart from imports:
`test_env.py`, `test_radiation.py`, `test_network.py`, `test_solve.py` and the core
part of `test_review_m1.py`. Deleted with their modules: `test_finishes.py`,
`test_payload.py`, `test_boundaries.py`, `test_studies.py`, `test_plots.py`,
`test_review_m2.py`.

| Area | Tests |
|---|---|
| `graph/load`, `validate` | the baseline loads clean; one test per rule, each made by one in-memory mutation of the baseline (remove a mass, duplicate an id, misspell a key, flip a normal, drop a cutout) that must produce exactly that finding |
| `graph/derive` | heat capacity and series, bar and count conductance against hand values; the baseline totals (6.1 kg, 4834.7 J/K) |
| `graph/fmt` | `fmt` of a formatted file is the same bytes; load of `fmt` output equals the input |
| `geometry/rects` | area is conserved by tiling; a cutout at an edge, at a corner, two cutouts; pose rotation of the imaging box gives the present operating box |
| `geometry/trace` | two parallel and two perpendicular rectangles against the closed forms already in `radiation.py`; a convex box alone sees only space; weighted reciprocity keeps rows at 1; same seed, same result; adding a far surface does not change the factors between two near ones |
| `geometry/visibility` | no blocker: 1 in the front hemisphere; an infinite-like wall: sky fraction equals 1 minus the closed-form view factor; agreement with the trace on the baseline |
| `cases/envload` | a convex box alone: absorbed load equals `alpha A` x today's `face_fluxes`, exactly; energy bookkeeping closes (rule E3); a face behind a wall gets no direct Sun when the Sun is behind the wall |
| `cases/schedule` | duty x period integrates to the right energy; clipping to the sunlit arc; power steps land on the time grid |
| `cases/*` | a two-node network with an analytic answer through each case kind; point picking by margin |
| `report/*` | each chart function returns a figure with one panel per node and the expected number of lines; the HTML contains the data block, no `http` reference, and parses |
| end to end | `run --quick` on the baseline finishes, writes every expected file, no ERROR finding |
| golden | resolved graph of the baseline: areas, heat capacities and conductances to 1e-9; view factors and links within the Monte Carlo band |

## 16. Migration and regression

The old code stays in place and untouched until the regression is signed off; the new
modules live in new sub-packages, so both import side by side.

**Step 1. Reference export.** A throwaway script `migration/export_legacy.py` runs the
present code at `CORNER_NOMINAL` with `finish_state = AGED`, for the three coatings on
the surfaces that are swept today (kickplates, backstop, edges, cover), and writes
`tests/data/legacy_reference.json`: node heat capacities, conductor values, radiation
links, per-surface absorbed power, and node temperatures for the reference cases below.

**Step 2. Regression graph.** `tests/data/legacy_baseline.json` is `baseline.json` plus
`fixed_optics` on the surfaces that are black anodize in the present model (cavity
interior, imaging assembly, Jetson and motor faces; 0.70 / 0.855). The exception
mechanism is what makes a like-for-like comparison possible. `graphs/baseline.json`
itself carries no exception.

**Step 3. Gates.** The method changes on purpose where the brief demands it (geometry
instead of fractions), so "reproduces the present model" is split into what must be
exact and what must be explained.

| Gate | Compared | Pass |
|---|---|---|
| R1 | heat capacities, conductances, power by mode, limits | 1e-5 relative (rounded masses); conductances 1e-9. Already met by the example |
| R2 | radiation links, payload alone, new surfaces merged into the present model's radiosity groups (a few lines in the regression script) | every node-pair factor within 1 percent or 3e-5 m^2. Already met in the prototype (worst 2.6e-5 m^2) |
| R3 | "dark sky": payload alone, no Sun and no Earth, full power, steady state and one 6 h transient, three coatings | every node within 0.5 K. The remaining difference is the radiosity grouping of R2 |
| R4 | payload alone with environment, +XVV, beta 0 and +/-75, hot set, 50 percent duty, repeating orbit | absorbed power of every exterior face identical (1e-6 relative; the method is the same there); total absorbed inside the cavity within 10 percent; every node within 2 K |
| R5 | on-facility hot at beta 0 and +75 and cold at beta 0, present model as it is | no pass number. A table of every node, old and new, with the difference attributed to: deck view from the trace instead of the strip formula; wall instead of a 75 percent fraction; direct Sun traced into the cavity; shading by the deck and the wall |
| R5b | same, with the present model's `plane_view` and `blocked` inputs set to the fractions the new trace found | every node within 2 K; what remains is the cavity treatment |

R1 to R4 are automated tests while both code bases exist. R5 and R5b produce
`migration/regression_report.md` for the owner. Present values to expect in the "old"
column of that report (present baseline, aged finishes, nominal values, hot, 50 percent
duty; from a run of the present code): visible camera orbit maximum 58.6 C at beta 0 and
62.6 C at beta +75; Jetson orbit maximum 70.2 C at beta +75.

**Step 4. Switch over.** After the owner accepts the R5 report: delete the old modules
and their tests, delete `migration/` except the report, move `RESULTS.md`, `results/`
and `core_breakdown.html` to `archive/`, update `README.md` and `INPUTS.md`, run the
baseline and commit `graphs/baseline.json` and `study.json`.

Order of building, each step leaving the tests green: (1) `graph/` loader, derive,
static validation, `fmt`, the baseline file (gate R1); (2) `geometry/` and the core
extensions (gate R2); (3) `resolve`, `diff`, the viewer; (4) `cases/` (gates R3, R4);
(5) charts and heat-flow pages; (6) R5 report and switch over.

## 17. The other files in the folder

| File | Fate |
|---|---|
| `INPUTS.md` | stays the record of what the owner stated and what research found, with its tags. Edits: section 1 and 8A.1 name the three candidate coatings and their 6-month values; a new short section "Where each input is used" maps sections to `graphs/baseline.json` and `study.json`; the sentence "single source of truth for every input" becomes "source of every GIVEN and researched value; the numbers the model runs are in the graph and study files, each with a `src` that points here". Rule P2 keeps the pointers valid |
| `RESULTS.md` | archive. It reports the old study (corners, anodize, design search). The new tool writes charts and tables, not conclusions; conclusions are the owner's |
| `results/` | archive `summary.json`, `figures/`, `tables/` (the tables are already deleted in the working tree). New output goes to `runs/` |
| `research/` | unchanged. `research/scoping/` stays unlinted. The environment pair tables removed from `env.py` are already in `research/orbital_heating.md` |
| `core_breakdown.html` | archive beside `RESULTS.md`. It is a review of the present core; this design takes up its points on cutouts, back-hit accounting, weighted reciprocity, traced sunlight and the data file for environment sets. Its proposals to change the Newton iteration, the switch event timing and the periodic solver are not taken up now (section 18) |
| `README.md` | rewritten: what the tool is, the five commands, the layout, the conventions |
| `.gitignore` | `runs/`, `cache/` |

## 18. Deliberately left out

- Low, nominal and high values, corners, new-against-aged finishes (owner decision).
- Any finish other than the three coatings; finish names on surfaces.
- Non-rectangular or non-axis-aligned surfaces in the file (cylinders, discs, tilted
  plates). Lens fronts stay squares of equal area, as today.
- Automatic contact detection, automatic cutouts, automatic node layout, solid-body
  primitives that generate faces. Explicit records plus validation instead.
- Specular reflection; wavelength bands beyond solar and infrared.
- Neighbour payloads on the tray and a uniform station blockage off-facility. They can
  be added as rectangles in a surroundings fragment if wanted.
- A partly transparent blocker (the old "75 percent blocked"). A wall is opaque; its
  size sets how much it blocks.
- A formula for the EPS loss. The EPS watts per mode are written as numbers with the
  rule in `note`; M2 checks the imaging total against the GIVEN 50 W.
- Jetson-as-eclipse-heater schedule, window patterns, Jetson power search.
- Steady-branch enumeration for switches.
- A process pool. One process is enough at this size.
- Changes to the Newton iteration, switch event location and the periodic solver
  (shooting instead of marching). The solver is not the bottleneck: 0.35 s per orbit
  solve.
- A separate site file shared between graphs, a database of runs, a comparison chart
  across configurations (the `diff` table covers it).

## 19. Open questions for the owner

1. **Coating exceptions.** The default now coats every payload surface, including the
   cavity interior and the imaging assembly (black anodize today), the lens fronts, the
   underside of the Jetson board and the motor face. Which of these keep fixed optical
   properties, and with what values?
2. **The single 6-month value per coating.** `INPUTS.md` gives "0.15 -> 0.16, high 0.18"
   (AZ-93), "0.09 -> up to 0.11" (10 mil), "0.08 -> up to 0.10" (5 mil). I used 0.16,
   0.10 and 0.09 with emittance 0.91, 0.85 and 0.78. Should the single value be the
   upper one?
3. **Surroundings as rectangles.** "Starboard blocked" is now one wall, sized to block
   what the old 0.75 fraction blocked for the starboard kickplate, and it is opaque to
   the Sun. The zenith side beyond the 0.45 x 0.24 m carrier plate is open sky, as
   today. Is that acceptable, or can you give rough sizes and distances of the real
   structure (the rest of the carrier, the truss)?
4. **Duty-sweep chart.** Is chart (b) with duty on the x axis the chart you want for the
   duty sweep?
5. **Switched conductors.** Keep the element in the schema (unused in the baseline), or
   remove it?
6. **Off-facility scope.** 24 axis-aligned attitudes, cold environment only, payload
   alone and on the tray. Is the tray variant still wanted, and is dropping the 200
   random attitudes and the warm side acceptable?
7. **Regression acceptance.** Gates R1 to R4 are numeric. For the on-facility cases the
   result is a table of explained differences (R5), because the geometry method changes
   by decision. Is a report you sign off acceptable there?

## 20. Trade-offs I weighed (for the next rounds)

- **Unified trace against keeping "exterior + cavity enclosure".** Keeping the present
  split would make the regression exact but keeps opening patches (which must be
  re-tiled when a part moves), the convex-exterior rule and the per-direction
  fractions, all of which are the hand-made parts the owner cannot inspect. The
  prototype shows the unified trace reproduces the present radiation network to 1
  percent, so the split buys nothing.
- **Visibility map against a scalar sky fraction.** The scalar is 20 lines instead of
  150 and equals the present model for outer faces, but it is wrong for every cavity
  face (4.2). Decision 3 asks for loads from geometry; I would not ship the scalar.
- **Spans against centre, size, normal.** Centre and size read more like a drawing
  title block; spans make contact and alignment visible and make "lengthen this plate"
  one edit. The resolved graph gives centre and size anyway.
- **Explicit cutouts against automatic hidden-area removal.** Automatic is less typing
  but hides a decision the owner should see, and it needs solid bodies to be well
  defined. Explicit plus G3 and G5 is checkable.
- **Parts in series against one number per conductor.** One number is the smallest
  schema, but the agent would then do the series arithmetic off-file where no one can
  review it. Same reasoning for `size_m` masses and bar parts.
- **Surroundings inside the graph file against a shared site file.** A shared file
  avoids copies but splits the network the owner inspects across two files and makes
  the footprint cutout a cross-file dependency. I chose one file.
- **One `study.json` against separate coating, environment and case files.** One file
  of about 80 lines is easier to snapshot into a run folder and to point at. Splitting
  is cheap later.
- **Authored `view_xy` against automatic layout.** It puts drawing data in a physics
  file, but a stable picture is what makes visual review between iterations work.
- **Steady survey against repeating-orbit survey off-facility.** 360 repeating-orbit
  solves per survey would cost about 4 min; the steady state of the orbit-average loads
  costs under a second and the governing points are then solved as repeating orbits.
- **Supporting switches.** Section 5. Cheap to keep because the core has them; easy to
  remove if unwanted.
