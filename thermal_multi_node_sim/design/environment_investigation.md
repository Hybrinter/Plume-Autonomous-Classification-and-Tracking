# Environment representation: investigation and recommendation

**Status: investigation only. No existing file was changed and no code was written.**
Question: how should the tool represent the surroundings of the payload on the facility
and off the facility, given that the two phases seem to need opposite things (fixed views
with a strong thermal connection, against changing views with a weak connection)?

Tags as in `INPUTS.md`: GIVEN, DERIVED, VERIFIED (source opened), SNIPPET (search-result
text only), ASSUMED, OPEN. Three more words are used for my own numbers:

- MEASURED-OLD: read from the tables of the first study (`s1_screening.csv`, `s3_maps.csv`
  at commit 6fe264a; the results of that study and these tables are no longer in the
  repository, only in its git history). They come from the old model with its per-direction
  blockage assumptions. They are used here for the size of an effect, not as a reference.
- ESTIMATED: from a throwaway script written for this note (not in the repository). It uses
  `tcs.env.face_fluxes` for the Sun and Earth loads and an isothermal box (5 faces,
  0.135 m^2, AZ-93 0.16 / 0.91) or a box-plus-tray pair. Good to a few K for the bulk, not
  for single parts.
- NOT CHECKED: stated where it applies.

---

## 1. Recommendation

Split the surroundings by distance, not by phase. **Near things** (within about 1 m: the
tray, a carrier plate, a neighbour carrier) are a few surfaces in the environment file and
are ray traced with the payload, as the spec already does. **Far things** (the station) are
not geometry at all: they are **blocked regions of the sky**, written as directions in
station axes (a cone, or an azimuth-elevation patch), each tied to a boundary node that has
a temperature. This is the form your polar plots already have. A blocked region stops the
payload radiating to space in those directions, returns infrared at the node temperature,
shades the Sun when the Sun is inside it and hides the part of the Earth behind it. The
thermal connection is one conductance (`mount`) to a node of the environment: a **boundary
node** for the carrier (strong or isolated, the temperature is prescribed) and a
**diffusion node** for the tray (it floats; the arm is left out). No ISS model, no transfer
path, no waypoints: the transfer is the tray under an open sky with the orientation
surveyed, and the worksite is the same tray under the sky of ELC-3. The clash you describe
goes away because the two phases use the same four concepts with different content.

| | On-facility | Off-facility, transfer | Off-facility, worksite |
|---|---|---|---|
| Views | sky regions in station axes: zenith hemisphere at the carrier temperature, a cone to starboard at a station temperature; port, ram, wake open. No geometry needed | open sky. The only geometry is the tray plate (and neighbours on it if known). Orientation unknown: 24 orientations surveyed | the tray plate, plus sky regions for the station as seen near ELC-3 (same kind of lines as on-facility). Regions stay fixed to the station while the 24 orientations of the tray are surveyed |
| Thermal connection | `mount` conductance to the boundary node `facility` (0 / 30 C). The heat flow into the facility is reported | `mount` conductance to the diffusion node `tray` (heat capacity, two radiating faces, its own finish). Nothing between tray and station | as transfer, plus one optional conductor from the tray to the station node |
| You supply | the blocked regions read from the polar plots (direction, size); a hot and a cold temperature for the station; the mount conductance; how the payload is turned on the carrier | tray size, finish, mass; conductance payload to tray; neighbours if known | the same tray; which part of the sky the station fills there (default: copy the on-facility lines); the attachment conductance (default 0.1 W/K) |
| Solved as | repeating orbits against beta (as now) | orientation survey, then a cooldown transient from 20 C | orientation survey; a transient can start from a transfer state file |

---

## 2. Evidence: what drives the temperatures

### 2.1 The scale to compare everything with

The payload trades heat with its surroundings by radiation through a conductance of
4 e sigma T^3 A = 0.27 / 0.45 / 0.70 / 0.85 W/K at -60 / -20 / +20 / +40 C (DERIVED, 0.135 m^2,
emittance 0.91). Every link or view change has to be read against that number. Time
constant unpowered: 3 to 5 h (DERIVED, 4.8 kJ/K).

### 2.2 On-facility

| Effect | Size | How found | Verdict |
|---|---|---|---|
| Conduction to the carrier | Mount 0.05 / 1 / 5 W/K with a 30 C carrier: visible camera maximum 62.6 / 55.3 / 51.5 C, heat into the facility 1.1 / 9.0 / 12.9 W. With a -20 C carrier: 57.2 / 33.7 / 22.5 C. Cold case lens minimum, 0 C carrier: -12.5 / -8.8 / -7.5 C | MEASURED-OLD (`s3_maps.csv`, study S3v) | must capture. One number (0.05 against 1 W/K) decides whether the payload follows the sky or the carrier: 1 W/K is already more than the whole radiative conductance |
| Infrared from the structure that blocks starboard | A white 0.03 m^2 face with 0.75 of its view blocked receives 2.9 W from structure at -50 C and 12.7 W at +50 C (DERIVED). Bulk: +4 against +16 K hot, +6 to +10 against +24 to +38 K cold (ESTIMATED). Old model: structure temperature -60 to +50 C moves parts by 13 K hot and 19 K cold; blocked fraction 0 to 1 moves them by 18 K hot and 10 K cold (MEASURED-OLD) | both | must capture. The temperature of the structure (ASSUMED, a factor 4.4 in emitted power) matters more than the blocked fraction (0.60 to 0.90 is a factor 1.5) |
| The carrier and facility filling the zenith half of what the side faces see | plate only (0.11 to 0.19 of the side-face views): +6 to +11 K. A plane that fills the whole zenith half (0.5): +28 to +43 K | ESTIMATED | must capture, and it must be stated how much of the zenith side is filled. As large as the starboard question |
| Shading of direct Sun by the starboard structure | at beta -75 the starboard face would absorb 6.1 to 6.6 W of Sun (white). Removing it: -7 K powered hot, -11 K idle, -16 K unpowered | ESTIMATED | must capture. It is the published on-facility cold mechanism (MISSE 7B model: cold extreme at high beta with the Sun behind station hardware, VERIFIED in `research/reviews/facility_boundary_review.md`). It is a yes or no per Sun direction, which a blocked fraction cannot express |
| The structure hiding the Earth | 1.6 to 2.2 W on the starboard face; -2 to -5 K | ESTIMATED | comes free with the same sky mask |
| Sunlight reflected by station structure | upper bound 3.4 W on the white starboard face (white wall, reflectance 0.7, fully sunlit, beta +75); +5 K powered, +7 to +9 K unpowered. On the black motor face (0.0049 m^2, absorptance 0.7): up to 2.5 W | ESTIMATED, upper bound | drop as a mechanism. For white faces it equals about +20 K on the hot station temperature, which is inside the +/-50 K that temperature is uncertain by. Open question 3 |
| Station attitude (-XVV, YVV) | up to 16 K | MEASURED-OLD | already handled: the regions turn with the station |
| Exchange between station surfaces, specular reflection, arrays moving within an orbit | not sized | NOT CHECKED | drop |

### 2.3 Off-facility (unpowered, on the tray)

Box-plus-tray estimate: anodized 1 m^2 tray, 1 W/K mount, cold flux set, 24 orientations x
5 betas. Bulk payload temperature -81 to 0 C, median -40 C (ESTIMATED).

| Effect | Size | How found | Verdict |
|---|---|---|---|
| Orientation and beta | spread over the 24 orientations at one beta: 11 to 58 K. Old model, coldest lens per orientation: -72.6 / -47.9 / -32.9 C (minimum / median / maximum) | ESTIMATED, MEASURED-OLD | must capture: the survey that the spec already has |
| The tray | finish white / anodized / bare low-emittance: mean -20 / 0 / +57 K. Tray against no tray: mean 23 K, up to 72 K. Mount to tray 0.05 against 5 W/K: mean 12 K against 4 K off the 1 W/K case, up to 35 K. Old model: lens minimum -47 to -81 C over tray finish and conductance; tray conductance alone 31 to 64 K at its screening point | ESTIMATED, MEASURED-OLD | must capture, as real surfaces with a finish and a floating temperature. The largest unknown of the phase |
| The Sun shadowed by the station all orbit | median -45 K, but the coldest case moves only from -81 to -89 C | ESTIMATED | a bound, not a path. One sky region does it (3.3) |
| Infrared from station structure | 0.1 of every view at -40 C: at most 6 K. 0.3 at 0 C: mean +14 K, maximum +35 K. 0.5 at 0 C: mean +22 K. Old model, -40 C: +3 / +8 / +15 K at 0.1 / 0.25 / 0.5 | ESTIMATED, MEASURED-OLD | matters only where the station fills 0.3 or more of the sky: the worksite, not the arm |
| Conduction through the arm or the worksite attachment | 0.1 W/K to a body at -40 or +20 C: at most 1.3 and 3.1 K. 0.5 W/K: mean 4 K, maximum 13 K. 2 W/K: mean 12 K, maximum 31 K. The tray's own radiative conductance is 3.7 to 6.2 W/K | ESTIMATED; link values ASSUMED, no source found | drop for the arm. One optional conductor for the worksite |
| The order and timing of stations along a path | from 20 C the bulk is within 5 K of a -80 C equilibrium after 16 h. With 12 h per station each station ends within 1 to 6 K of its own equilibrium | ESTIMATED, single node | a path adds nothing for dwells of a day or more. For a fast transit the question is the cooldown curve, which is a `transient` case |

### 2.4 What follows

1. On-facility the result is set by three things of about equal weight: the mount
   conductance, how much of the sky is filled by structure and at what temperature, and
   whether that structure shades the Sun. All three are direction-and-temperature
   statements. None needs positions in metres.
2. Off-facility the result is set by the orientation and by the tray. The station changes
   the coldest case by about 8 K (shadow) and warms it by 0 to 15 K on the arm. The lens
   limit is missed by 50 K or more in every variant, so no station model changes the
   conclusion. Fidelity spent on a transfer path is fidelity spent on the third-largest
   term while the two largest are unknown (orientation: OPEN, tray finish: ASSUMED).
3. The inputs do not support ray-traced station geometry. Structure temperatures are ASSUMED
   over -60 to +60 C. Positions are ASSUMED: the height of the site above the truss, 2 to
   4 m, alone moves the nadir blockage from 0.75 to 0.50 (reviewer strip estimate). A trace
   that is exact to 0.01 on geometry that is uncertain by 0.15 does not improve the answer.
4. Treating the station as directions is accurate for this payload. For an object 1 m or
   larger at 0.3 m or more, the view factor averaged over a 0.20 x 0.15 m face differs
   from the view from the face centre by at most 0.004. Between the two ends of the
   payload the edge of an object shifts the view by 0.05 at 1 m, 0.025 at 2 m, 0.013 at
   4 m. With the 2000 directions the spec already uses, the view of a cone is right to
   0.005 (ESTIMATED, numerical checks). So: closer than about 1 m, enter surfaces; farther
   than about 2 m, enter regions; in between either will do.

Not checked: the scheme of section 3 is not prototyped end to end (only the direction
count and the parallax were tested). No polar plot was seen. Station temperatures, the
tray, and every attachment conductance are assumed.

---

## 3. The recommended representation

### 3.1 Concepts (four, shared by all environments)

| Concept | In the file | Already in the spec |
|---|---|---|
| Environment node | `nodes`: `boundary` (a temperature per flux set) or `diffusion` (a heat capacity) | yes |
| Conductor | `mount` (payload to an environment node) and an optional `conductors` list between environment nodes | `mount` yes; `conductors` new, same record as in a graph file |
| Near surface | `surfaces` on a node, in the site frame, ray traced | yes |
| Sky region | `sky`: a set of directions in station axes tied to a boundary node | new |

**Sky region.** Station axes are +x ram, +y starboard, +z nadir in +XVV.

```json
{"id": "starboard", "node": "station", "shape": "cap", "toward": "+y", "half_angle_deg": 60.0, "tag": "ASSUMED"}
{"id": "truss_below", "node": "station", "shape": "patch", "az_deg": [20.0, 160.0], "el_deg": [-70.0, -20.0], "tag": "ASSUMED"}
```

- `cap`: all directions within `half_angle_deg` of `toward` (an axis name or a vector).
- `patch`: an azimuth range and an elevation range. Azimuth from ram (+x) toward starboard
  (+y); elevation from the horizontal plane, positive toward zenith. This is the reading
  unit of a polar plot.
- Where regions overlap, the one listed first owns the direction.
- A region is black and has the temperature of its node. It does not reflect sunlight.
- Reading aid: a flat face that looks at the centre of a cap has sin^2(half angle) of its
  view filled: 30 / 45 / 60 / 75 / 90 deg give 0.25 / 0.50 / 0.75 / 0.93 / 1.00. A face at
  right angles to it gets 0.03 / 0.09 / 0.20 / 0.34 / 0.50. So "starboard 0.75 blocked" is
  a 60 deg cone, and the ram, wake and nadir faces then each lose 0.20 of their view too.
  The old per-face fractions gave them nothing.

**Frame rule.** Near surfaces are in the site frame and move with the payload. Sky regions
are in station axes and stay with the station. On-facility the two frames are the same. In
a `free` environment the survey turns the tray and payload through the 24 orientations and
the regions stay where they are. That is what "unknown orientation near the station" means,
and it costs no extra ray trace (3.4).

### 3.2 On-facility: no geometry

```json
{
  "schema": "tcs-env/1",
  "name": "on_facility",
  "frame": "Station axes at the site, metres. Origin at the centre of the mount footprint. In +XVV: +x ram, +y starboard, +z nadir.",
  "attitude": {"kind": "station"},
  "placement": {"origin_m": [0.0, 0.0, 0.0], "rotate": [], "tag": "GIVEN", "src": "INPUTS 3.1"},
  "mount": {"to": "facility", "g_w_per_k": 0.05, "tag": "ASSUMED", "note": "isolating washers"},
  "nodes": [
    {"id": "facility", "label": "Carrier and facility", "kind": "boundary", "temp_c": {"hot": 30.0, "cold": 0.0, "tag": "GIVEN", "src": "INPUTS 2.2"}},
    {"id": "station", "label": "Station structure", "kind": "boundary", "temp_c": {"hot": 50.0, "cold": -50.0, "tag": "ASSUMED"}}
  ],
  "sky": [
    {"id": "zenith_side", "node": "facility", "shape": "cap", "toward": "-z", "half_angle_deg": 90.0, "tag": "GIVEN", "src": "INPUTS 3.1", "note": "carrier and facility block zenith"},
    {"id": "starboard", "node": "station", "shape": "cap", "toward": "+y", "half_angle_deg": 60.0, "tag": "ASSUMED", "note": "replace with the regions of the polar plots"}
  ],
  "cases": ["... as in the present example ..."]
}
```

Two nodes, two regions, one conductance. The starboard face then sees: facility 0.50
(the upper half of its view), station 0.375, space 0.125. Port keeps its lower half open;
ram, wake and nadir each lose about 0.10 of their view to the lower half of the starboard
cone. The Sun, the Earth and the infrared follow from the same two lines.
Turning the payload on the carrier is still `placement.rotate`. A carrier plate of real
size or a neighbour carrier is added as a surface on `facility` when wanted; a ray that
misses it falls through to the regions, so nothing is counted twice.

### 3.3 Off-facility: the tray, and bounds instead of a path

```json
{
  "name": "transfer",
  "frame": "Tray frame, metres. Origin at the centre of the mount footprint on the tray; +z away from the tray.",
  "attitude": {"kind": "free", "set": "axis_aligned_24"},
  "mount": {"to": "tray", "g_w_per_k": 1.0, "tag": "ASSUMED"},
  "nodes": [
    {"id": "tray", "kind": "diffusion", "heat_capacity_j_per_k": 18000.0, "tag": "ASSUMED",
     "surfaces": [
       {"id": "tray_top", "normal": "+z", "x_m": [-0.5, 0.5], "y_m": [-0.5, 0.5], "z_m": 0.0, "masked_by": ["mount_footprint"], "finish": "tray_anodize", "tag": "ASSUMED"},
       {"id": "tray_bottom", "normal": "-z", "x_m": [-0.5, 0.5], "y_m": [-0.5, 0.5], "z_m": 0.0, "finish": "tray_anodize", "tag": "ASSUMED"}
     ]}
  ],
  "sky": [],
  "cases": [
    {"id": "survey", "kind": "attitude_survey", "pose": "stowed", "flux": "cold", "schedule": "off", "beta_deg": [-75, -45, 0, 45, 75]},
    {"id": "cooldown", "kind": "transient", "at": {"case": "survey", "pick": "min_cold_margin"}, "start": {"uniform_c": 20.0}, "schedule": "off", "duration_h": 72.0}
  ]
}
```

`worksite.json` is the same file with three additions:

```json
"nodes": ["... tray as above ...",
  {"id": "station", "kind": "boundary", "temp_c": {"hot": 50.0, "cold": -50.0, "tag": "ASSUMED"}}],
"conductors": [
  {"id": "tray_attach", "a": "tray", "b": "station", "parts": [{"what": "worksite attachment", "g_w_per_k": 0.1, "tag": "ASSUMED"}]}],
"sky": [
  {"id": "starboard", "node": "station", "shape": "cap", "toward": "+y", "half_angle_deg": 60.0, "tag": "ASSUMED"},
  {"id": "truss_below", "node": "station", "shape": "cap", "toward": "+z", "half_angle_deg": 45.0, "tag": "ASSUMED"}]
```

**Why no path.** (1) The unknown orientation on the tray is also an unknown orientation
relative to the station, so every waypoint would have to be solved for 24 orientations
anyway. (2) Each dwell of a day or more reaches its own equilibrium (2.3), so a path is a
set of independent places, which is what separate environment files already are. (3) An
unpowered payload that leaves the airlock warm cannot get colder than the equilibrium of
its coldest place, so the coldest place bounds any path through it. (4) The station moves
the result by less than the tray finish and the orientation do.

**The cold bound with the Sun shadowed** is one line added to a copy of either file:

```json
{"id": "arrays_port", "node": "station", "shape": "cap", "toward": "-y", "half_angle_deg": 20.0, "tag": "ASSUMED"}
```

At beta +75 the Sun stays within 15 deg of the port direction all orbit, so this cone
(3 percent of the sky) removes the direct Sun and almost nothing else.

**If a sequence is wanted** it is chained by hand with what the spec already has: the
`cooldown` transient of `transfer` writes a state file; a `transient` in `worksite` starts
from it; the on-facility `unpowered` or `power_on` case starts from that one. The tray
temperature is carried from transfer to worksite and ignored on-facility (rule I1). This
respects the decision against an automatic timeline: no new case kind, no waypoint list.

### 3.4 How it is solved

Nothing changes in the ray trace. Only the split of "escaped" changes.

1. Trace the payload and the near surfaces once per pose, as in 5.6 steps 1 to 3. Compute
   the visibility map (2000 directions in the site frame) as in step 5.
2. For one orientation of the site frame, give every map direction its region (or none) by
   testing it in station axes. This is a lookup, repeated per orientation in a survey.
3. A surface's escape fraction is divided between `space` and the sky nodes in proportion
   to its cosine-weighted visibility in each region. The infrared exchange (step 4) then
   has one black target per sky node beside `space`, and gives links `rad:<node>:station`.
4. Direct Sun on a surface = its visibility toward the Sun, and zero while the Sun is
   inside a region. Each element of the Earth cap is dropped while it is inside a region.
5. In the solar band a region absorbs like space.

Cost per orientation: array lookups and one matrix solve of about 45 x 45 per coating. The
geometry cache key does not contain the regions, so editing the sky never triggers a trace.

---

## 4. Alternatives considered

**(a) A coarse ISS as primitives, ray traced, shared by both phases.** Not chosen.

- Order of size, from public data. Near ELC-3, 8 to 12 primitives: the P3/P4 truss
  (13.7 m long, 4.8 m across, VERIFIED Wikipedia "Integrated Truss Structure"); the ELC-3
  deck (about 14 x 16 ft, on P3 zenith, VERIFIED Wikipedia "ExPRESS Logistics Carrier");
  the facility body with 3 carriers on each of 4 faces (VERIFIED, TAMU-SPIRIT Quick
  Reference Guide 2026; body size ASSUMED about 1 m); neighbour pallet carriers (payload
  volume 0.381 x 0.203 x 0.229 m, 10 kg, 60 W, VERIFIED same guide); the P1 truss (13.7 x
  4.6 m, VERIFIED) with its radiators (about 3.4 x 23 m each, ASSUMED from memory, not
  confirmed); the port rotary joint (10 ft diameter, VERIFIED); the P4 radiator (3.12 x
  13.6 m, SNIPPET); four array wings (34 x 12 m each, VERIFIED) that turn once per orbit;
  P5 and P6 (3.4 and 18.3 m, VERIFIED). For the transfer add 6 to 10 more: the JEM
  pressurized module (11.19 m long, 4.39 m diameter, airlock at one end), the
  logistics module (4.21 x 4.39 m), the exposed facility (about 4 x 5.6 x 5 m) (all
  VERIFIED Wikipedia "Kibo"), Node 2, the Lab, Columbus, S0 (13.4 x 4.6 m, VERIFIED).
  Positions are not in these sources: every one would be ASSUMED. Wikipedia pages were read
  through a summarizing fetch; the guide was read in full.
- The two largest objects by solid angle near ELC-3, the port array wings, move within the
  orbit. The spec leaves moving geometry out, so the model would be wrong exactly where it
  is largest.
- With the orientation on the tray unknown, the payload must be turned relative to the
  station. Station geometry in the trace then means one trace per orientation and place:
  24 x 20 to 35 s (the spec's own trace estimate) for each waypoint, against one trace in
  total with regions.
- It needs what the spec added only for it: two-sided panels, a site-scale viewer, a sky
  view to check the result against the polar plots. Regions are the polar plots.
- It would convert a direction map (the plots) into geometry in order to compute a
  direction map.

**(b1) Blocked fraction and sink temperature per body direction or per face (the old
way).** Not chosen. It is the same amount of input as regions, but: it cannot say whether
the Sun is shaded at a given moment (the old model scaled every load by the open fraction);
it has no meaning for a tilted face, a disc, a cylinder or a cavity surface that looks out
through the aperture, which the new payload geometry has; it is tied to the payload, so it
cannot stay fixed to the station while the orientation is surveyed; and it gave ram, wake
and nadir no share of a starboard blocker (0.20 each for a 60 deg cone).

**(b2) Sky regions for everything, the tray included.** Not chosen. The tray is a floating
body that absorbs sunlight and is 0 to 0.5 m from the payload. It needs an area, a finish
and its own heat balance, so it stays a pair of surfaces.

**(c1) Waypoints with position, orientation and dwell, solved as a sequence.** Not chosen:
see "why no path" in 3.3. It also needs (a).

**(c2) A few representative stations along the path.** This is what is recommended, with
the stations reduced to the two that differ thermally (open sky; the sky at ELC-3) and
written as separate environment files. A station near the JEM airlock was considered and
dropped: the payload is warm when it leaves the airlock and spends hours, not days, there.

**(d) One station file referenced by several environments.** Not chosen for now. With
regions the shared content is two to five lines; an include mechanism costs more than the
copy. Revisit if the region list grows past about ten lines.

**One off-facility file with named skies that each case selects.** A workable variant
(tray written once). Not chosen because it adds a case key and a second meaning of
"environment"; see open question 5.

---

## 5. Changes needed in `DESIGN.md`

Estimated effect: code about neutral (add about 250 lines: `geometry/sky.py` 120, schema 30,
loads 30, resolve 30, validation 40; remove about 250: sky tab, site-scale view, two-sided
panels). Run time: no station surfaces in the trace; a survey with regions adds one small
matrix solve per orientation and coating (milliseconds). Both are estimates, not timed.

| Section | Change |
|---|---|
| Header table | example environments become `on_facility.json`, `transfer.json`, `worksite.json`. `off_facility_free.json` goes (the payload is never off the facility without the tray; "no tray" is not the cold bound: -78 against -81 C, ESTIMATED). `off_facility_tray.json` becomes `transfer.json` and takes the `cooldown` case |
| 1 Summary | the "WHERE it is" line reads: near surfaces, blocked sky regions, boundary temperatures, mount, cases. The radiation bullet adds: the station is entered as blocked regions of the sky, not as geometry. Remove "sky view" from the `view.html` bullet |
| 2, decision 11 | reword: the station is described by the blocked parts of the sky as seen from the site (the content of the polar plots), each with a temperature; only things within about 1 m are surfaces |
| 3 Defaults | item 5: stand-in is a zenith hemisphere at the carrier temperature and a 60 deg cone to starboard at +50 / -50 C. Item 6: the polar plots are the source of the `sky` lines; there is no sky view to compare with |
| 4 | add the revision 3 rows: station surfaces replaced by sky regions; `two_sided` removed; sky tab and site scale removed; environment `conductors` added; example files renamed |
| 5.1 | add `geometry/sky.py` (region shapes, direction test, frame rule; 120). `view_template.html` about 550. Environment file names as above |
| 5.2 | reserved ids unchanged. Region ids are unique with node, surface and conductor ids |
| 5.4 | rewrite. Keep: `frame`, `attitude`, `placement`, `mount`, `finishes`, `nodes`, `cases`, `bars`, `heatflow`. Add `sky` (3.1 of this note: `cap`, `patch`, list order, black, station axes) and `conductors` (graph-file record, both ends environment nodes). State the frame rule of 3.1. A node may have no surfaces. Remove the truss / array / module example and `two_sided`. Replace "a moving part is one position per file" by: a part that sweeps is entered as the region it sweeps or left out; one sky per file. In a `free` environment a case may name the station attitude (default `XVV_POS`); it only places the regions. Replace the table of example environments (3.2 and 3.3 of this note) |
| 5.5 | remove the `two_sided` exception. No new surface shape |
| 5.6 | step 1: "add the near surfaces of the environment". Step 3: keep receiver-only (few surfaces; it also avoids noisy large-to-small factors); the rest of an environment surface's view is divided between space and the regions by its visibility map. Step 4: add the sky nodes as black targets; once per coating, and per orientation in a survey with regions. Step 6: Sun and Earth-cap elements inside a region contribute nothing. Step 7: regions absorb like space. Known limits: add "sky regions are black, isothermal, fixed in time, and reflect no sunlight; objects beyond about 1 m are treated as directions (error 0.05 in view at 1 m, 0.013 at 4 m)" |
| 5.7 | `attitude_survey`: regions stay in station axes while the site frame is turned. Add the chaining example transfer -> worksite -> on-facility. No new case kind |
| 5.9 | `sees` lists sky nodes beside `space` and near surfaces. Rename `sky_fraction` to `space_fraction`. Add a `sky` block: per region its node and its share of the full sphere after overlaps. For a `free` environment the listed values are for orientation 0. `incident_clear` stays (it now shows shading by regions too). Add the mount heat flow (orbit mean and maximum, W) to `summary.csv`, because the facility must not be used as a heat sink |
| 5.10 | remove the sky tab and the payload / whole-site scale switch. The geometry tab shows the payload and near surfaces only. Regions are a table in the tables tab |
| 5.12 | cache key: placed payload and near surfaces only; regions are not in it. Remove the sentence on large station geometry |
| 5.14 | S4: add `sky[].node` and environment conductor ends. New K1: region well formed (half angle in 0 to 180 deg, ranges ordered, unit `toward`), ERROR. K2: a region's node is a boundary node, ERROR. K3: regions overlap by more than 1 percent of the sphere, INFO naming the owner. K4: an environment surface farther than 5 m from the payload, WARN "enter it as a sky region". G4 unchanged for the payload. G7: compare the escape fraction with the map before the split |
| 5.15 | add checks: a face looking at the centre of a cap sees sin^2(half angle); two opposite hemispheres at one temperature bring an unpowered payload to that temperature; the Sun inside a region gives zero direct solar and `incident_clear` unchanged; a nadir cap removes the matching part of the Earth view; turning placement and regions together changes nothing; an environment conductor between two boundary nodes changes nothing |
| 5.16 | replace "Add station geometry: add nodes and surfaces; check the sky tab" by "Change what the station blocks: edit `sky`; check `sees` and the `sky` block of the resolved graph". Review list: drop the sky tab |
| 5.18 | add: an ISS geometry model; a transfer path or waypoints; sunlight reflected by the station; station temperatures that vary within an orbit. Keep the rest |
| Example files | `on_facility.json`: remove `deck`, `station_wall` and the `black` finish; add the two regions (3.2). `transfer.json` and `worksite.json` as in 3.3 |

Unchanged: 5.3 (graph file), 5.8 (study file), 5.11 (charts), 5.13 (commands), 5.17, the
solver, state files, the three case kinds.

---

## 6. Open questions that change the representation

1. **How much of the zenith side does the carrier fill, and at what temperature?** Worth 20
   to 30 K between "the plate only" and "the whole upper half" (ESTIMATED). Default: the
   whole zenith hemisphere at the carrier temperature, as a region. This is your statement
   taken literally and it is the warm end. The alternative is a rectangle of the real
   facility face as a surface, which is the only reason to keep geometry on-facility.
2. **Are the neighbour carriers on the same face to be included?** The facility holds three
   carriers per face (VERIFIED). A neighbour a few centimetres away is a near surface, not a
   region. Default: not in the shipped example; add as boxes on the `facility` node when
   their position is known.
3. **Sunlight reflected by station structure: in or out?** Up to 3.4 W on the starboard
   kickplate and 2.5 W on the black motor face at beta +75 if a white surface to starboard
   is in full Sun (ESTIMATED upper bound). Default: out; raise the hot station temperature
   instead. If you want it in, it is one optional number per region and about 15 lines.
4. **Can the polar plots be read as cones and azimuth-elevation patches?** Default: yes,
   two shapes. If they can only be used as a picture, a gridded mask would be needed, which
   I advise against (a table in an input file, hard to review).
5. **Transfer and worksite as two files, or one off-facility file with named skies?**
   Default: two files (one file is one place; the tray lines are copied).
6. **Where is the tray held at the worksite and how well is it attached?** Default: one
   conductor of 0.1 W/K to the station node, worth at most 3 K. Above about 0.5 W/K the
   attachment needs its own temperature and becomes a real input (4 to 13 K).
7. **Do you want the Sun-shadowed cold bound shipped?** Default: no extra file; the one line
   is documented (3.3). It moves the coldest case by about 8 K while the lens limit is
   missed by 50 K or more.

Not asked because the representation does not depend on it: the station temperatures
(-50 / +50 C is ASSUMED and is the largest on-facility uncertainty, 12 to 27 K), whether
the port arrays intrude on the port view (one more line if they do), and the tray finish.
