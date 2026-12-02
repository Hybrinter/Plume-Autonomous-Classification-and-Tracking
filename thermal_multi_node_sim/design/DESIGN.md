# Thermal tool redesign: design spec (revision 5)

> **Notice (2026-12-02).** This document specifies the coating trade study as it was built
> before December 2026. `thermal_sim_redesign_spec.md` (in this folder) replaces the parts
> that it changes, and `../README.md` describes the tool as it is now. Where the two
> documents differ, the redesign specification applies. The sections that it changes:
>
> - 1 Summary and 2 Decisions this design is built on: the tool is a thermal simulation
>   for design work, not a coating trade.
> - 4.1 Coating values and 4.2 Coating requirements and the viable set: there is no
>   coating axis; silver Teflon 10 mil is an ordinary finish of the graph.
> - 5.1 Files and layout: new folders `cases/` and `configs/`.
> - 5.3 The graph file: the payload: every surface names a finish; an absorptance can be
>   a map `bol`, `eol`.
> - 5.4 The environment file: where the payload is: no `cases`, `bars` or `heatflow`;
>   `temp_c` keyed `high`, `low`; new key `poses`.
> - 5.6 How radiation and Sun/Earth loads are derived: one radiation network, not one
>   per coating.
> - 5.7 Cases: steady states, repeating orbits, transients: case files of their own, one
>   point per case, kinds `bound_hot`, `bound_cold`, `orbit`, `transient`; no sweeps.
> - 5.8 The study file: no `coatings` and no `numerics`; six flux sets with a `side`,
>   `mission_window`, `solar_constant_w_per_m2`.
> - 5.9 The resolved graph: no coating keys.
> - 5.10 The interactive view and the heat-flow map: no coating selector; a new
>   `heatflow` command line.
> - 5.11 Charts: three charts (margins, orbit history, per-orbit peaks); no sweep and no
>   bar charts.
> - 5.12 Outputs, caching, run time: the run folder `runs/<graph>/<cases>/`.
> - 5.13 Command line: no `--quick`, `--steady`, `--only`, `--life`, `--coating`; new
>   `--config-dir`.
> - 5.14 Validation: rules O2 and O4 removed; rules B1 and E8 added; E5 reads the
>   `min_temp_c` of a finish; S5 checks the configuration values.
> - 5.15 Verification and build order, 5.16 The agent edit workflow: no `run --quick`
>   and no `run --steady`.
> - 5.18 Deliberately left out: the solver now changes (its constants are configuration
>   values; a transient runs orbit by orbit).

**Status: proposed, waiting for owner review. No code has been changed.**

History: revision 1 was the merged output of a three-round design council (the round files
are deleted; they are in the git history). Revision 2 added environment files, uncoated finishes, discs and cylinders,
state files and physics-only verification. Revision 3 removed the sky viewer, made the
surroundings representative instead of detailed (section 3) and took checked coating and
uncoated-surface values (section 4). Revision 4 follows the owner's review of revision 3:

- steady states are a case kind of their own and are also solved at every repeating-orbit
  point (5.7);
- each coating has a beginning-of-life and an end-of-life absorptance (5.8);
- the zenith hemisphere of the on-facility example is replaced by the carrier plate and the
  facility underside (3.1);
- the coating requirements, the specular limit among them, were investigated (4.2);
- `INPUTS.md` was updated with datasheet values and checked (4.4);
- the questions for Aegis were collected.

Revision 5 follows the review of revision 4: AZW/LA-II is a fourth coating; the coating
life is chosen when a run is started; every component has four temperature limits and the
lenses a maximum rate of change; loss of power on the facility is a design case; the
carrier and facility values are fields of the environment file, each with its tag (4.6).
The on-facility example follows the Aegis answers of 2026-12-01 (3.1, 4.6). The changes
are listed in 4.8.

Files of this revision. The example files were moved out of this folder into the tool
folder (paths below are relative to `thermal_multi_node_sim/`); only this spec and
`environment_investigation.md` stay here.

| File | Now at | Content |
|---|---|---|
| `baseline_graph.json` | `graphs/baseline.json` | example payload: 16 nodes, 20 conductors, 38 surfaces |
| `environments/on_facility.json` | `environments/on_facility.json` | installed on the carrier: carrier plate, facility underside, blocked sky regions, the mount |
| `environments/transfer.json` | `environments/transfer.json` | on the tray, open sky, unknown orientation |
| `environments/worksite.json` | `environments/worksite.json` | on the tray, attached to the station near the site |
| `study.json` | `study.json` | coatings, orbit, hot and cold flux sets, schedules, numerical settings |
| `environment_investigation.md` | (stays here) | the investigation behind section 3 |

Research notes behind this revision, all under `../research/`: `coating_values_check.md`,
`uncoated_surface_optics.md`, `coating_requirements.md` (new), `zenith_view.md` (new).

---

## 1. Summary

The tool takes three kinds of input file and holds no hardware in code.

```
graphs/<name>.json         WHAT the payload is     nodes, masses, power, limits, surfaces, conductors
environments/<name>.json   WHERE it is             near surfaces, blocked sky regions, boundary temperatures,
                                                   how the payload sits there, mount, the cases to run
study.json                 WHAT is always the same coatings, orbit, hot/cold flux sets, schedules, numerics
```

- **You try a design by running a graph file.** A new configuration is a copy of a graph
  file with edited records. Nodes, sizes, positions and connections are all file content.
- **You choose where it is and how old the coating is when you start a run.**
  `run graphs/x.json --env on_facility --life eol`. With no `--env`, every file in
  `environments/` is run; with no `--life`, both beginning and end of life. Environments
  are solved independently of each other. The examples are `on_facility`, `transfer` and
  `worksite`.
- **Transient behaviour is the main result; a steady state stands beside every number.**
  Three case kinds: `steady_sweep`, `cyclic_sweep` (a repeating orbit) and `transient`.
  Every repeating-orbit point also solves the steady state of its orbit-mean loads, so the
  tables show orbit minimum, maximum, mean and steady value side by side. `run --steady`
  gives the steady numbers alone in seconds, for quick design steps.
- **The payload's own radiation is derived from its geometry.** Surfaces are rectangles
  (any orientation), discs and cylinders. One ray trace gives view factors and shading.
  Nothing is labelled "exterior" or "cavity" by hand.
- **The station is not geometry.** It is a short list of blocked regions of the sky, each
  with a temperature: the content of a polar plot. Only things within about a metre (the
  tray, the carrier plate, the facility underside) are surfaces.
- **The thermal connection to the surroundings is one conductance** (`mount`) to a node of
  the environment: a boundary node for the carrier, a floating node for the tray.
- **One coating covers every payload surface that does not name a fixed finish.** The
  fixed finishes (lens glass, camera bodies, Jetson board, motor face, bare copper) are a
  short table at the top of the graph file. Each of the four coatings has two absorptances,
  beginning of life and end of life.
- **A resolved graph** per environment and pose prints every derived number. This is the
  file you check; `diff` compares two of them.
- **An interactive `view.html`** (one self-contained file): graph, geometry, tables,
  validation findings. The heat-flow map is the same page with watts on the links.
- **Four plain chart kinds** per environment: temperature against time, minimum, maximum
  and steady value against beta, duty or orientation, coating comparison bars, heat-flow
  map. No verdict text.
- **Initial conditions are definable**, so phases can be chained by hand through state
  files. Nothing is chained automatically.
- **Four temperature limits per component:** survival cold and hot, operating cold and
  hot, and where given a maximum rate of change. A limit that does not exist is left out.
- **Loss of power is a design case.** On the facility, power can go at any time and for
  any duration; the example solves where the payload settles, how fast it cools and what
  happens when power returns.
- **The tool needs no answer from Aegis.** Every carrier and facility value is one field
  in an environment file. An assumed value is listed in the validation report, with a
  bracket to try (4.6).
- **Six commands:** `check`, `run`, `plot`, `heatflow`, `diff`, `fmt`.

Code: the solver (`network.py`, `solve.py`) is kept unchanged; it already has the steady,
transient and repeating-orbit solves. `payload.py`, `boundaries.py`, `finishes.py`,
`studies.py`, `duty_cycle.py`, `design_search.py`, `plots.py` and `run_study.py` (15,561
lines) are deleted. The replacement is estimated at about 6,000 lines in modules of at most
about 300 lines each.

**Honest status.** The council prototyped the ray trace over rectangles, Sun/Earth loads
through a visibility map, and the example graph's masses and conductances. Not prototyped:
discs, cylinders, holes by ray rejection, receiver-only environment surfaces, sky regions,
environment files, state files, the viewer and the charts. Run time and code size are
estimates. The effect sizes in section 3 are estimates from simple box models and from the
first study's tables.

## 2. Decisions this design is built on

1. The graph is a `.json` file; one file is one configuration.
2. No sizing or connection parameter in code.
3. The payload's radiation and Sun/Earth loads come from geometry in the files; a resolved
   graph for checking.
4. Single values; no low/nominal/high bands. Every coating has a beginning-of-life and an
   end-of-life (6 months) absorptance; which one is run is chosen when the run is started,
   for any environment. Only the flux sets keep a hot and a cold value.
5. Cases: on-facility powered against beta, duty-cycle sweep, off-facility unpowered,
   power-on and startup. **Transient behaviour is the primary result. Steady states are
   kept as bounds, as a check of the solver and as quick reference numbers,** and as the
   series of steady problems that finds the hot and the cold case off-facility. Power can be
   removed at any time and for any duration, so the unpowered state on the facility is a
   design case. No design
   search, tornado, lever sweeps or decision matrix.
6. Charts: temperature against time, min/max against beta, coating bars, heat-flow map.
7. Interactive HTML view and a validation report. No sky viewer.
8. Restructure in place in `thermal_multi_node_sim/`, standalone, physics core reused.
9. Coatings: AZ-93, AZW/LA-II, silver Teflon 5 mil, silver Teflon 10 mil (the tapes with
   their limitations noted). One finish on every exposed
   surface, except lens fronts, Jetson, camera bodies, thermal straps and motor face.
10. Three environments (on-facility, transfer, worksite) in separate files, solved
    independently; initial conditions are definable so that results can be chained by hand.
11. The surroundings are representative, not detailed: near surfaces, sky regions and one
    mount conductance. No station geometry model and no transfer path.
12. The payload geometry and configuration will be redefined with another agent; the tool
    only has to be configurable. `graphs/baseline.json` is an example.
13. Shapes: rectangles at any orientation, discs and cylinders.
14. Switched conductors stay as an optional element.
15. The numbers of the first study are not important; verification is by physics checks.
16. The gap pad sizes and the way the Jetson is mounted are set aside for now.
17. Every component has four limits: survival cold, survival hot, operating cold,
    operating hot. The lenses also have a maximum rate of change of 2 C per minute.
18. The facility's 0 to 30 C sensor estimate is set aside. Aegis cannot share the station
    thermal model and gives no carrier temperature, so the carrier temperature stays an
    assumed value.
19. The provider's -46 to +55 C range is a design recommendation, not a requirement. The
    Aegis reply of 2026-12-01 quotes -46 to +50 C as a range that payloads passively
    withstand. You do not use it as a boundary temperature: it is a range for the design of
    the experiment, not the actual temperature of the PC. The grey band on the charts stays
    -46 / +55 C.
20. The carrier's 60 W is not shared. The strap ends use indium.
21. The on-facility example is at ELC-3 Site 3 (the inboard site), in nadir slot N3. The
    facility guide does not say which end of the nadir face N3 is; the example takes the
    ram end.
22. The payload supplies its own isolators (insulating washers and bushings) at the PC
    interface. The PC stays a fixed-temperature boundary node.

## 3. How the surroundings are represented

The split agreed in the review of revision 3 (`environment_investigation.md`): the
surroundings are divided by distance, not by phase.

- **Near things** (within about 1 m: the tray, the carrier plate, the facility underside, a
  neighbour) are a few surfaces in the environment file, ray traced with the payload.
- **The station** is a list of blocked sky regions in station axes, each tied to a node
  with a hot and a cold temperature. A region stops the payload radiating to space in those
  directions, returns infrared at its temperature, shades the Sun while the Sun is inside
  it, and hides the Earth behind it.
- **The thermal connection** is the `mount` conductance to an environment node.

| | On-facility | Transfer | Worksite |
|---|---|---|---|
| Views | known and fixed: the carrier plate and the facility underside as near surfaces; three sky regions at a station temperature (the ExPA plate and ELC deck above the mount plane to port, the ELC wall to port, far structure below the horizontal to starboard) | open sky; the only geometry is the tray plate; 24 orientations are an axis of every sweep | the tray plate, plus sky regions for the station near the site; regions stay fixed to the station while the tray orientation is varied |
| Thermal connection | `mount` to the boundary node `facility` (+45 / -35 C, assumed); the heat flow into the facility is reported | `mount` to the floating node `tray`; the arm is left out | as transfer, plus one weak conductor from the tray to the station |
| You supply | the blocked regions read from the polar plots (document EC-4833); a hot and a cold station temperature; the mount conductance; how the payload is turned on the carrier; what Aegis answers (4.7) | tray size, finish, mass; conductance to the tray | what the station fills there; the attachment conductance |

**Why there is no station model and no transfer path.** These are estimates, good for the
size of each effect:

| Finding | Number |
|---|---|
| On-facility, the mount conductance is the term to get right | in the first study's tables (its own, earlier geometry), 0.05 / 1 / 5 W/K to a 30 C carrier put the visible camera at 62.6 / 55.3 / 51.5 C. 1 W/K already exceeds the payload's whole radiative conductance (0.27 to 0.85 W/K) |
| The station's temperature matters more than its exact outline | a face that is 0.75 blocked receives 2.9 W from structure at -50 C and 12.7 W at +50 C. The blocked fraction itself is known only to about 0.60 to 0.90 |
| Off-facility is set by orientation and by the tray | orientation spreads the bulk temperature by 11 to 58 K; the tray finish moves it by -20 to +57 K; a full Sun shadow by the station moves the coldest case by about 8 K; a 0.1 W/K arm link by at most 3 K |
| A path adds nothing for dwells of a day or more | from 20 C the payload is within 5 K of equilibrium after about 16 h, so each place along a path is its own steady problem; the coldest place bounds any path through it |
| Treating the station as directions is accurate for a payload this small | error in a view of 0.05 for an object at 1 m, 0.013 at 4 m |

**The transfer path as a series of steady problems.** In `transfer` and `worksite` the cases
`steady_cold` and `steady_hot` solve the steady state of the unpowered payload for 24
orientations x 5 beta angles x 4 coatings (480 steady solves each, a few seconds). The
coldest and the warmest of them are the cold and the hot case of that place. A repeating
orbit and a cooldown are then run at those two points only, which gives the transient
behaviour where it matters. One more place along the path (for example in the full shadow
of the station) is a copy of the environment file with other sky regions.

**If a sequence is wanted**, it is chained by hand: the `cooldown` case of `transfer` writes
a state file; a case in `worksite` starts from it; an on-facility
`transient` case starts from that one (5.7).

**What this is not.** The sky-region scheme is designed, not prototyped. No polar plot was
seen. Station temperatures, the tray, the facility layout around the carrier and every
attachment conductance are assumptions in the example files.

### 3.1 The mount side on-facility (`../research/zenith_view.md`, `../research/site3_geometry.md`)

Revision 3 took everything behind the mount plane as one hemisphere at the carrier
temperature. The investigation found that this is not adequate, and the example file now
holds a representative geometry instead.

**What is there.** The ELC deck stands upright on the truss; the facility sticks out
sideways from it and has its own nadir face; the payload carrier (PC) hangs from that face.
The PC plate is 0.445 x 0.241 m (read from the facility guide). The payload's 0.200 m
length fits across the 0.203 m usable width with 1.5 mm to spare per side, in the
orientation you stated.

**Site and slot.** Aegis places the facility on ELC-3 Site 3 (GIVEN 2026-12-01, Aegis).
Site 3 is the inboard ExPA site, PFAP3, with ram and zenith viewing. Its interface face is
-y: the facility projects to starboard, and the ELC is on its port side (VERIFIED,
Proposer's Guide). PFAP3 is at the ram end of the ELC deck, so the deck and its equipment
extend toward wake and nadir. Your earlier statement "ISS structure blocks the starboard
view; port, ram and wake see deep space" (`INPUTS.md` 3.1) is set aside until the polar
plots of document EC-4833 are seen.

The facility is roughly 1.168 x 0.864 x 0.965 m (46 x 34 x 38 in; GIVEN 2026-12-01,
Aegis). The 0.965 m (38 in) lies along y, away from the ELC (DERIVED). Which of 46 in and
34 in lies along ram-wake is not known; the example takes 0.864 m (34 in) along x
(ASSUMED). Three nadir slots then have a pitch of 0.288 m, inside the 0.25 to 0.29 m read
from the MISSE photo (`zenith_view.md` 2.3). Aegis offers slot N3 as probably best for
Earth viewing, and the example uses it. The facility guide does not say which end of the
nadir face N3 is; the example takes the ram end (ASSUMED). A ram-end slot sees less of the
ELC deck.

**What each side face sees behind the mount plane.** The two tables and the numbers in
this part (down to "What `on_facility.json` now holds") were computed in the
investigation for the earlier geometry: the outboard site, the PC in the middle nadir
slot, and a mount of 0.05 W/K. They show what the hemisphere cost; they are not values of
the present example. Shares of the whole view of the face; 0.50 is the whole mount-side
half:

| Face (earlier geometry) | Hemisphere (revision 3) | Carrier plate | Neighbours and facility underside | Adapter plate and ELC deck | Open space |
|---|---|---|---|---|---|
| Port (Jetson side) | 0.50 at carrier temperature | 0.24 | 0.04 | 0 | 0.22 |
| Starboard (motor side) | 0.50 | 0.24 | 0.01 | 0.19 | 0.01 |
| Ram, wake | 0.50 | 0.06 | 0.14 | 0.11 | 0.18 |

The hemisphere also shaded the Sun whenever the Sun was above the horizontal: at beta +75
it removed 7.2 of the 14.4 W absorbed on the port face, where the structure of the earlier
geometry removes 0 to 3.5 W. Earth infrared and albedo are not hidden by either
description, at any beta (the Earth's limb is 19.3 deg below the horizontal).

**What the hemisphere cost** (earlier geometry; hemisphere minus best estimate; box model,
mount 0.05 W/K; differences only):

| Case | Difference | Plausible range |
|---|---|---|
| Hot, 50 W, worst beta | -1.6 K | -4.0 to +1.1 K |
| Cold idle, 10 W | +11.1 K | +7.6 to +16.1 K |
| Unpowered | +13.6 K | +9.3 to +20.0 K |

The hot case agreed by coincidence (too much warm infrared, +3.6 K, against false Sun
shading, -5.2 K). The cold and unpowered cases were 8 to 20 K too warm, which is the
non-conservative direction. At a mount of 1 W/K the differences shrink to about -1 / +4 /
+4 K.

**What `on_facility.json` now holds:**

| Entry | Content | Tag |
|---|---|---|
| `mount` to node `facility` | 0.1 W/K: 4 to 6 #8-32 A286 bolts through G10 washers and bushings that are payload hardware, plus radiation across the joint; bracket 0.03 to 0.20 W/K | ASSUMED (Aegis installs no insulation, GIVEN 2026-12-01, Aegis) |
| `pc_plate` on node `facility` (+45 / -35 C, assumed) | the PC plate, 0.241 x 0.445 m at z = 0, with the mount footprint cut out; finish 0.45 / 0.79 (aged clear anodize) | size VERIFIED; position of the payload on it ASSUMED; finish GIVEN 2026-12-01, Aegis; optical values DERIVED |
| `facility_underside` on node `neighbours` (+35 / -10 C) | one rectangle 0.864 x 0.965 m (x -0.72 to 0.144 m, y -0.7225 to 0.2425 m), 0.144 m behind the plate plane; finish 0.50 / 0.85. Along y it runs from the ExPA plate on the port side to the free end 0.02 m beyond the PC on the starboard side; the ram edge of the facility is 0.144 m from the PC centre | dimensions GIVEN 2026-12-01, Aegis; 0.864 m along x, N3 at the ram end and the temperature ASSUMED (range -35 to +50 C) |
| `elc_deck_upper`, sky region on `station` (+50 / -50 C) | azimuth 190 to 350 deg, elevation 0 to 90 deg: the ExPA plate and the ELC-3 deck on the port side above the mount plane | ASSUMED |
| `elc_wall_port`, sky region on `station` | 60 deg cone toward -y: the inboard side of ELC-3 and its equipment, close on the port side. It fills 0.75 of the view of a port-facing face (range 0.60 to 0.90) | ASSUMED |
| `starboard_far`, sky region on `station` | azimuth 30 to 150 deg, elevation -45 to -16 deg: truss, radiators and modules below the horizontal on the starboard side. It fills 0.20 of the view of a starboard-facing face (range 0.10 to 0.30) | ASSUMED |

In the investigation's model, the simplified set of the earlier geometry matched a
detailed box geometry of the facility within 0.4 K. The PC box behind the plate is not
entered: no payload surface can see it. What still waits for Aegis or for the polar plots
is listed in 4.6.

**What the Site 3 geometry does to the payload.** The Jetson (port kickplate) faces the
ELC wall. At positive beta the port face is shaded; at negative beta the starboard (motor)
face is sunlit. The region `starboard_far` lies below the path of the Sun at beta -75 deg
(the Sun stays within 15 deg of the horizontal there), so the starboard face keeps its
direct Sun; the region covers a part of the Earth. A half turn of the payload on the
carrier (`placement.rotate`) puts the Jetson on the open side. That is a design option for
you; the example does not use it.

Two warnings:

- **The plate optics are not measured.** Aegis gives the finish: 6061-T651, a conversion
  coat (MIL-DTL-5541 Class 3), then a clear sulfuric anodize (MIL-A-8625 Type II Class 1).
  The example takes the values of aged clear anodize, 0.45 / 0.79 (hemispherical
  emittance). Film thickness and seal are not given: run a copy of the file at the bracket
  0.35 to 0.55 / 0.62 to 0.85.
- **A neighbour may matter more than all of the above.** If N1 or N2 holds a pallet carrier
  with hardware up to the 0.229 m height limit, the investigation puts it 0.05 to 0.07 m
  from the payload face toward that slot, where it fills 0.3 to 0.74 of the face's view.
  With N3 at the ram end, that is the wake face. It is not in the example; it would be a
  box on its own node.

## 4. Values, requirements and open points

### 4.1 Coating values (`../research/coating_values_check.md`, `INPUTS.md` 8A.1)

`study.json` holds these. Emittance is hemispherical and does not change with life.

| Coating | Absorptance, beginning of life | Absorptance, 6 months | Emittance | Notes |
|---|---|---|---|---|
| AZ-93 | 0.15 | 0.16 | 0.87 | upper bound at 6 months 0.18 |
| AZW/LA-II | 0.09 | 0.10 | 0.87 | vendor values; upper bound at 6 months 0.12 |
| Silver Teflon 10 mil | 0.08 | 0.10 | 0.81 | 0.10 is the specification limit; 0.09 is expected |
| Silver Teflon 5 mil | 0.075 | 0.09 | 0.76 | 0.09 is the specification limit; 0.08 is expected |

Both absorptances are inputs. The life is chosen when a run is started (5.8).

### 4.2 Coating requirements and the viable set (`../research/coating_requirements.md`)

**The specular limit.** The wording is: "External payload surfaces with a view to any ISS
or other external payload surface shall have a specular reflectivity of 10% or less (SSP
57003, Revision H, Paragraph 3.4.3)." It was read in two NASA proposer's guides (SSP 51071,
August 2017, section 4.1.4; and the 2015 Goddard guide). SSP 57003 itself, the ISS
Program's interface requirements document for attached payloads, is not public and is now
at Revision M; the waveband, angle and measurement method could not be found.

**It is a NASA requirement** (ISS Program). It reaches a payload through the applicability
matrix of that payload's interface control document. For this payload that path runs
through Aegis; it probably applies, but no public Aegis or TAMU-SPIRIT document mentions
surface finishes. No source states the reason; the evidence points to reflected heat on
neighbouring hardware and to glare for cameras and robotics. In practice it is handled by
analysis and agreement, not as a ban: the SCaN Testbed on ELC-3 flew 1.22 m^2 of 10 mil
silver Teflon, and SAGE III used it with agreement from the ISS thermal group.

| Candidate | Against the limit | Other conditions |
|---|---|---|
| AZ-93 | meets it (nonspecular; no measured specular fraction published) | none found |
| Silver Teflon 5 mil | fails as written (about 90 percent specular) | agreement from NASA through Aegis; a slow cold-soak coupon test to the predicted minimum (adhesive rated -40 to -60 C) |
| Silver Teflon 10 mil | fails as written | as 5 mil, plus a flammability analysis (0.31 mm with adhesive against a 0.25 mm allowance for thin layers on thick metal; the 5 mil tape is 0.19 mm) |
| Embossed silver Teflon | about 13 percent specular, still over | reduces the problem only |

**Viable set.** Values are absorptance at beginning of life / at 6 months, and hemispherical
emittance.

| Coating | Standing | Values | Condition |
|---|---|---|---|
| AZ-93 | carry with confidence; baseline | 0.15 / 0.16, 0.87 | none |
| AZ-2100-IECW (conductive white) | only if Aegis requires a charge-dissipating surface | 0.15 / 0.16, 0.86 | none beyond that |
| AZW/LA-II (low-absorptance white) | candidate since revision 5 | 0.09 / 0.10, 0.87 | price and lead time; thick film (7 to 13 mil) needs edge and thermal-cycling adhesion data |
| Silver Teflon 5 mil | viable with conditions; preferred tape | as 4.1 | agreement on the specular surfaces; cold-soak coupon test |
| Silver Teflon 10 mil | viable with conditions | as 4.1 | as 5 mil, plus the flammability analysis |

Ruled out: silicone white paints (S13GP:6N/LO-1, AZ-410), Aeroglaze A276, conductive (ITO)
and aluminized Teflon tapes (absorptance 0.14 to 0.15, no gain over AZ-93), quartz mirror
tiles, beta cloth, white ceramic and white anodize (no flight data). Dropping anodize for
the radiator was right; it stays the most robust finish for a face that should run warm.

**AZW/LA-II** is now the fourth candidate in `study.json`: nearly the absorptance of the
tapes with the emittance of AZ-93, and no specular or adhesive question. The tapes stay
candidates with their limitations noted (in `study.json`, in `INPUTS.md` 8A.1 and in the
validation report).

**The provider's unpowered range.** The Aegis guide recommends that unpowered hardware
withstands -46 to +55 C. This is a design recommendation, and you are working on it with
Aegis. The first study predicted -80 to -100 C off-facility, and the survival limits of
the lenses (-20 C), the visible camera (-25 C) and the motor (-30 C) are warmer than
-46 C.

The Aegis reply of 2026-12-01 gives a second hot value: "We usually comply by having
payloads be able to passively withstand -46 to +50 C." You state that these two
temperatures are for the design of the experiment, not a statement of the actual
temperatures on the PC. A design to these two values alone does not work: several items
have warmer cold limits. This study predicts the actual temperatures. The model does
not use -46 / +50 C as a boundary temperature. `guideline_c` in `study.json` stays
-46 / +55 C, the published value, and the charts draw it as the grey band.

### 4.3 Uncoated surfaces (`../research/uncoated_surface_optics.md`)

Unchanged from revision 3 and accepted. Absorptance / hemispherical emittance in
`graphs/baseline.json`: visible lens front 0.90 / 0.84; SWIR lens front 0.85 / 0.84; visible
camera body 0.65 / 0.81; SWIR camera body 0.85 / 0.83; Jetson outward face 0.80 / 0.85;
motor face 0.85 / 0.83; bare copper 0.30 / 0.03. The lens fronts are treated as opaque:
sunlight that passes the glass is absorbed inside the lens and camera.

### 4.4 Temperature limits (`INPUTS.md` 5.3)

`INPUTS.md` 5.3 now holds four limits per component, with tags and sources, and the
example graph carries them. All values in deg C; "-" means the node has no such limit.

| Node | Survival cold | Operating cold | Operating hot | Survival hot | Maximum rate | Basis |
|---|---|---|---|---|---|---|
| Visible lens (front, barrel) | -20 | - | - | 70 | 2 C/min | manufacturer, stated by you; no operating range exists ("closer to 20 C is ideal") |
| SWIR lens | -20 | - | - | 60 | 2 C/min | published storage range; rate stated by you |
| Visible camera | -25 | -5 | 45 | 60 | - | datasheet, ambient |
| SWIR camera | -50 | -40 | 71 | 85 | - | datasheet |
| Motor stator | -30 | -20 | 70 | not available | - | your values; no datasheet |
| Jetson | not published | -20 | 90 (die) | not published | - | your value and NVIDIA documents, see below |
| Port kickplate under the Jetson | - | - | 80 | - | - | your value for the cooled surface |
| EPS | not available | not available | not available | not available | - | no part number |

**Jetson.** NVIDIA's carrier board specification for the developer kit (SP-11324-001 v1.3,
section 1.2) gives "operating temperature range 0 C to 35 C" and no storage range; an
NVIDIA forum reply states that no survival specification exists for the kit. The thermal
design guide (TDG-11127-001 v1.5) gives throttling at a junction temperature of 99 C and
shutdown at 105 C; the preliminary module data sheet gives a junction range of -25 to 90 C.
The current module data sheet could not be opened. What the example graph uses:

- operating cold **-20 C**, your value. The kit's published minimum is 0 C; you accept
  operation below it, knowing that some parts of the board tolerate it better than others;
- operating hot **90 C at the die** (module data sheet). The kit's 35 C is a value for the
  air around a kit with a fan and has no direct meaning in vacuum; it is not used;
- no survival limits;
- mass **0.175 kg**, the developer kit weight NVIDIA lists (was 0.400 kg). The payload total
  stays 6.1 kg, so the 0.225 kg moves to the mounting plate, whose mass is the remainder of
  the total in the example graph.

In the `power_on` case the Jetson is the heater, so its operating cold limit decides
whether it may be switched on from the unpowered state. The time chart shows the limit
the case starts above or below.

**How the limits are used** (5.7): in a case without power the survival limits apply; in a
powered case the operating limits apply, and the survival limit where a node has no
operating limit. All limits of a node are drawn in its chart panel. The maximum rate is
reported as a table column.

Other points from the `INPUTS.md` update: the strap conductance of 0.2 W/K now applies end
to end (indium at the ends; the example graph has one part per strap); the 60 W of the
carrier is not shared; -46 to +55 C is recorded as a design recommendation (the Aegis
reply of 2026-12-01 quotes -46 to +50 C; 4.2).

### 4.5 Defaults to confirm

| # | Item | Default in this spec |
|---|---|---|
| 1 | Jetson | operating cold -20 C, operating hot 90 C at the die, no survival limits; mass 0.175 kg with the difference moved to the mounting plate (4.4) |
| 2 | Carrier temperature | +45 / -35 C, assumed from the measured extremes of carriers on the same type of facility (MISSE-16: -34.3 to +44.8 C). The sensor estimate is set aside, and Aegis cannot share the station thermal model or give a carrier temperature |
| 3 | Both straps | 0.2 W/K end to end with indium. You stated it for "the strap ends"; it is applied to the camera strap and the Jetson strap |
| 4 | Power loss cases | long-term unpowered state in both poses with the cold flux set; a cooldown after power loss from the coldest idle point and from the warmest imaging point. No unpowered case with the hot flux set on-facility |
| 5 | Tape absorptance at 6 months | the specification limits (0.10 and 0.09), conservative for the hot case; the expected values are 0.09 and 0.08 |
| 6 | What a steady state is | the steady state of the orbit-mean environmental loads and the orbit-mean power of the schedule |
| 7 | The mount side on-facility | the entries of 3.1: ELC-3 Site 3, slot N3 at the ram end, 0.864 m of facility along x |
| 8 | Neighbour hardware below the mount plane | not entered (3.1, second warning) |
| 9 | The station regions | the three regions of 3.1 at +50 / -50 C, until the regions of the polar plots (EC-4833) are entered |
| 10 | Sunlight reflected by station structure | left out (an estimate for the earlier outboard-site geometry gave an upper bound of about 3.4 W on the starboard kickplate); raise the hot station temperature instead |
| 11 | Everything not in decision 9 is coated | lens barrels, camera mount, hood, inner plate faces, lens cover, mounting plate take the swept coating |
| 12 | Mount conductance | 0.1 W/K through isolators that are payload hardware (bracket 0.03 to 0.20 W/K). A bare joint on the anodized deck is 0.84 W/K with 4 bolts |

### 4.6 Working with assumed values

No answer from Aegis is needed to build or to use the tool. Every value that is not known
is one field in an environment file, tagged ASSUMED; the validation report lists them
(rule P1). A value that Aegis can still answer also has "Waits for Aegis" in its note,
and the report lists those in a table of their own. A value that Aegis cannot supply, or
that waits for the polar plots, does not carry that phrase. When an answer arrives, one
field changes and the geometry cache is kept unless a surface moved.

Aegis answered on 2026-12-01. The table gives the state of each on-facility unknown after
those answers, and of the off-facility unknowns.

| Unknown | Value in the files | Bracket | State | Question (4.7) |
|---|---|---|---|---|
| Mount conductance | 0.1 W/K (ASSUMED) | 0.03 to 0.20 W/K; a bare joint is 0.84 W/K with 4 bolts (0.23 to 4.6 W/K for 4 to 9 bolts) | answered: Aegis installs no insulation; the isolators are payload hardware and are not designed yet. Aegis gives no limit in watts for heat into the PC | 1 |
| PC plate finish | 0.45 / 0.79 (DERIVED) | 0.35 to 0.55 / 0.62 to 0.85 | answered: clear anodize over a conversion coat (GIVEN 2026-12-01, Aegis). Film thickness and seal are not given | 4 |
| Site | ELC-3 Site 3 | - | answered (GIVEN 2026-12-01, Aegis) | 6 |
| Slot | N3 | - | answered: Aegis offers N3 | 5 |
| Carrier temperature | +45 / -35 C (ASSUMED) | 0 to 30 C (the sensor estimate) to -35 to +45 C | cannot be answered: Aegis cannot share the station thermal model. The value stays ASSUMED and waits for no one | 2, 3 |
| Which end of the nadir face N3 is | the ram end (ASSUMED) | the wake end: `facility_underside` mirrored in x | waits for Aegis | 19 |
| What N1 and N2 hold; neighbour and underside temperature | no hardware below the mount plane; +35 / -10 C (ASSUMED) | a box up to 0.229 m tall, 0.05 to 0.07 m from the face toward the neighbour (fills 0.3 to 0.74 of its view); -35 to +50 C | waits for Aegis | 20, 8 |
| Which of 46 in and 34 in lies along ram-wake | 0.864 m (34 in) along x (ASSUMED) | 1.168 m (46 in) along x | waits for Aegis | 21 |
| Station regions and temperature | the three regions of 3.1, +50 / -50 C (ASSUMED) | the regions of the polar plots; -60 to +60 C | waits for the polar plots of document EC-4833, held by the TAMU SPIRIT program (2.9 to 12.7 W on a 0.75 blocked face) | 7 |
| Tray finish, size and mass | clear anodize 0.435 / 0.84, 1 m^2, 18 kJ/K | bare to black | open (-20 to +57 K off-facility) | 18 |
| Orientation on the tray | all 24 surveyed | - | open (11 to 58 K) | 17 |

**The polar plots.** Document EC-4833 is controlled unclassified information (CUI). Do not
copy its content into this repository. Enter only the sky regions derived for the model,
after you clear them.

**How to carry the unknowns through design work.** A bracket is a copy of an environment
file with one value changed, for example `environments/on_facility_coupled.json` with the
mount at 1 W/K. A run with no `--env` solves every file in the folder, and `summary.csv`
then holds the default and the bracket side by side for the same graph. A design whose
numbers move little between the default and the brackets does not depend on the answers;
the mount conductance is the lever for that, because a payload isolated from the carrier
follows the sky and not the carrier. The example folder holds only the three defaults.

### 4.7 Questions for Aegis

In priority order within each group. The third column is what the answer replaces. The
fourth column is the state after the Aegis answers of 2026-12-01: answered, answered in
part, cannot be answered, or open. Dropped since revision 4: the details of the 0 to 30 C
sensor (set aside), whether the carrier power is shared (it is not), and what happens when
power is removed (it can be removed at any time for any duration, and the design covers
that).

**The payload carrier and the facility (thermal model)**

| # | Question | Replaces | State |
|---|---|---|---|
| 1 | What does "do not use the facility as a heat sink" mean in watts, orbit average and peak? What contact conductance should we assume between our mounting plate and the PC plate (#8-32 holes on the 3 x 2 in pattern, torque, are isolating washers allowed or required)? What is the conductance from the PC plate to the facility? | `mount.g_w_per_k`; the limit for the reported mount heat flow | answered in part. No limit in watts: a generic rule, and a few watts caused no problem. The bolts are A286 steel into 18-8 helicoils in alodined holes; no insulation is installed. The DRRM mechanism allows little conduction to the facility; the PC electronics reject their own heat. Torque and a number for the PC-to-facility conductance are not given |
| 2 | What temperature range of the PC plate should we design to, hot and cold, with the facility powered and unpowered? Is the plate temperature controlled, and are there heaters on the PC or the facility, with what set points? | `facility.temp_c` | cannot be answered. Aegis gives no carrier temperature; it quotes -46 to +50 C as a range that payloads withstand (4.2) |
| 3 | Do you have a thermal model of the PC and the facility (a reduced node model, or interface and sink temperatures for your hot and cold cases) that you can share? What thermal analysis do you need from us, and in what form? | the whole `facility` and `neighbours` description | cannot be answered: Aegis cannot share the station thermal model. The analysis Aegis needs from us is open |
| 4 | The PC plate: material, thickness and surface finish; the mass of the PC; is the plate thermally isolated from the PC box and the facility? | finish `pc_plate`; whether `facility` is a fixed temperature or a floating node | answered in part: 6061-T651, a conversion coat, then a clear anodize. Thickness, mass and isolation are open |
| 5 | Which nadir slot does our PC take? What is in the neighbouring slots, how far does any neighbour hardware reach below our plate plane, and what are its power and finish? Where on the plate, and in which orientation, does our payload sit? | `facility_underside`, `neighbours`, a possible neighbour box | answered in part: N3 is offered. The rest is open (19, 20) |
| 6 | Which ELC-3 site, and the facility dimensions: body cross-section, distance from our PC to the free end and to the adapter plate, how far the ram-face and wake-face carriers project | `elc_deck_upper`, `elc_wall_port`, `starboard_far`, `facility_underside` | answered in part: Site 3; roughly 46 x 34 x 38 in. The distances are open (21) |
| 7 | The installation pitch and roll of the facility, and a field-of-view plot or fish-eye view from the nadir slot | `placement.rotate`; all sky regions | answered in part: the facility is in LVLH most of the time; the station flies other attitudes, but infrequently. The polar plots are CUI; the TAMU SPIRIT program holds them in document EC-4833 |
| 8 | Temperatures of nadir-face carriers or neighbour carriers on MISSE-FF, powered and unpowered (monthly minimum and maximum) | `neighbours.temp_c` | open |
| 9 | At what voltage is power supplied to the payload? | the EPS dissipation | open |
| 10 | The TAMU-SPIRIT-1 addendum (first-flight constraints on the PC) | orientation, slot and neighbours of the first flight | open |

**Coatings and materials**

| # | Question | Replaces | State |
|---|---|---|---|
| 11 | Does your agreement with NASA pass SSP 57003 paragraph 3.4.3 (specular reflectivity of 10 percent or less) down to carrier experiments? What is the current text and revision, and how is it verified? Is silver or aluminized Teflon accepted, and under what area limit or agreement process? | whether the tapes stay candidates | open |
| 12 | Is a white silicate paint (AZ-93 or AZW/LA-II) on every exposed surface acceptable as it stands, or do you want a measured specular fraction? | the baseline coating | open |
| 13 | Is there a charge-dissipation or surface-resistivity requirement for exterior coatings? What electrical bonding to the PC plate is required, and which faces must stay bare or conversion coated? | AZ-93 against its conductive variant; the finish of the mount face | open |
| 14 | Which materials standard applies, and which flammability, offgassing and outgassing data do you need for the paints and for silver Teflon tape with acrylic adhesive? Is there a silicone limit near the facility? | the conditions on each coating | open |
| 15 | The carrier is handled by crew. Are a porous paint or a scratch-prone tape acceptable on handled faces? Do you need handling points, no-touch markings or a cover? | where the coating may be applied | open |
| 16 | Which exterior finishes have earlier carrier experiments flown, and which did NASA question? | - | open |

**The off-facility phase**

| # | Question | Replaces | State |
|---|---|---|---|
| 17 | The -46 to +55 C recommendation against colder predictions for up to two weeks unpowered (already under discussion): is the transfer tray powered or heated? In what orientation is the payload on the tray, and where is the tray parked? Will you accept coupon tests down to the predicted minimum? | the `transfer` and `worksite` cases | open |
| 18 | The transfer tray: size, material, mass, finish, and the bolted interface to our mounting plate | the `tray` node, its finish and the off-facility `mount` | open |

**After the answers of 2026-12-01**

| # | Question | Replaces | State |
|---|---|---|---|
| 19 | Which physical end of the nadir face is slot N3, the ram end or the wake end? | the x position of `facility_underside`; which face looks toward the neighbour slot | open |
| 20 | What do slots N1 and N2 hold: carrier type, hardware below our plate plane, power and finish? | `neighbours`, a possible neighbour box | open |
| 21 | Of the 46 in and 34 in dimensions, which lies along ram-wake? | the x span of `facility_underside` and the slot pitch | open |

The polar plots are a request to the TAMU SPIRIT program, not to Aegis: ask to see
document EC-4833 (4.6).

### 4.8 What changed from revision 4

- AZW/LA-II is the fourth coating in `study.json`; the limitations of the tapes are in
  their notes and in the coating table of the validation report (rule O4).
- Coating life is chosen when a run is started (`--life bol`, `--life eol`, default both);
  environment files and cases no longer name it; results are filed per life.
- `limits_c` became `limits` with four limits (`cold_survival_c`, `cold_operating_c`,
  `hot_operating_c`, `hot_survival_c`) and `max_rate_c_per_min`; `min_turn_on` is now
  `cold_operating_c`. Tables report the largest rate of change; rule E7.
- `on_facility.json`: carrier temperature assumed +45 / -35 C; loss of power is a design
  case (`steady_off_stowed`, `steady_off_operating`, `off_stowed`, `off_operating`,
  `power_loss`, `power_loss_hot`).
- Example graph: Jetson mass 0.175 kg (the mounting plate takes the difference, total
  6.1 kg); Jetson operating cold stays -20 C; visible lens survival hot 70 C; straps
  0.2 W/K end to end.
- New 4.6 (working with assumed values); the Aegis questions are revised (4.7).
- `on_facility.json` follows the Aegis answers of 2026-12-01: ELC-3 Site 3, slot N3, the
  mount at 0.1 W/K through payload isolators, the clear-anodize PC plate and three sky
  regions (3.1, 4.6).

---

## 5. The design

### 5.1 Files and layout

```
thermal_multi_node_sim/
  README.md  INPUTS.md  thermal.py  study.json  pytest.ini  .gitignore
  graphs/
    README.md                 schema reference and edit rules for an agent
    baseline.json
  environments/
    README.md                 schema reference
    on_facility.json   transfer.json   worksite.json
  tcs/
    types.py  env.py  radiation.py  network.py  solve.py           physics core (kept)
    inputs/
      graph_schema.py    data classes of a graph file                                    250
      env_schema.py      data classes of an environment file                             200
      study_schema.py    data classes of study.json                                      150
      load.py            JSON to data classes: strict keys, duplicate keys, deg C to K   300
      fmt.py             canonical writer, one record per line                           120
      derive.py          heat capacity from mass items; conductance from parts           100
      validate.py        rules S, T, M, O, P, I                                           300
    geometry/
      shapes.py          rectangle, disc, cylinder: area, sample points, ray hit         300
      place.py           pose rotation, payload placement, merge with an environment     200
      trace.py           view factors from payload surfaces; closure; npz cache          250
            visibility.py      direction set, visibility map, direction lookup                 180
      sky.py             sky regions: shapes, direction test, frame rule                 120
      checks.py          rules G                                                         200
    resolve/
      resolved.py        data classes and JSON of the resolved graph                     200
      build.py           graph + environment + pose + coatings -> resolved graph         250
      diff.py            differences of graphs, resolved graphs, summaries               250
    cases/
      envload.py         resolved graph + orbit + attitude -> absorbed load per node     220
      assemble.py        schedule + loads + coating -> Network and LoadSchedule          270
      state.py           start conditions; reading and writing state files               150
      steady.py          kind steady_sweep; the steady value of any point                150
      cyclic.py          kind cyclic_sweep                                               170
      transient.py       kind transient                                                  150
      results.py         rows, summary, heat flows, energy check, point picking          250
      runner.py          work list, serial or process pool                               150
    report/
      tables.py          CSV writers and readers                                         150
      style.py           line styles for values and limits                                60
      chart_time.py  chart_sweep.py  chart_bars.py                                  180 each
      html_view.py       view.html and heat-flow pages from the template                 220
      view_template.html HTML, CSS, SVG and plain JavaScript                      (about 550)
      validation_md.py   findings to validation.md                                       120
    cli.py               the six commands                                                280
  tests/                 one test file per module; physics tests kept
  research/              unchanged
  design/                this spec and environment_investigation.md
  runs/  .cache/         generated, ignored by git
```

Build rule: a module that passes about 400 lines is split.

| Present file | Lines | Fate |
|---|---|---|
| `tcs/network.py`, `tcs/solve.py` | 569, 585 | keep unchanged |
| `tcs/types.py` | 488 | keep; remove `Level`, `Band`, `Corner`, `FinishState`, `Finish`, `Optical`, `Patch` |
| `tcs/env.py` | 406 | keep; `face_fluxes` takes optional visibility arrays (without them the result is as today); the `ENV_*` tables leave the code |
| `tcs/radiation.py` | 490 | keep the exchange math (`gebhart`, `radiation_links`) and the closed-form view factors (used by tests); the rectangle-only ray caster moves to `geometry/` and is generalized |
| `tcs/finishes.py` | 278 | delete; coatings are in `study.json`, fixed finishes in the graph and environment files |
| `tcs/payload.py` | 1,424 | delete; its content is `graphs/baseline.json` |
| `tcs/boundaries.py` | 1,396 | delete; surroundings are environment files (near surfaces and sky regions) |
| `tcs/studies.py` | 3,319 | delete; three case kinds |
| `tcs/duty_cycle.py` | 1,897 | delete; the duty sweep is a `cyclic_sweep` with a `duty` list |
| `tcs/design_search.py` | 1,025 | delete |
| `tcs/plots.py` | 5,051 | delete; three chart modules and one HTML template |
| `run_study.py` | 1,171 | delete; `thermal.py` and `tcs/cli.py` |

Conventions as today: SI, kelvin inside and deg C in files and reports, ASCII, full type
annotations under mypy strict, a docstring on every function and class,
`@dataclass(slots=True)`, no `**kwargs`, no dispatch tables (case kinds, shapes and commands
are chosen by `if / elif` on an enum), 100 columns. Dependencies: numpy, scipy, matplotlib.

### 5.2 Rules common to all input files

- **JSON**, read with the standard library. `thermal.py fmt` writes the canonical layout:
  one record (material, finish, power row, mass item, surface, conductor part, case) per
  line, so a text diff shows one line per changed thing.
- **Units in the key:** `_m`, `_kg`, `_w`, `_w_per_k`, `_w_per_m_k`, `_j_per_kg_k`,
  `_j_per_k`, `_kg_per_m3`, `_deg`, `_c`, `_c_per_min`, `_h`, `_s`. Temperatures in files are deg C.
- **Ids** match `[a-z][a-z0-9_]*`. Node, surface, conductor and sky-region ids are unique across a graph and the environment
  it is run in. Reserved: `space`, `mount`, `mount_footprint`, and the
  power mode `off`.
- **Provenance:** `tag` is one of GIVEN, DERIVED, VERIFIED, SNIPPET, ASSUMED, OPEN (as in
  `INPUTS.md`), with optional `src` and `note`. Required on every material, finish, mass
  item, conductor part, switch, surface, limit set, power row, boundary temperature and
  mount. The validation report lists every ASSUMED and OPEN value.
- **Unknown keys are errors.** A misspelled field stops the run instead of being ignored.

### 5.3 The graph file: the payload

Full example: `graphs/baseline.json`.

**Body frame.** The frame the payload is drawn in; its meaning is stated in the file's
`frame` text. In the example: +x stowed lens direction, +y outward normal of the starboard
kickplate, +z aperture side, z = 0 the face the payload stands on, origin at the centre of
the footprint.

**Top level.**

```json
{
  "schema": "tcs-graph/1",
  "name": "baseline",
  "description": "...",
  "frame": "...",
  "totals": {"mass_kg": 6.1, "power_w": {"imaging": 50.0}, "tag": "GIVEN"},
  "materials": {"al6061": {"cp_j_per_kg_k": 896.0, "k_w_per_m_k": 167.0, "rho_kg_per_m3": 2700.0, "tag": "VERIFIED"}},
  "finishes": { ... },
  "poses": { ... },
  "power": [ ... ],
  "mount": { ... },
  "nodes": [ ... ],
  "conductors": [ ... ]
}
```

`name` equals the file stem. `totals` is not model input; validation compares it with the
sums.

**Finishes: the surfaces that are not coated.**

```json
"finishes": {
  "lens_glass_vis": {"absorptance": 0.9, "emittance": 0.84, "tag": "DERIVED", "src": "research/uncoated_surface_optics.md"},
  "camera_body_vis": {"absorptance": 0.65, "emittance": 0.81, "tag": "ASSUMED"},
  "pcb_conformal": {"absorptance": 0.8, "emittance": 0.85, "tag": "ASSUMED"},
  "motor_housing": {"absorptance": 0.85, "emittance": 0.83, "tag": "ASSUMED"},
  "bare_copper":   {"absorptance": 0.3,  "emittance": 0.03,  "tag": "VERIFIED", "src": "INPUTS 8A.1"}
}
```

A surface that names one of these with `"finish": "<id>"` keeps those optics in every run.
**A surface with no `finish` takes the swept coating.** That is the whole rule. The fixed
surfaces show in four places: the line in the graph file; the first table of the validation
report (surface, node, finish, area, share of the radiating area); the `finish` field of the
resolved graph; a hatched fill in the geometry drawing.

**Nodes and heat capacity.**

```json
{"id": "kick_stbd", "label": "Starboard kickplate", "group": "structure", "view_xy": [11, 5],
 "mass": [
   {"what": "plate", "material": "al6061", "size_m": [0.2, 0.15, 0.0125], "tag": "GIVEN", "src": "INPUTS 3.2"},
   {"what": "quarter of the strap copper", "material": "copper", "mass_kg": 0.0725, "tag": "ASSUMED"}
 ],
 "limits": {"cold_survival_c": -25.0, "cold_operating_c": -5.0, "hot_operating_c": 45.0, "hot_survival_c": 60.0, "max_rate_c_per_min": 2.0, "tag": "GIVEN"},
 "surfaces": [ ... ]}
```

- A mass item has a `material` and either `mass_kg` or, for a solid block, `size_m` (mass =
  density x volume, so the mass of a resized plate comes from the tool). Heat capacity of
  the node = sum of mass x specific heat.
- `limits` is optional and may hold any of: `cold_survival_c` and `hot_survival_c` (the
  range the unpowered item must stay within); `cold_operating_c` and `hot_operating_c`
  (the range it must be within while powered; `cold_operating_c` is the temperature it
  must be above before it is switched on); `max_rate_c_per_min` (the largest allowed rate
  of change). A limit that does not exist is left out, not guessed. The values in the
  line above are for illustration.
- `group` names a set of nodes (used by `poses` and for colour). `view_xy` is the node's
  cell in the graph drawing; a node without one is placed in a spare row and reported.
- A node without surfaces is allowed (EPS, an end fitting).

**Surfaces.** A list on the node that owns them. Shapes are in 5.5. Example of a plate face
with a part set into it:

```json
{"id": "port_outer",   "normal": "-y", "x_m": [-0.1, 0.1],   "y_m": -0.075, "z_m": [0.0, 0.15],  "masked_by": ["jetson_outer"], "tag": "GIVEN"}
{"id": "jetson_outer", "normal": "-y", "x_m": [-0.05, 0.05], "y_m": -0.075, "z_m": [0.03, 0.12], "finish": "pcb_conformal", "tag": "GIVEN"}
```

- List every face that radiates, inside or outside. Do not list a face in contact with
  another part. A thin plate with both faces exposed is two surfaces with opposite normals.
- `masked_by` names coplanar surfaces (or `mount_footprint`) that lie inside this one; they
  are holes in it. Move or resize the Jetson and the hole follows.
- What a face sees is found by the trace and printed in the resolved graph.

**Poses.** Surfaces are written in one pose; another pose is a rotation of a group.

```json
"poses": {
  "operating": {"note": "as written"},
  "stowed": {"group": "imaging", "axis": "y", "pivot_m": [0.00625, 0.0, 0.075], "angle_deg": 90.0}
}
```

A case names its pose. Conductors do not change with pose. A pose may list several
rotations (`"moves": [ {...}, {...} ]`) for a design with more than one mechanism.

**Power.**

```json
"power": [
  {"node": "jetson", "w": {"imaging": 25.0, "idle": 10.0, "heater": 25.0}, "tag": "GIVEN", "src": "INPUTS 5.2"},
  {"node": "eps",    "w": {"imaging": 5.0, "idle": 1.1111111, "heater": 2.7777778}, "tag": "DERIVED"}
]
```

A mode is any name used in a `w` map; a node not listed for a mode dissipates 0 W in it.
The code knows no mode name except `off`. Schedules in `study.json` refer to modes by name.

**Mount.**

```json
"mount": {"node": "plate",
          "footprint": {"id": "mount_footprint", "x_m": [-0.1, 0.1], "y_m": [-0.075, 0.075], "z_m": 0.0, "tag": "GIVEN"}}
```

`node` is the payload node that is bolted down. `footprint` is the area the payload covers
on the mount plane; an environment cuts it out of its carrier plate or tray with
`"masked_by": ["mount_footprint"]`. The conductance to the environment is in the
environment file.

**Conductors.**

```json
{"id": "strap_camera", "a": "end_fitting", "b": "backstop",
 "parts": [
   {"what": "copper strap, end to end, indium at both ends", "g_w_per_k": 0.2, "tag": "GIVEN", "src": "INPUTS 4"}
 ]}
{"id": "backstop_port", "a": "backstop", "b": "kick_port_rest",
 "parts": [
   {"what": "M4 bolt", "g_w_per_k": 0.6, "count": 2, "tag": "ASSUMED"},
   {"what": "backstop, centre to joint", "material": "al6061", "section_m": [0.0125, 0.15], "length_m": 0.0625, "tag": "DERIVED"}
 ]}
```

`parts` are in series. A part is a conductance or a bar (k A / L); `count` puts identical
parts in parallel. One value per conductor. Heat flow is positive from `a` to `b`. The
series result is printed in the resolved graph.

**Switched conductor (optional; none in the example).**

```json
{"id": "heat_pipe", "a": "kick_port_jetson", "b": "kick_stbd",
 "switch": {"g_on_w_per_k": 0.37, "g_off_w_per_k": 0.016, "on_above_c": 2.0, "off_below_c": -2.0,
            "sense": "colder_end", "q_max_w": 10.0, "starts_on": false, "tag": "ASSUMED"}}
```

`sense` is `colder_end`, `a` or `b`; `q_max_w` may be `null`. The fields map onto the
existing `ThermalSwitch`, which the kept solver already integrates.

### 5.4 The environment file: where the payload is

Full examples: `environments/*.json`. One file is one place the payload can be. It is
selected by name; it is never mixed with another in one solve.

```json
{
  "schema": "tcs-env/1",
  "name": "on_facility",
  "description": "...",
  "frame": "Station axes at the site, metres. Origin at the centre of the mount footprint. In +XVV: +x ram, +y starboard, +z nadir.",
  "attitude": {"kind": "station"},
  "placement": {"origin_m": [0.0, 0.0, 0.0], "rotate": [], "tag": "GIVEN"},
  "mount": {"to": "facility", "g_w_per_k": 0.1, "tag": "ASSUMED"},
  "finishes": {
    "pc_plate": {"absorptance": 0.45, "emittance": 0.79, "tag": "DERIVED"},
    "facility_mix": {"absorptance": 0.5, "emittance": 0.85, "tag": "ASSUMED"}
  },
  "nodes": [
    {"id": "facility", "label": "Payload carrier (PC)", "kind": "boundary", "temp_c": {"hot": 45.0, "cold": -35.0, "tag": "ASSUMED"},
     "surfaces": [
       {"id": "pc_plate", "normal": "+z", "x_m": [-0.1205, 0.1205], "y_m": [-0.2225, 0.2225], "z_m": 0.0, "masked_by": ["mount_footprint"], "finish": "pc_plate", "tag": "VERIFIED"}
     ]},
    {"id": "neighbours", "label": "Neighbour carriers and facility underside", "kind": "boundary", "temp_c": {"hot": 35.0, "cold": -10.0, "tag": "ASSUMED"},
     "surfaces": [
       {"id": "facility_underside", "normal": "+z", "x_m": [-0.72, 0.144], "y_m": [-0.7225, 0.2425], "z_m": -0.144, "finish": "facility_mix", "tag": "ASSUMED"}
     ]},
    {"id": "station", "label": "Station structure", "kind": "boundary", "temp_c": {"hot": 50.0, "cold": -50.0, "tag": "ASSUMED"}, "surfaces": []}
  ],
  "conductors": [],
  "sky": [
    {"id": "elc_deck_upper", "node": "station", "shape": "patch", "az_deg": [190.0, 350.0], "el_deg": [0.0, 90.0], "tag": "ASSUMED"},
    {"id": "elc_wall_port", "node": "station", "shape": "cap", "toward": "-y", "half_angle_deg": 60.0, "tag": "ASSUMED"},
    {"id": "starboard_far", "node": "station", "shape": "patch", "az_deg": [30.0, 150.0], "el_deg": [-45.0, -16.0], "tag": "ASSUMED"}
  ],
  "reference_loads": { ... },
  "cases": [ ... ],
  "bars": [ ... ],
  "heatflow": [ ... ]
}
```

Four concepts cover every environment:

| Concept | In the file |
|---|---|
| Environment node | `nodes`: `boundary` (a temperature per flux set) or `diffusion` (a heat capacity; it floats) |
| Conductor | `mount` (the payload's mount node to an environment node) and `conductors` between environment nodes (the same record as in a graph file) |
| Near surface | `surfaces` on a node, in the site frame, in the shapes of 5.5; ray traced with the payload |
| Sky region | `sky`: a set of directions in station axes tied to a boundary node |

- **Site frame.** The frame near surfaces are drawn in, fixed to what the payload is bolted
  to (the carrier, or the tray).
- **`attitude`.** `{"kind": "station"}`: the site is fixed to the station and each case
  names one station attitude (`XVV_POS`, `XVV_NEG`, `YVV_POS`, `YVV_NEG`).
  `{"kind": "free", "set": "axis_aligned_24"}`: the orientation is unknown, and the 24
  axis-aligned orientations of the site frame are an axis of every sweep.
- **`placement`: how the payload sits in the site frame.** `origin_m` is where the body
  origin goes; `rotate` is a list of rotations applied in order, for example
  `[{"axis": "z", "angle_deg": 180.0}]` to turn the payload half a turn on the carrier.
  This is the knob for "how is the payload oriented on the facility".
- **`mount`.** Which node of this environment the payload's mount node is bolted to, and
  the conductance. Omitted: the mount is adiabatic. The heat flow through the mount is
  reported in `summary.csv`: Aegis asks that experiments have their own thermal management
  and gives no limit in watts.
- **`finishes`.** Fixed optics for the near surfaces of this environment. Every near
  surface must name one. They do not change with coating life.

**Sky regions.** Written in station axes (+x ram, +y starboard, +z nadir in +XVV).

```json
{"id": "elc_wall_port", "node": "station", "shape": "cap",   "toward": "-y", "half_angle_deg": 60.0, "tag": "ASSUMED"}
{"id": "starboard_far", "node": "station", "shape": "patch", "az_deg": [30.0, 150.0], "el_deg": [-45.0, -16.0], "tag": "ASSUMED"}
```

- `cap`: all directions within `half_angle_deg` of `toward` (an axis name or a vector).
- `patch`: an azimuth range and an elevation range. Azimuth from ram (+x) toward starboard
  (+y); elevation from the horizontal plane, positive toward zenith. This is the reading
  unit of a polar plot.
- Where regions overlap, the one listed first owns the direction.
- A region is black, has the temperature of its node, and reflects no sunlight.
- Reading aid: a flat face that looks at the centre of a cap has sin^2(half angle) of its
  view filled: 30 / 45 / 60 / 75 / 90 deg give 0.25 / 0.50 / 0.75 / 0.93 / 1.00. A face at
  right angles to it gets 0.03 / 0.09 / 0.20 / 0.34 / 0.50. So "port 0.75 blocked" is a
  60 deg cone toward -y, and the ram, wake and nadir faces then each lose 0.20 of their
  view too.

**Frame rule.** Near surfaces are in the site frame and move with the payload. Sky regions
are in station axes and stay with the station. On-facility the two frames are the same. In
a `free` environment the tray and payload turn through the 24 orientations and the regions
stay where they are; this costs no extra ray trace.

**When to use which.** Closer than about 1 m: enter surfaces. Farther than about 2 m: enter
regions. In between, either. A ray that misses every near surface falls through to the
regions, and one that misses those too goes to space, so nothing is counted twice. Enter
only what a payload surface can see: the PC box behind its plate is not in the example
(rule K5 reports a near surface that nothing sees).

The three example environments:

| File | Near surfaces | Sky regions | Connection | Cases |
|---|---|---|---|---|
| `on_facility` | the PC plate at +45 / -35 C; the facility underside at +35 / -10 C | the ExPA plate and ELC deck above the mount plane to port, a 60 deg cone toward port (the ELC wall) and a patch below the horizontal to starboard, at +50 / -50 C | `mount` 0.1 W/K to `facility` | steady: `steady_hot`, `steady_cold`, `steady_off_stowed`, `steady_off_operating`. Repeating orbit: `hot`, `cold`, `duty`, `off_stowed`, `off_operating`. Transient: `power_loss`, `power_loss_hot`, `power_on`, `startup` |
| `transfer` | tray plate, 1 m^2, 18 kJ/K, both faces | none | `mount` 1.0 W/K to `tray`; the tray floats | steady: `steady_cold`, `steady_hot`. Repeating orbit: `orbit_cold`, `orbit_hot`. Transient: `cooldown` |
| `worksite` | the same tray | 60 deg cone to starboard and a 45 deg cone toward zenith, at +50 / -50 C | as transfer, plus 0.1 W/K from the tray to `station` | steady: `steady_cold`, `steady_hot`. Repeating orbit: `orbit_cold`, `orbit_hot` |

A colder bound with the Sun shadowed all orbit is one more region in a copy of a file. In
`on_facility` the cone `elc_wall_port` already hides the Sun from the port side at
positive beta; at beta -75 the Sun stays within 15 deg of +y, so a 20 deg cone toward
starboard removes the direct Sun there and little else. A new
place is a new file in the folder.

`cases`, `bars` and `heatflow` say what to solve and what to draw in this environment (5.7,
5.11). They live here because they differ by environment.

### 5.5 Shapes

Three shapes, the same for payload surfaces and for the near surfaces of an environment.
Every surface is one-sided: it emits from the side its normal points to.

| Shape | Written as | Notes |
|---|---|---|
| Rectangle, aligned | `"normal": "+y", "x_m": [lo, hi], "y_m": value, "z_m": [lo, hi]` | of the three coordinates one is a number (the plane) and two are spans. Faces that meet show the same number |
| Rectangle, tilted | `"shape": "rect", "corner_m": [x, y, z], "edge_u_m": [..], "edge_v_m": [..]` | the edges are perpendicular; the normal is `u x v` |
| Disc | `"shape": "disc", "center_m": [x, y, z], "normal": "+z", "radius_m": r` | `normal` is an axis name or a vector |
| Cylinder | `"shape": "cylinder", "center_m": [x, y, z], "axis": "+x", "radius_m": r, "length_m": L, "side": "out"` | the curved surface only; `side` is `out` (a barrel) or `in` (the bore of a tube or hood). End caps are discs |

- **Holes.** `masked_by` on a rectangle or a disc lists coplanar rectangles or discs inside
  it. The ray caster skips a start point or a hit that falls inside a hole, so the hole has
  the exact shape of the part set into it. Area = shape area minus hole areas. Holes in a
  cylinder are not supported.
- **Poses and placement** rotate and move any shape.
- **Example in the baseline:** the two lens fronts are discs with a lens-glass finish,
  set into the front face of the camera mount by `masked_by`.

### 5.6 How radiation and Sun/Earth loads are derived

For one geometry (payload in one pose + the near surfaces of one environment):

1. **Place** (`geometry/place.py`). Apply the pose to the payload, apply the placement, add
   the near surfaces of the environment. Everything is now in the site frame.
2. **View factors** (`geometry/trace.py`). From every payload surface, 200,000
   cosine-weighted rays. First hit on the emitting side of a surface: tallied to it. No hit:
   tallied as escaped. First hit on the back of a surface: counted as a geometry error
   (rule G5). Reciprocity is imposed between payload surfaces.
3. **Near environment surfaces receive only.** No rays are cast from them. Their view of
   each payload surface follows from reciprocity (exact); the rest of their view escapes.
   The price: near surfaces of the environment do not exchange with each other.
4. **Visibility map** (`geometry/visibility.py`). For every surface, payload or near, and
   each of 2000
   directions over the sphere: the fraction of its area (36 sample points) from which a ray
   in that direction escapes all geometry. Deterministic.
5. **Split the escaped part between space and the sky regions** (`geometry/sky.py`). Each
   map direction is tested in station axes and belongs to one region or to none. A
   surface's escaped fraction is divided between `space` and the region nodes in proportion
   to its cosine-weighted visibility in each. In a free environment this lookup is repeated per
   orientation; the trace is not.
6. **Infrared exchange.** Gebhart factors from the view factors and emittances, with space
   (black, 3 K) and each region node (black, its temperature) as targets, condensed to
   node-to-node links `rad:<a>:<b>`. Once per coating. A face that sees only sky gets
   `emittance x area` to space by itself; there is no separate exterior model.
7. **Incident flux** (`cases/envload.py`, with the kept `env.py`). Direct Sun = S x cosine
   x visibility toward the Sun; zero in eclipse and while the Sun is inside a region. Earth
   infrared and albedo = the present sums over the visible Earth cap, each element weighted
   by the visibility toward it and dropped while it is inside a region. With visibility 1
   and no regions this is exactly today's `face_fluxes`.
8. **Absorption with reflections.** A surface absorbs its absorptance (for a coated
   surface, the value of the coating life in force) times what lands on it; the rest
   leaves diffusely and is distributed with the Gebhart factors of that band.
   What reaches space or a region is lost. Bookkeeping closes per band (rule E3).

Known limits, stated in `README.md`: diffuse gray surfaces in two bands (silver Teflon is
largely specular); one temperature per node; a diffuse Earth; shadow edges resolved to
about 4 deg; sky regions are black, isothermal, fixed in time and reflect no sunlight;
objects beyond about 1 m are treated as directions (view error 0.05 at 1 m, 0.013 at 4 m);
no exchange between near surfaces of the environment.

### 5.7 Cases: steady states, repeating orbits, transients

Three case kinds, listed in each environment file:

| Kind | What it does | What it is for |
|---|---|---|
| `steady_sweep` | the steady state at every point of a grid; per coating. Milliseconds per point | bounds; quick reference numbers for design steps; finding the hot and the cold point among many orientations |
| `cyclic_sweep` | a repeating orbit at every point of a grid, or at points picked from another case; per coating. Each point also records its steady state | how the payload behaves in orbit: minimum, maximum and history over the orbit |
| `transient` | a time march from stated initial temperatures for a stated duration | loss of power, power-on, startup, cooldown, and chaining by hand |

```json
{"id": "steady_hot", "kind": "steady_sweep", "pose": "operating", "attitude": "XVV_POS", "flux": "hot", "schedule": "imaging",
 "duty": [0.0, 0.25, 0.5, 0.75, 1.0], "beta_deg": [-75, -45, 0, 45, 75]}
{"id": "hot", "kind": "cyclic_sweep", "pose": "operating", "attitude": "XVV_POS", "flux": "hot", "schedule": "imaging",
 "beta_deg": [-75, -45, 0, 45, 75], "time_charts": [{"beta_deg": 0}, {"pick": "min_hot_margin"}]}
{"id": "orbit_cold", "kind": "cyclic_sweep", "at": [{"case": "steady_cold", "pick": "min_cold_margin"}],
 "time_charts": [{"pick": "min_cold_margin"}]}
{"id": "power_loss", "kind": "transient", "at": {"case": "cold", "pick": "min_cold_margin"}, "start": "end_of_at",
 "schedule": "off", "duration_h": 72.0}
{"id": "power_on", "kind": "transient", "at": {"case": "off_operating", "pick": "min_cold_margin"}, "start": "end_of_at",
 "schedule": "heater", "duration_h": 24.0}
{"id": "cooldown", "kind": "transient", "at": {"case": "steady_cold", "pick": "min_cold_margin"}, "start": {"uniform_c": 20.0},
 "schedule": "off", "duration_h": 72.0}
```

A case says nothing about the coating life. Every case is solved for each coating at the
life or lives named when the run is started (5.13).

**Points and grids.**

- A **point** is one combination of beta, duty and orientation. The grid of a sweep is
  `beta_deg` x `duty` (if listed) and, in a `free` environment, x the 24 orientations
  (`"orientations": [0, 7]` limits them).
- **`at`** gives a case its conditions from a point of another case in the same file (pose,
  attitude or orientation, flux set, beta, duty, schedule), unless the case states them
  itself. A `cyclic_sweep` takes a list of such points instead of a grid; a `transient`
  takes one.
- A point is named by value (`{"beta_deg": 75, "duty": 0.0}`) or picked by margin:
  `min_hot_margin` is the point with the smallest hot limit minus maximum temperature over
  all nodes that have a hot limit; `min_cold_margin` likewise on the cold side. No node
  name appears in a case.

**Which limit applies.** In a case whose schedule is `off`, the survival limits. In any
other case the operating limits, and for a node that has no operating limit on that side
its survival limit (the lenses). This rule is used for the picks and for the bar charts
only; a time or sweep chart draws every limit the node has.

**What a steady state is here.** The steady state of the orbit-mean environmental loads and
the orbit-mean power of the schedule, with boundary nodes at their temperatures. A switched
conductor takes the state that is consistent with the solved temperatures; if both states
are consistent, both results are written. Three uses:

- **Bounds.** With hot fluxes and full duty it lies above the orbit-mean temperature at
  any lower duty; with cold fluxes and idle or no power it lies below. It does not bound
  the orbit maximum or minimum: the swing around it is what the repeating orbit adds.
- **Check of the solver.** Every `cyclic_sweep` point also solves the steady state of its
  own orbit-mean loads and writes it beside the orbit minimum, maximum and time mean. The
  time mean must lie close to the steady value (slightly below it, because radiation goes
  with the fourth power). Rule E6 reports a difference above 3 K. A `transient` under
  constant conditions must end at the steady value (5.15).
- **Quick numbers.** `thermal.py run graphs/x.json --steady` solves only the
  `steady_sweep` cases and the steady value of every `cyclic_sweep` point: seconds with
  cached geometry. It writes to `runs/<name>__steady/` and never replaces a full run.

**The hot and the cold case off-facility** are found by steady states: `steady_cold` and
`steady_hot` in `transfer` and `worksite` cover every orientation and beta, and the
repeating orbits `orbit_cold` and `orbit_hot` and the `cooldown` run at the picked points.

**Loss of power on the facility.** Power can be removed at any time and for any duration,
so the example treats the unpowered state as a design case, not as an accident:

| Question | Case |
|---|---|
| Where does the payload settle if power stays off? | `steady_off_stowed`, `steady_off_operating` (steady) and `off_stowed`, `off_operating` (repeating orbit), cold flux set, every beta. Two poses, because power can go while the lenses are deployed |
| How fast does it cool, and how long until a limit is reached? | `power_loss` (from the coldest idle point) and `power_loss_hot` (from the warmest imaging point): 72 h with the schedule `off`. The time chart shows each node against its limits; the table gives the largest rate of change |
| What happens when power comes back? | `power_on`, from the coldest unpowered point |

**Rate of change.** For every repeating orbit and transient the tables give, per node, the
largest rate of temperature change in deg C per minute (over one time step). A node with
`max_rate_c_per_min` (the lenses: 2 C per minute) that exceeds it is listed by rule E7.

**Initial conditions of a transient: `start`.**

| `start` | Meaning |
|---|---|
| `"end_of_at"` | the solved state of the point named in `at` (the end of the last orbit, or the steady state) |
| `{"uniform_c": 20.0}` | every node at one temperature |
| `{"state_file": "runs/baseline/transfer/bol/states/cooldown.json"}` | a state written by any earlier run, of this or another environment or coating life |
| omitted | steady state of the orbit-mean loads |

**State files.** Every transient case, every point with a time chart and every `heatflow`
point writes `states/<case>__<point>.json`:

```json
{"schema": "tcs-state/1", "graph": "baseline", "graph_sha256": "...", "environment": "transfer", "coating_life": "bol",
 "case": "orbit_cold", "point": "att07_beta-45", "at": "end of the last orbit",
 "temps_c": {"az93": {"jetson": -61.2, "plate": -63.0}, "azw_la2": { }, "silver_teflon_10mil": { }, "silver_teflon_5mil": { }}}
```

**This is how phases are chained by hand:** run `transfer`; give a `transient` case in
`worksite` the state file of its `cooldown`; give an on-facility `transient` case the state
file of that one. A beginning-of-life state may start an end-of-life case. A node the next
graph or environment does not have (the tray, on-facility) is ignored. Each coating starts
from its own entry. If the file was written for a different graph, a node missing from it
is an error unless the start also gives `"default_c"`; extra nodes are ignored with a
warning (rule I1). `thermal.py heatflow` writes a state for any point on demand.

**Schedules** are in `study.json`: `constant` (one mode all the time) and `noon_window`
(`on_mode` for `duty x period`, centred on orbit noon, clipped to the sunlit arc).

### 5.8 The study file

`study.json` holds only what is the same for every payload and every environment:

| Key | Content |
|---|---|
| `coatings` | the candidates, any number: `id`, `label`, `color` (used in every chart), `absorptance` with `bol` and `eol`, `emittance` (hemispherical), optional `min_temp_c` (adhesive limit; reported after a solve), tag, and a `note` for limitations |
| `orbit` | altitude, albedo correction |
| `flux_sets` | `hot` and `cold`: solar constant, albedo, Earth infrared. Boundary temperatures in environment files have one value per flux set |
| `space_temp_k`, `guideline_c` | 3 K; the provider's design recommendation for unpowered hardware, drawn on charts |
| `schedules` | named power schedules built from the modes of the graph file |
| `numerics` | rays per surface, seed, visibility directions, time steps, tolerances |

```json
{"id": "az93", "label": "AZ-93", "color": "#0072b2", "absorptance": {"bol": 0.15, "eol": 0.16}, "emittance": 0.87, "tag": "DERIVED"}
```

**Coating life is an input of the run, like the environment.** `--life bol`, `--life eol`
or both (the default). No graph, environment or case names a life, so any environment can
be run at either. The life is written into every table, state file and chart title, and
the results of the two lives are kept in separate folders (5.12), so a number cannot be
read without it.

The four example coatings: AZ-93, AZW/LA-II, silver Teflon 10 mil, silver Teflon 5 mil.
The limitations of the tapes (specular limit, cold adhesion, flammability of the 10 mil
tape) are in their `note` and are printed in the coating table of the validation report.

### 5.9 The resolved graph

One file per environment and pose used, plus the full view-factor matrix as CSV:

```
runs/<graph>/<environment>/resolved/<pose>.json
runs/<graph>/<environment>/resolved/<pose>.view_factors.csv
```

```json
{
  "schema": "tcs-resolved/1",
  "graph": {"name": "baseline", "sha256": "..."},
  "environment": {"name": "on_facility", "sha256": "..."},
  "pose": "operating",
  "totals": {"mass_kg": 6.1, "c_j_per_k": 4856.34, "area_swept_m2": 0.2302, "area_fixed_m2": 0.0258, "power_w": {"imaging": 50.0, "idle": 11.11, "heater": 27.78}},
  "nodes": [
    {"id": "kick_stbd", "kind": "diffusion", "mass_kg": 1.16, "c_j_per_k": 980.11, "area_m2": 0.0595, "power_w": {}, "limits": {}}
  ],
  "conductors": [
    {"id": "backstop_port", "a": "backstop", "b": "kick_port_rest", "g_w_per_k": 0.739483, "parts_w_per_k": [1.2, 5.01, 3.13125]},
    {"id": "mount", "a": "plate", "b": "facility", "g_w_per_k": 0.1}
  ],
  "surfaces": [
    {"id": "port_outer", "node": "kick_port_rest", "shape": "rect", "normal": [0, -1, 0], "center_m": [0.0, -0.075, 0.075],
     "area_m2": 0.021, "holes_m2": 0.009, "finish": "swept", "back_hit": 0.0,
     "sees": {"space": 0.75, "pc_plate": 0.24, "facility_underside": 0.01}, "space_fraction": 0.75, "earth_view": 0.294}
  ],
    "sky": [
    {"id": "elc_deck_upper", "node": "station", "share_of_sphere": 0.222}
  ],
  "radiation": [
    {"id": "rad:kick_stbd:space", "a": "kick_stbd", "b": "space",
     "ea_m2": {"az93": 0.0125, "silver_teflon_10mil": 0.0118, "silver_teflon_5mil": 0.011},
     "g300_w_per_k": {"az93": 0.077, "silver_teflon_10mil": 0.072, "silver_teflon_5mil": 0.067}}
  ],
  "reference_loads_w": [
    {"flux": "hot", "attitude": "XVV_POS", "beta_deg": 0, "surface": "port_outer",
     "incident": {"solar": 0.0, "albedo": 0.975, "earth_ir": 1.69},
     "incident_clear": {"solar": 0.0, "albedo": 0.975, "earth_ir": 1.69},
     "absorbed": {"bol": {"az93": 1.62, "azw_la2": 1.56, "silver_teflon_10mil": 1.45, "silver_teflon_5mil": 1.36},
                  "eol": {"az93": 1.63, "azw_la2": 1.57, "silver_teflon_10mil": 1.47, "silver_teflon_5mil": 1.37}}}
  ],
  "checks": {"row_sum_error": 1.1e-16, "reciprocity_error": 6.0e-11, "largest_move_from_raw": 0.0015, "sky_agreement": 0.0045}
}
```

(The numbers are illustrative.)

- `sees`: every target with a view factor of 0.001 or more, largest first, and always
  `space`. Targets are payload surfaces, near surfaces and the nodes of sky regions. This is
  the line you read to check a face.
- `sky`: per region its node and the share of the full sphere it owns after overlaps. For a
  `free` environment the listed values are for orientation 0.
- `finish`: `swept` or the id of a fixed finish.
- `g300_w_per_k`: the radiation link linearized at 300 K, to compare with conductors.
- `reference_loads_w`: orbit-mean incident Sun, albedo and Earth infrared per surface at the
  points listed under `reference_loads` in the environment file, and absorbed per coating
  at both coating lives.
  `incident_clear` is the load the same face would get with nothing in the way (no geometry,
  no regions); the ratio is the shading.
- No time stamp: the same inputs give the same bytes, so a diff of two resolved graphs
  shows only real changes.

### 5.10 The interactive view and the heat-flow map

`runs/<graph>/view.html`: one self-contained file with the data embedded. Plain HTML, CSS,
inline SVG and dependency-free JavaScript. No server, no CDN, no build step. Selectors at
the top: environment, pose, coating, coating life.

1. **Graph tab.** Nodes as boxes on a fixed grid at their `view_xy`, so the picture does
   not move between iterations. Conductors solid, width by W/K, value on the line, a switch
   symbol on a switched one. Radiation links dashed, width by `g300_w_per_k`, so they
   compare by eye with conductors; a slider hides weak links. Boundary nodes hatched;
   markers for power, limits and fixed finishes.
2. **Geometry tab.** Three orthographic views and one isometric view of the payload and the
   near surfaces, coloured by node, holes cut out, fixed finishes hatched. Hover highlights
   a surface in all views.
3. **Tables tab.** Nodes, conductors, surfaces, radiation links, sky regions; sortable.
4. **Validation tab.** The findings, the fixed-finish table first.

A click opens a side panel. On a node: mass items with tags, heat capacity, power by mode,
limits, surfaces and all of its links. On a conductor: its parts and the series result. On
a radiation link: `ea_m2` and `g300_w_per_k` per coating and the surface pairs that
contribute most. On a surface: shape, area, holes, finish, `sees`, reference loads with and
without shading.

**The heat-flow map reuses the page.** `runs/<graph>/<environment>/heatflow/<case>__<point>.html`
is the same template with temperatures and watts added. The graph tab then draws an arrow
with watts on every link, fills nodes by temperature, and shows power and absorbed
environmental heat as arrows into each node. The tables tab gains the flow table (every
conductor, every radiation link, and per surface the absorbed Sun, albedo, Earth infrared
and the net heat to space; orbit mean, minimum, maximum), also written as CSV.

### 5.11 Charts

matplotlib, PNG at 150 dpi. One colour per coating everywhere, taken from `color` in
`study.json` (AZ-93 blue `#0072b2`, AZW/LA-II purple `#cc79a7`, 10 mil orange `#e69f00`,
5 mil green `#009e73`). No text that judges. The title of every chart names the
environment, the case and the coating life. Panels: the nodes that have a limit, in
graph-file order; `--all-nodes` gives every node. Charts are drawn from the tables on disk,
so `plot` can redraw them without solving. All paths below are under
`runs/<graph>/<environment>/<life>/`.

Line styles are the same in every chart: orbit maximum solid, orbit minimum dashed, steady
value dotted. Limits: operating limits solid (hot red, cold blue), survival limits dashed
(hot red, cold blue), the provider's design recommendation in grey.

| Chart | One file per | Content |
|---|---|---|
| (a) Temperature against time: `charts/time_<case>__<point>.png` | entry of a case's `time_charts`, and each `transient` case | x: minutes from orbit noon (one orbit) or hours. y: deg C. One line per coating; in a one-orbit chart the steady value of the point as a dotted horizontal line per coating. The node's limits. Eclipse as a grey band; the imaging window as a bar on the top edge |
| (b) Against the swept variable: `charts/sweep_<case>.png` (one per beta for a duty sweep) | `steady_sweep` or `cyclic_sweep` case with a grid | x: beta in deg, or duty in percent. y: deg C. `cyclic_sweep`: per coating the orbit maximum, the orbit minimum and the steady value. `steady_sweep`: per coating the steady value. In a free environment the lines are the warmest and the coldest orientation at each x |
| (b2) Against orientation: `charts/orientations_<case>.png` | sweep case in a free environment | x: the 24 orientations, labelled by where the payload's +z and +x point (for example "z nadir, x ram"). y: deg C. Per coating a vertical bar from the lowest to the highest value over the beta angles |
| (c) Coating comparison bars: `charts/bars_<id>.png` | entry of `bars` | Two panels: highest orbit maximum over the entry's `hot_cases`, lowest orbit minimum over its `cold_cases` (for a steady case the steady value counts as both). x: the nodes with a limit. One bar per coating per node, value printed, the limit that applies (5.7) as a black tick |
| (d) Heat-flow map: `heatflow/<case>__<point>.html` and `tables/flows_<case>__<point>.csv` | entry of `heatflow`; any point on demand | 5.10. For a steady point the flows are the steady flows; for an orbit point the orbit mean, minimum and maximum |

### 5.12 Outputs, caching, run time

```
runs/<graph name>/
  run.json                 hashes of every input, tool version, times, convergence per case
  input/                   exact copies of the graph, study and environment files that were run
  validation.md
  view.html
  summary.csv              per environment, coating life, case, coating and node: highest maximum,
                           lowest minimum, steady value, largest rate of change, where; and the
                           heat flow through the mount (orbit mean and maximum, W)
  <environment>/
    resolved/<pose>.json   and .view_factors.csv (the same for both coating lives)
    <life>/                bol or eol
      tables/<case>.csv    one row per coating, point and node: orbit minimum, maximum, mean;
                           steady value; largest rate of change
      tables/<case>__<point>_history.csv
      tables/flows_<case>__<point>.csv
      states/<case>__<point>.json
      charts/*.png
      heatflow/*.html
.cache/geometry_<key>.npz  view factors and visibility map; shared by all runs
```

- **Separate and comparable.** The folder is named after the graph's `name` (= file stem).
  A changed design is a new graph file with a new name. Every graph runs the same
  environments and study, so two runs have the same tables and `diff` subtracts them.
- **Replaced safely.** A run writes a temporary folder and swaps it in; a locked file (a
  CSV open in Excel) stops the swap and leaves the old run intact. Running one environment
  or one coating life (`--env`, `--life`) replaces only that sub-folder. `run --quick`
  writes to `runs/<name>__quick/` and `run --steady` to `runs/<name>__steady/`; neither
  replaces a full run.
- **Cache.** Key: hash of the placed geometry (payload pose, placement, near surfaces), ray
  count, seed, visibility settings and a version number of the trace code. Masses,
  conductors, power, limits, coatings, coating life, fixed-finish values and sky regions
  are not in the key, so most edits, and every edit of the sky, reuse it.
- **Run time.** Not timed. Expectation from the pieces measured in the council's
  prototypes (a rectangle-only trace of about 40 surfaces: 20 to 35 s; one repeating-orbit
  solve: 0.35 s): a full run of the three example environments at both coating lives in
  several minutes on one core after a geometry edit, about a minute with cached geometry
  on 8 workers. `run --steady`: a few seconds with cached geometry. The 0.35 s is a
  figure of the prototype. Measured with the tool as it is now (desktop, one core,
  compiled kernels; `../README.md` "Run times"): the 7 `orbit` cases of
  `cases/baseline.json` take 0.65 s together, and a cold `run --no-charts` of that case
  file takes 9.3 s.

### 5.13 Command line

One entry script, `thermal_multi_node_sim/thermal.py`:

```
thermal.py check    graphs/baseline.json [--env on_facility]
thermal.py run      graphs/baseline.json [--env on_facility,transfer] [--life bol,eol] [--only hot,duty] [--quick] [--steady]
thermal.py plot     runs/baseline [--all-nodes]
thermal.py heatflow graphs/baseline.json --env on_facility --life eol --case hot --beta 30 --coating az93 [--duty 0.5] [--attitude N]
thermal.py diff     graphs/baseline.json graphs/other.json
thermal.py fmt      graphs/other.json [--check]
```

| Command | Does | Writes |
|---|---|---|
| `check` | load, validate, trace (cached), resolve | `validation.md`, `resolved/`, `view.html`; exit code 1 on an ERROR |
| `run` | `check`, then the cases, tables, state files, charts, heat-flow pages. `--steady`: steady states only (5.7) | the run folder |
| `plot` | redraw the charts from the tables of a run | `charts/` |
| `heatflow` | solve one point and draw its map | one page, one flow table, one state file |
| `diff` | what changed between two graphs: records; then their resolved graphs (areas, heat capacities, conductances, `sees`, links and reference loads that moved by more than 2 percent); then, if both have run, `summary.csv` | terminal and `runs/<b>/diff_against_<a>.md` |
| `fmt` | rewrite a graph or environment file in canonical layout; `--check` only reports | the file |

`--env` defaults to every file in `environments/`; `--life` defaults to both `bol` and
`eol`. Common options: `--study FILE`,
`--out DIR`, `--workers N`, `--no-cache`.

`check` needs no solver. It is the command for building and inspecting a new geometry.

### 5.14 Validation

Each finding has a rule id, a severity (ERROR stops the run, WARN, INFO), the object id and
a sentence that says what to do. Output: `validation.md` and the same list in the viewer.

| Id | Rule | Severity |
|---|---|---|
| S1 | JSON parses; no key twice in one object | ERROR |
| S2 | No unknown key; required keys present; types right | ERROR |
| S3 | Ids well formed and unique; reserved names not used | ERROR |
| S4 | Every reference resolves: conductor ends, materials, finishes, `masked_by`, `power` nodes, pose groups, `mount.node`, `mount.to`, the node of a sky region, the ends of environment conductors, poses, schedules, modes, flux sets, cases named by other cases | ERROR |
| S5 | Ranges: mass, conductance, lengths > 0; absorptance and emittance in [0, 1]; temperatures above -273.15 C; the limits a node has are in the order `cold_survival_c <= cold_operating_c < hot_operating_c <= hot_survival_c`; a coating has both a `bol` and an `eol` absorptance; switch thresholds ordered | ERROR |
| S6 | Tags present and valid where required | ERROR |
| S7 | Conductance above 100 W/K (unit slip?); two conductors between the same pair | WARN |
| S8 | File not in canonical layout (run `fmt`) | WARN |
| S9 | `name` differs from the file stem | ERROR |
| T1 | Node with no conductor and no surface (orphan) | ERROR |
| T2 | Diffusion node with no mass | ERROR |
| T3 | Every diffusion node reaches space or a boundary node through links that carry heat | ERROR |
| T4 | Node with no surface; node tied to the rest by radiation only | INFO |
| M1 | Sum of masses against `totals.mass_kg`: more than 1 percent off | WARN |
| M2 | Sum of power per mode against `totals.power_w`: more than 1 percent off | WARN |
| M3 | A `size_m` mass item whose two largest dimensions match no surface of its node | WARN |
| G1 | Shape well formed: rectangle with one plane and two spans or perpendicular edges; disc and cylinder with positive radius and length; unit normal or axis | ERROR |
| G2 | A hole lies in the plane of its surface and inside it, in every pose used; holes of one surface do not overlap | ERROR |
| G3 | Two surfaces in one plane, facing the same way, overlap (after holes) | ERROR |
| G4 | Payload coordinate beyond +/- 5 m; area below 1e-6 m^2 | WARN |
| G5 | More than 0.1 percent of the rays of a surface first hit the back of another surface. The message names both: "add a hole, add the missing face, or remove a contact face" | ERROR |
| G6 | View-factor rows sum to 1 and are reciprocal; the correction moved a factor by more than 0.01 | ERROR / WARN |
| G7 | Escaped fraction from the visibility map and from the trace (before the split into regions) differ by more than 0.01 | WARN |
| G8 | A reference load `incident` above its `incident_clear` | ERROR |
| K1 | Sky region well formed: half angle in 0 to 180 deg, ranges ordered, `toward` a direction | ERROR |
| K2 | The node of a sky region is not a boundary node | ERROR |
| K3 | Sky regions overlap by more than 1 percent of the sphere (the message names the owner) | INFO |
| K4 | A near surface of the environment farther than 5 m from the payload: enter it as a sky region | WARN |
| K5 | A near surface of the environment that no payload surface sees (view below 0.001) in any pose used | INFO |
| O1 | Table of payload surfaces with a fixed finish: node, finish, area, share | INFO, printed first |
| O2 | A near surface of an environment without a finish | ERROR |
| O3 | A finish that no surface uses | INFO |
| O4 | Table of the coatings: absorptance at each life, emittance, `min_temp_c` and the `note` (limitations) | INFO, printed after O1 |
| P1 | Count of values by tag; list of every ASSUMED and OPEN value, those that wait for Aegis in a table of their own | INFO |
| P2 | `src` names an `INPUTS.md` section that does not exist | WARN |
| I1 | Start state file: node missing and no `default_c` (ERROR); written for another graph or with extra nodes (WARN) | ERROR / WARN |
| E1 | After a solve: energy balance off by more than 0.1 percent of the load | ERROR |
| E2 | A repeating orbit did not converge | ERROR on that row; the row is kept and flagged |
| E3 | Environmental bookkeeping: absorbed plus lost equals incident, per band | ERROR |
| E4 | A solved temperature outside 3 K to 1000 K | ERROR |
| E5 | A node with coated surfaces below the coating's `min_temp_c` | INFO |
| E6 | The time mean of a repeating orbit differs from the steady state of the same point by more than 3 K on some node (expected: below about 1 K, the mean on the low side; larger with a switched conductor) | WARN |
| E7 | A node whose largest rate of change exceeds its `max_rate_c_per_min` | INFO |

G3 with G5 is what makes derived geometry safe: a contact face listed by mistake, a
forgotten hole, a part moved into another, a plate with one face missing each puts some
surface in view of a back side or on top of another in its plane.

When it runs: S, T, M, K1 to K4, O, P, I and G1 to G4 on every command that loads files
(under a second). G5 to G8 and K5 when a geometry is traced. E after solving. `run` does not solve a graph
with an ERROR.

### 5.15 Verification and build order

There is no regression against the first study. The new tool is verified by checks whose
right answer is known independently:

| Area | Check |
|---|---|
| View factors, rectangles | parallel and perpendicular rectangles against the closed forms kept in `radiation.py` |
| View factors, discs and cylinders | coaxial parallel discs; the bore of a cylinder to its end discs; a disc to a coaxial ring, against textbook closed forms |
| Holes | a plate with a hole plus the part in the hole has the view factors of the whole plate; areas add up |
| Closure | inside a closed box every row sums to 1 with nothing to space; a convex body alone sees only space; same seed, same result |
| Receiver-only near surfaces | a payload plate facing a large plate: the large plate's view of it equals `A_p F / A_large`; exchange with a black plate equals the two-surface formula |
| Sky regions | a face looking at the centre of a cap sees sin^2(half angle) of it; two opposite hemispheres at one temperature bring an unpowered payload to that temperature; the Sun inside a region gives zero direct solar with `incident_clear` unchanged; a nadir cap removes the matching part of the Earth view; turning placement and regions together changes nothing |
| Gray-body exchange | two-surface enclosure and three-surface enclosure against the network solution |
| Visibility and loads | no blocker: loads equal the kept `face_fluxes` exactly (Earth view 0.891 nadir, 0.294 side, `INPUTS.md` 8A.2); behind a plate no direct Sun; escaped fraction equals 1 minus the closed-form view factor of the plate; eclipse durations |
| Equilibria | a black plate facing the Sun reaches `(S / sigma)^0.25` scaled by its absorptance, emittance and radiating area; an isothermal box in a uniform infrared field reaches the field temperature |
| Solver | the kept tests of `network.py` and `solve.py` (steady, transient, repeating orbit, switches); a two-node network with an analytic transient through each case kind |
| Steady against transient | a transient under constant loads ends at the `steady_sweep` value; for a conduction-only network the time mean of a repeating orbit equals the steady state of the orbit-mean loads; for one radiating node with a small swing the mean lies below the steady value by the second-order term |
| Coating life | a sunlit plate run at `bol` and at `eol` absorbs in the ratio of the two absorptances; its infrared links are identical |
| Energy | rule E1 and E3 hold on every solve of the example (run as a test) |
| State files | a transient split in two with a state file in between equals the unsplit transient |
| Inputs | one test per validation rule: one mutation of the example that must give exactly that finding; `fmt` is stable |
| Reports | each chart has the expected panels and lines; the HTML holds its data and no `http` reference |
| End to end | `run --quick` on the example writes every expected file with no ERROR |

Build order, tests green at each step:

1. `inputs/`: schemas, loader, `fmt`, static validation, the example files.
2. `geometry/`: shapes, placement, trace, visibility, sky regions, with the analytic checks.
3. `resolve/` and the viewer. **`check` works from here**, so the new payload geometry and the sky regions can be entered and inspected while the rest
   is written.
4. `cases/`: loads, assembly, the three kinds, state files, tables.
5. Charts, heat-flow pages, `diff`.
6. Delete the old modules and their tests; archive the old results; rewrite `README.md`.

### 5.16 The agent edit workflow

Rules for the agent (in `graphs/README.md`):

1. A design change is a new graph file: copy the parent to `graphs/<new name>.json`, set
   `name`, change `description`, edit the copy. Do not edit `study.json` or an environment
   file for a design change.
2. Change records, not results: use `size_m`, bar parts, `count` and `masked_by`, so the
   tool does the arithmetic.
3. Every new or changed value gets a `tag`, and a `src` or a `note` that says why.
4. After every edit: `fmt`, then `check`. Fix every ERROR. For every WARN, fix it or say in
   the hand-over why it stands.
5. Hand over: the text diff of the file, the output of `diff` against the parent, and the
   path of `view.html`.

| Edit | Steps |
|---|---|
| Resize a plate | change its surfaces; change `size_m` of its mass item; change bar parts that run through it; add or remove a face of a neighbour that became exposed or covered |
| Move or resize a part set into a face | change that part's surface; the hole follows through `masked_by` |
| Add a node | add it with `mass`, its exposed `surfaces`, `view_xy`, optional `limits`; add a `power` row if it dissipates; add at least one conductor |
| Delete a node | remove the node, its `power` row, every conductor that names it and its surface ids from every `masked_by` |
| Change a link | edit the part that changed, or add or remove a conductor |
| Leave a surface uncoated | add `"finish": "<id>"`; add the finish to the table if it is new |
| Turn the payload on the facility | edit `placement.rotate` in a copy of the environment file |
| Change what the station blocks | edit `sky` in the environment file; check `sees` and the `sky` block of the resolved graph |
| Add a nearby object (carrier plate, neighbour) | add surfaces to an environment node |
| Quick look at a design step | `run --steady`, then compare `summary.csv` with the parent's steady run |

Your review, in order: the text diff; `thermal.py diff parent child`; `view.html` (geometry tab for placement, graph tab for links, validation tab for findings and assumed values); after `run`, the charts.

### 5.17 The other files in the folder

| File | Fate |
|---|---|
| `INPUTS.md` | stays the record of what was stated and researched; updated on 2026-11-30 (4.4). A short new section maps each of its sections to the graph, environment or study file |
| `RESULTS.md`, `results/`, `core_breakdown.html` | deleted (they were first moved to `archive/2026-11_v1_study/`; the owner then removed the archive) |
| `research/` | unchanged |
| `README.md` | rewritten: what the tool is, the six commands, the layout, the known limits of 5.6 |
| `design/` | this spec; the example files move to `graphs/`, `environments/` and `study.json` |
| `council/` | round files of the design council; deleted |
| `.gitignore` | add `runs/` and `.cache/` |

### 5.18 Deliberately left out

- Bands and corners; coating states other than beginning and end of life.
- Design search, sensitivity tornado, lever sweeps, decision matrix, any score or verdict.
- Regression against the first study's numbers.
- A station geometry model; a transfer path or waypoints; an automatic mission timeline.
  Chaining is by state file.
- A sky or polar-plot viewer.
- Sky regions that move or change temperature during an orbit; sunlight reflected by the
  station.
- Radiative exchange between near surfaces of the environment.
- Shapes beyond rectangle, disc and cylinder; holes in cylinders; automatic contact
  detection (holes are written, validation proves them).
- Specular reflection; more than two wavelength bands.
- Random orientations; multi-window duty patterns.
- Steady states with the loads frozen at one orbit position.
- A thermal model of the carrier and the facility: the PC is a boundary temperature in
  the example, and Aegis cannot share the station thermal model. The schema allows a
  floating carrier (a `diffusion` node and a conductor) if the numbers become known.
- A web server; any JavaScript library; time-stamped run folders.
- Changes to the solver.
