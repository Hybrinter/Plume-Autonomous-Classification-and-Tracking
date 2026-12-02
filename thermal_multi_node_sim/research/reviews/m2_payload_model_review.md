# Milestone 2 review: assembled payload model (`tcs/payload.py`, `tcs/boundaries.py`)

Role: independent reviewer. Checked files were not edited. Inputs: `INPUTS.md`, `README.md`,
`tcs/types.py`, the two modules, their tests, the public API of the core modules, and the
research notes and reviews named in the task. Nothing outside `thermal_multi_node_sim/` was read.
Units SI; temperatures in deg C unless marked K. File and line references are to the files as
they were on 2026-11-25 at about 15:45 local time.

Independent checks are in `tests/test_review_m2.py` (14 passing checks, 6 strict xfail tests,
one per defect that a test can expose). Numbers quoted below as "reviewer run" were produced
with the public API of the model; where a module constant had to be changed for a sensitivity
it was patched in memory only.

## 0. Summary

Gates at the start of the review (repository root):
- `uv run pytest -c thermal_multi_node_sim/pytest.ini thermal_multi_node_sim/tests -q`:
  126 passed, 6 xfailed (the 6 are in `test_review_m1.py`).
- `uv run ruff check thermal_multi_node_sim/tcs thermal_multi_node_sim/tests`: all checks passed.
- `uv run mypy thermal_multi_node_sim/tcs`: no issues in 9 source files.
The gate state at the end of the review is in section 13 (core modules were being edited by
another agent while this review ran).

Verdict on the model: the network assembly is sound. Energy closes to 1e-9 W, the topology
matches INPUTS section 4, areas and normals are right, Earth infrared is not double counted,
the schedules average correctly, and all four first-look claims reproduce. The defects are in
baseline choices and in three geometry or reading assumptions, not in the arithmetic.

Verdict on the first-look results:
- (a) reproduces to 0.5 K (rounding of the quoted values). The structure temperatures (55 to 80 C) are a real consequence of
  the inputs, but only with 18 W flowing into the facility. The 111 C camera value is half
  real and half corner artifact: 38 K of it is the drop across one ASSUMED joint at its low
  value combined with one ASSUMED reading of "on top of the optics". Best estimate for the
  same case is 70 to 85 C. The visible camera exceeds 45 C in every variant, so the
  qualitative finding stands.
- (b) is plausible (-62 C against a free-space band of -78 to -100 C for all-white hardware;
  the black cavity and black Jetson and motor faces explain the difference). It is not the
  cold bound: with the default tray at beta 0 the same model gives -72 C.
- The strap split (3.0 W black assembly, 7.3 W low-emittance assembly) reproduces: 3.04 and
  7.28 W.
- The heat pipe claim holds for the modelled bolted-end pipe: two steady branches exist only
  with the colder end between about -3 and +3 C.

Findings: 3 blockers, 9 should-fix items, 12 notes (section 1).

## 1. Findings

### Blockers (fix before the decision study is run)

B1. The on-facility baseline uses the facility as a heat sink.
- Where: `tcs/boundaries.py:86` (`MOUNT_G_NOMINAL_W_PER_K = 1.0`), `:185` and `:217`
  (default argument of both on-facility constructors).
- Evidence: case (a) sends 18.3 W of 50 W into the facility node (5.0 W from the EPS, 10.1 W
  from the port kickplate, 3.3 W from the starboard kickplate). INPUTS 2.2 (GIVEN): the owner
  "was told NOT to sink extra heat into the facility surface". INPUTS 8A states that GIVEN
  statements are the on-facility baseline. The facility review (section 6) notes that 1 W/K
  exceeds the total radiative conductance of the payload, so an unsourced number sets the
  heat balance. Reviewer runs of case (a) against the mount conductance:

  | mount G (W/K) | Q to facility (W) | camera | Jetson | motor stator | plate | EPS |
  |---|---|---|---|---|---|---|
  | 0 | 0.0 | 127.9 | 112.7 | 99.7 | 84.1 | 100.8 |
  | 0.05 | 2.5 | 125.8 | 110.4 | 97.5 | 79.5 | 96.2 |
  | 0.3 | 10.3 | 118.7 | 102.6 | 89.9 | 64.5 | 81.1 |
  | 1.0 (baseline) | 18.3 | 111.3 | 94.0 | 81.6 | 48.3 | 65.0 |
  | 10 | 25.6 | 104.1 | 85.4 | 73.2 | 32.6 | 49.2 |

  The same choice sets the cold case. Unpowered, cold corner, beta 0, facility 0 C: with
  1 W/K the lenses sit at -11 C and the payload draws 8.9 W from the facility; with 0 W/K
  they sit at -30 to -33 C (below the -20 C limit).
- Fix: make the baseline an isolated mount. Recommended baseline `mount_g_w_per_k = 0.05`
  (isolating washers, the "isolated" value of the conduction notes; 2.5 W in case (a)), with
  0 as the bound, and 1 and 5 W/K as sensitivity cases labelled "needs an Aegis heat-flow
  allowance". Use ONE conductance for the hot and the cold case of a design (it is hardware).
  Report the orbit-average and peak heat flow into the facility, with sign, in every result
  row, and flag any case above a stated allowance (suggest 10 percent of dissipation until
  Aegis gives a number). Then size `plate_exposed_area_m2` to close the hot case: reviewer
  runs show that 0.078 m^2 of exposed AZ-93 plate with an isolated mount gives the same
  temperatures as the 1 W/K sink (camera 109.5, Jetson 91.9, EPS 61.1 C), and 0.04 m^2 gives
  camera 115.5, Jetson 98.9 C. This is the "how much plate area is needed" answer that
  INPUTS 3.2 asks for; the present baseline hides it.
- Test: `test_baseline_hot_case_does_not_sink_into_facility` (xfail).

B2. The lens-front radiating areas are four times the lens apertures.
- Where: `tcs/payload.py:815-833` (the whole front face of the assembly box is split between
  the two lens fronts; the ASSUMED aperture diameters are used only as a ratio), node
  mapping at `:909-910`.
- Evidence: `lens_vis_front` is 0.00503 m^2 and `lens_swir_front` 0.00197 m^2; the ASSUMED
  apertures (40 mm and 25 mm, `:90-91`) are 0.00126 and 0.00049 m^2. In the operating pose
  these faces look straight out of the +z opening (view factor 0.94 and 0.91), so the error
  goes directly into the lens balance. Reviewer run with true-area lens patches (rest of the
  front face assigned to the camera mount): visible lens front in case (a) 62.8 C instead of
  49.2 C; nominal corner 59.5 C instead of 48.5 C. The first-look value passes the 60 C lens
  limit; the corrected value fails it. The 23 K front-to-barrel difference in (a) also
  contradicts INPUTS 8A.3 (2.5 to 8 K); with true areas it is 9.5 K at the low link value.
  With the oversized fronts 25 percent of all flux entering the +z opening lands on the two
  lens fronts. The same error makes the lens fronts cool too fast in every eclipse and
  off-facility transient (cold-pessimistic), so it is not conservative in one direction.
- Fix: build the two lens fronts as patches of the true aperture area inside the front face
  and give the rest of that face to the assembly surface. Expose the aperture diameters.
- Test: `test_lens_front_area_matches_aperture` (xfail).

B3. The governing camera result rests on a reading that cannot be swept.
- Where: `tcs/payload.py:201-202` (`PAD_VIS_NODE`, `PAD_SWIR_NODE`, module constants),
  used at `:673-674`; `:175` (`G_CAMERA_MOUNT` low value 0.1 W/K); `:908` (all five
  non-front faces of the assembly box radiate from the camera mount node, so the camera
  bodies and lens barrels have no radiating area).
- Evidence: in case (a) each camera sheds 5 W through 0.1 W/K (camera bolts) in parallel
  with 0.03 W/K (C-mount): 5 / 0.13 = 38.5 K; the model gives 38.3 K. Reviewer runs:

  | Variant of case (a) | camera (C) | camera mount (C) |
  |---|---|---|
  | as built (hot corner) | 111.3 | 73.0 |
  | `G_CAMERA_MOUNT` 0.4 W/K only | 85.1 | 73.8 |
  | pads on the camera bodies only | 84.9 | 71.1 |
  | links at nominal only (C-mount 0.15) | 92.8 | 69.6 |
  | joints at nominal only | 84.2 | 72.7 |
  | nominal corner | 75.9 | 67.0 |
  | nominal corner, pads on cameras | 70.0 | 66.0 |
  | cold corner | 65.5 | 62.2 |

  The GIVEN pad sizes (0.050 x 0.030 m visible side, 0.025 x 0.030 m SWIR side) fit the top
  of 29 to 30 mm wide camera bodies at least as well as cylindrical lens barrels, so the
  camera-body reading is not the less likely one. The conduction notes call this "what is
  OPEN and matters more". The low camera joint value (0.1 W/K for 2 to 4 bolts) is below one
  M2 bolt of the handbook table quoted in the conduction review (0.21 W/K small stiff parts).
  A 111 C camera body with any view of 60 to 70 C walls would also radiate 1 to 2 W, which
  the model cannot represent.
- Fix: add a `DesignConfig` field for the pad contact (lens barrels or camera bodies) and
  report both until the owner answers; give the camera bodies and lens barrels their own
  share of the assembly box area; raise the low camera joint value to about 0.2 W/K or
  justify 0.1.
- Tests: `test_pad_contact_is_a_design_input` (xfail);
  `test_camera_rise_comes_from_one_joint_and_one_reading` (passes, records the sensitivity).

### Should fix

S1. Stowed lenses look half at open space, not at the cover.
- Where: `tcs/payload.py:86` (`COVER_FRACTION_DEFAULT = 0.5`), `:853-864` (cover on the
  plate-side half of the +x face), `:796-798` (stowed box centred at z = 0.075 m, lens face
  from z = 0.040 to 0.110 m).
- Evidence: stowed view factors of the visible lens front: cover 0.39, +x opening 0.39; SWIR
  0.36 and 0.36. INPUTS 2.1 (GIVEN): stowed, "the lenses then look at an aluminum cover". With
  `cover_fraction` 0.75 the split is 0.68 / 0.10; with 1.0 it is 0.77 / 0. The steady
  unpowered temperature changes little (the assembly is isothermal within 2 K; a full cover
  is 3 K colder because it also shuts out absorbed flux), but the transient and any
  powered-stowed case see the wrong lens environment.
- Fix: position the cover so that it shadows the stowed lens face (cover from the plate to at
  least the top of the lens face, about 0.75 of the height), or model the cover as its own
  rectangle with size and offset. Add the cover size to the owner questions (done below).
- Test: `test_stowed_lens_fronts_look_at_cover` (xfail).

S2. Jetson limits are on the wrong nodes.
- Where: `tcs/payload.py:398`.
- Evidence: INPUTS 5.3: "90 at die, about 80 at the cooled surface". The table puts 80 C on
  the Jetson node (the die side of the TIM) and nothing on `kick_port_jetson` (the cooled
  surface). In case (a) the Jetson node is 94.0 C and the plate under it 79.4 C; the margin
  reported is 10 K too pessimistic on one node and the 80 C check is absent on the other.
- Fix: Jetson node 90 C, `kick_port_jetson` 80 C.
- Test: `test_jetson_limits_split_die_and_cooled_surface` (xfail).

S3. Coating per face is not possible for the kickplates.
- Where: `tcs/payload.py:289` (one `kickplate_finish`), `:293` (one `cavity_finish` for five
  inner faces).
- Evidence: INPUTS 6 (GIVEN): "Coating per face may differ". Port is sunlit all orbit at
  positive beta and starboard is 75 percent blocked; a different finish per kickplate is the
  most obvious design option of the study.
- Fix: `port_finish` and `starboard_finish`; consider a separate finish for the plate inner
  face and for the lens fronts (glass is not black anodize).
- Test: `test_kickplate_finish_can_differ_per_face` (xfail).

S4. Blocked-view hardware temperature defaults to the mounting surface temperature.
- Where: `tcs/boundaries.py:207`.
- Evidence: the owner gave 0 to 30 C for the mounting surface, not for the station structure
  that fills the starboard view. The facility notes give -50 / -10 / +50 C for that hardware.
  The default makes the cold case warm: unpowered, isolated mount, beta -75: lenses -28 to
  -31 C with the 0 C default, -39 to -44 C with -60 C hardware. In the hot case +50 C
  hardware adds 1.3 K at the cameras and 4 K at the motor.
- Fix: make the hardware temperature an explicit input of the baseline; baseline -10 C
  nominal with -50 and +50 C as cold and hot values; keep the facility plane (S5) at the
  facility temperature. Also run the cross cases the facility review asks for (high blockage
  with cold hardware, low blockage with hot hardware); `RESEARCH_BLOCKED` at `:88-102` only
  pairs low with cold and high with hot.

S5. The facility and the tray are never seen by the side faces.
- Where: `tcs/payload.py:22-24` (convex exterior), `tcs/boundaries.py:83` and `:206`
  (`ZENITH_BLOCKED_ON_FACILITY` applies only to faces with a -z normal; there are none, so
  the constant has no effect on any result).
- Evidence: every side face stands on the carrier plane. The closed-form perpendicular
  view factor from a 0.15 m high wall to that plane is 0.11 (0.045 m margin), 0.20 (0.125 m
  margin) and 0.25 to 0.28 for a plane 0.3 to 1 m wide (facility structure, or the transfer
  tray). The model gives these faces a full hemisphere of space. Reviewer estimate with the
  existing blocked fractions: 0.15 on ram, wake and port adds 0.8 K at the cameras in (a);
  0.30 adds 1.6 K. Off-facility the tray fills about a quarter of every side-face view and
  the tray temperature is solved, so the error is larger there (cold-conservative).
- Fix: add a view fraction from each side face to the mount plane, linked to the facility
  node on-facility and to the tray node off-facility, default from
  `perpendicular_rect_view_factor` with the plate margin.

S6. Plate edge faces are left out.
- Where: `tcs/payload.py:23-24` (stated simplification).
- Evidence: the +z edges of both kickplates and the backstop (0.0066 m^2) and the +x ends of
  the kickplates (0.0038 m^2) add 0.0104 m^2, 17 percent of the owner radiating area of
  0.0626 m^2. In case (a) they would reject about 4 W of 63 W radiated (3 to 4 K). Leaving
  them out is conservative hot and not conservative cold.
- Fix: add them as exterior faces on the kickplate and backstop nodes.

S7. A steady solve with a switch returns the starting branch without complaint.
- Where: `tcs/payload.py:719` and `:735` (`initial_on=False`); `tests/test_boundaries.py:59-63`
  (helper asserts `converged` only).
- Evidence: `solve_steady` on the beta +75 full-power case with `heat_pipe=True` (nominal
  corner) returns the OFF branch with `self_consistent=False` (Jetson 71.7 C); the only
  consistent branch is ON (69.4 C). A study loop that checks only `converged` reports a state that cannot exist.
- Fix: the study layer must call `solve_steady_branches` (or assert `self_consistent`) for
  every design with a heat pipe or a lens strap switch, and report all branches.

S8. Strap band does not contain the GIVEN value and may count the imaging-end joint twice.
- Where: `tcs/payload.py:179`.
- Evidence: INPUTS 4: the owner believes 0.2 W/K is "the overall value between the end
  fittings". The band 0.082 / 0.133 / 0.176 puts a bolted joint at both ends. At the imaging
  end the end fitting is the part that compresses the pads, and the pads are already separate
  conductors; only the backstop end clearly has a bolted joint. With one bolted end the band
  is 0.12 / 0.16 / 0.19 W/K. The Jetson strap has no override at all (`:690`).
- Fix: carry the GIVEN reading as the high level or as a named variant; add an override for
  the second strap.

S9. The cold bound must be searched on temperature, not on absorbed sunlight, and with the
tray.
- Where: study layer; `tcs/boundaries.py:104-108`, `:241-275`.
- Evidence: reviewer runs, default finishes, stowed, nominal corner, cold environment, mean
  payload temperature of the coldest axis-aligned attitude: adiabatic mount -49 C (beta 0),
  -53 C (30), -61 C (60), -69 C (75); the least-Sun attitude at beta 75 is 4 K warmer than
  the coldest one. With the default tray: -72 C at beta 0 (the tray edge-on to the orbit
  plane sits near -80 C and pulls the payload down) and -51 C at beta 75. The first-look
  -62 C is therefore neither the bound nor a typical value. The -40 C default for blocking
  hardware off-facility is warmer than the payload in every cold case, so any non-zero
  `neighbor_blocked` is a heat source; unpowered neighbors would sit near the tray
  temperature.
- Fix: for the off-facility cold case scan beta, all 24 attitudes (plus random ones), both
  mounts (adiabatic and tray) and the cold corner, and take the minimum lens temperature. Tie
  the neighbor temperature to the tray node or sweep it down to -100 C.

### Notes

N1. Backstop width. `tcs/payload.py:79` and `:30-32`: a 0.110 m backstop cannot span the
0.125 m clear gap between two 12.5 mm kickplates in a 0.150 m envelope. Either 0.110 m is the
height (then the wake side has a 0.040 x 0.125 m opening that the model closes) or there are
brackets. Owner question. The exterior area follows the owner definition either way.

N2. Aegis guideline. INPUTS 2.3 (-46 to +55 C) is not in `LIMITS` or anywhere else. Add it as
a reported band for every node.

N3. Heater battery. The 4 Wh battery (INPUTS 6 lever) cannot be represented; `build_case` has
no extra load input. 12 to 24 mW is negligible, but the study must be able to say so.

N4. Jetson as one node. `tcs/payload.py:976-983`: sunlight absorbed on the ASSUMED black outer
face (11.9 W in case (a), 15 percent of all load) must cross the die TIM. On real hardware
that face is the far side of a carrier board. With white Jetson and motor outer faces the Jetson
is 16.5 K cooler (77.5 C) and the facility flow drops to 14.7 W. Owner question on that face.

N5. Mounting plate. `tcs/payload.py:520-544`: the plate takes the mass remainder (0.59 kg) and
does not grow with `plate_exposed_area_m2`; its capacitance and the 6.1 kg total are then
inconsistent at large exposed area. The exposed plate is one node with no view of the
kickplates (fin efficiency about 0.98 for 7 mm aluminum, acceptable).

N6. Reporting gaps in `heat_flows` (`tcs/boundaries.py:753-786`): there is no key for
radiation from the imaging nodes out through the openings (8.4 W in case (a), the largest
single path from the assembly); with a tray `mount` is an internal flow, so
`ext + open + mount` double counts; `ext:` values are gross emission, not net of absorbed
flux. Signs are correct and the flows close (see section 9).

N7. EPS loss. `tcs/boundaries.py:319` and `tcs/payload.py:354-362`: loss proportional to the
delivered power (1.1 W at idle). A real converter has a fixed part. ASSUMED; state it.

N8. Unused inputs. `P_JETSON_MIN_W` and `P_JETSON_HEATER_W` (`tcs/payload.py:160-161`) are
defined and never used. The 5 to 7 W minimum state and a Jetson-off state should be named
options of `OperatingSchedule`.

N9. Uniform blockage of environment flux. `tcs/boundaries.py:588`: the 75 percent starboard
blockage also removes 75 percent of the Earth infrared and albedo on that face. Station
structure that hides deep space need not hide the Earth below. Effect at most 1.3 W in the
hot case (not conservative hot).

N10. Diffuse entry of direct sunlight. At beta 75 the Sun enters the +z opening 75 deg off
the normal from the port side. The diffuse treatment gives the right flux on surfaces
parallel to the opening and spreads the rest evenly; acceptable, but the split between the
two side walls is not physical. State it with the results.

N11. Assembly box and switch constants are not exposed. `ASSEMBLY_*` (`:87-89`),
`LENS_SWITCH_T_ON_C` / `T_OFF_C` (`:198-199`, comment says "swept"), `HEAT_PIPE_END_JOINTS`
(`:191`, a string that selects nothing; the embedded-end band 0.6 / 1.4 / 5 W/K of INPUTS
8A.5 cannot be chosen). The view-factor cache key (`:869-878`) would also miss a change of
the box size.

N12. Bolt count. `N_BOLTS_PER_JOINT = 2` (`:185`) is the GIVEN minimum and is used at every
corner, the cold one included. More bolts on the 0.2 m kickplate-to-plate joint are likely.
Hot-conservative, not cold-conservative.

## 2. Traceability of GIVEN inputs (INPUTS sections 2 to 6)

| Input (section) | Where used | Verdict |
|---|---|---|
| Off-facility unpowered (2.1) | `build_case(schedule=None)` | correct |
| Off-facility durations 1 + 1 week (2.1) | not in these modules (study layer) | not yet used |
| 4 Wh battery (2.1, 6) | nowhere | missing (N3) |
| Attitude unknown, must be bounded (2.1) | `off_facility(r_body_to_lvlh)` | correct (see S9) |
| Stowed lenses look at the cover; cover on the plate (2.1) | `Pose.STOWED`, `cover_plate`, cover patch | conductor correct; view wrong (S1) |
| 50 W total, breakdown (2.2, 5.2) | `PowerState.full`, `OperatingSchedule` | correct |
| Utilization about 50 percent, design parameter (2.2) | `imaging_min_per_orbit` 45 min of 92.8 | correct, exposed |
| No imaging in eclipse; Jetson always on (2.2) | `_power_at` | correct |
| Jetson 25 W in eclipse as heater (2.2) | `jetson_eclipse_w` (default 10 W) | correct, exposed |
| Aperture open, lenses see Earth (2.2) | `Pose.OPERATING`, +z opening, blocked 0 | correct |
| Mounting surface 0 to 30 C (2.2) | `MOUNT_TEMP_COLD_C`, `MOUNT_TEMP_HOT_C` | correct |
| Do not sink heat into the facility (2.2) | mount G 1 W/K, 18 W | NOT respected (B1) |
| Aegis guideline -46 to +55 C (2.3) | nowhere | missing (N2) |
| Plate normal nadir; facility blocks zenith (3.1) | body -z; blocked[-z] = 1 | frame correct; blockage has no effect (S5) |
| Stowed lens ram, backstop wake (3.1) | +x, -x | correct |
| Port carries Jetson, starboard carries motor (3.1) | -y, +y exterior faces | correct |
| Starboard blocked; port, ram, wake clear (3.1) | blocked (0, 0, 0.75, 0, 0, 1) | correct (0.75 ASSUMED) |
| Jetson on the outer port face, die on the plate (3.1, 4) | `jetson_outer`, `jetson_tim` | correct |
| Envelope 0.200 x 0.150 x 0.150 m (3.2) | `ENV_*` | correct |
| Total mass 6.1 kg (3.2, 5.1) | plate takes the remainder | correct (plate inside 6.1 kg is ASSUMED) |
| Kickplates 0.200 x 0.150 x 0.0125 m (3.2) | `KICK_*` | correct |
| Backstop 0.110 x 0.150 x 0.0125 m (3.2) | `BACKSTOP_*` | used; orientation unclear (N1) |
| Motor footprint 0.070 x 0.070 m (3.2) | `MOTOR_FOOT_*`, `motor_outer` | correct, counted once |
| Jetson footprint 0.100 x 0.090 m (3.2) | `JETSON_FOOT_*`, `jetson_outer` | correct, counted once |
| Exposed plate area is a design variable (3.2) | `plate_exposed_area_m2` | correct; hidden by B1 |
| Radiating area 0.0626 m^2 (3.3) | `owner_radiating_area_m2` | correct |
| Inner faces and open cavity (3.3) | cavity enclosure | correct |
| 6061 structure, copper fittings, steel bolts (3.4) | k 167, cp 896 and 385 | correct |
| Lens on camera (4) | `vis_cmount`, `swir_cmount` | correct |
| Cameras bolted to the mount, 0.2 kg (4) | `*_camera_mount` | correct |
| Pad on top of the optics, end fitting 0.1 kg (4) | `pad_vis`, `pad_swir` to lens nodes | ASSUMED reading, not exposed (B3) |
| Pad areas 0.050 x 0.030 and 0.025 x 0.030 m (4) | `G_PAD_*` (k, t ASSUMED) | correct |
| Strap 0.125 m, 0.2 W/K, end fitting to backstop (4) | `strap_camera` | node correct; value see S8 |
| Motor is the only mechanical path (4) | `motor_path` mount to stator | correct |
| Path independent of pointing (4) | conductors do not depend on pose | correct |
| Backstop to both kickplates (4) | `backstop_port`, `backstop_stbd` | correct |
| Motor in starboard cut-out (4) | `stator_kick` | correct (cut-out mass not removed) |
| Second strap, Jetson area to starboard (4) | `strap_jetson` from `kick_port_jetson` | correct |
| EPS on the mounting plate (4, 5.2) | `eps_plate` | correct |
| M3 or M4, at least two per joint (4) | 2 x M4 | correct (N12) |
| Component masses (5.1) | `GIVEN_MASSES_KG` | correct; imaging sums to 1.000 kg |
| Jetson 25 / about 10 / 5 to 7 W (5.2) | 25 and 10 used; 6 W unused | partly (N8) |
| Lens, camera, motor limits (5.3) | `LIMITS` | correct |
| Jetson 90 C die, 80 C cooled surface (5.3) | 80 C on the Jetson node | wrong node (S2) |
| No margin (5.3) | `summarize` raw differences | correct |
| Rotating parts: coatings only (6) | `assembly_finish` | correct |
| Coating per face may differ (6) | one kickplate field | not possible (S3) |
| No multilayer insulation (6) | none used | correct |
| Heat pipes on stationary parts (6) | `heat_pipe` option | correct (S7, N11) |
| Operational levers (6) | `OperatingSchedule` | correct except battery (N3) |

## 3. ASSUMED constants

Exposed = can be changed through `DesignConfig`, `Corner`, `BoundaryCase`, `TrayConfig` or
`OperatingSchedule` without patching the module.

| Constant (file:line) | Value | Defensible | Exposed |
|---|---|---|---|
| `COVER_FRACTION_DEFAULT` (payload:86) | 0.5 | no for stowed (S1) | yes |
| `ASSEMBLY_AXIS/WIDTH/THICK_M` (87-89) | 0.12 / 0.10 / 0.07 m | yes for a 1 kg assembly | no |
| `VIS/SWIR_APERTURE_D_M` (90-91) | 0.040 / 0.025 m | yes; misused (B2) | no |
| `MASS_HOOD/STRAPS/EPS/COVER/FASTENERS` (125-129) | 0.231 / 0.29 / 0.30 / 0.15 / 0.30 kg | yes (conduction notes) | no |
| `VIS_FRONT_MASS_FRACTION`, `MOTOR_ROTOR_MASS_FRACTION` (130-131) | 0.165, 0.3 | yes | no |
| Specific heats, density (132-139) | 800 / 700 / 500 / 600 J/kg/K, 2700 kg/m^3 | yes | no |
| `G_VIS_FRONT_BARREL` (173) | 0.03 / 0.05 / 0.10 W/K | yes (review) | corner.links |
| `G_CMOUNT` (174) | 0.03 / 0.15 / 0.5 | yes (review) | corner.links |
| `G_CAMERA_MOUNT` (175) | 0.1 / 0.4 / 1.0 | nominal yes; low too low (B3) | corner.joints |
| `G_PAD_VIS`, `G_PAD_SWIR` (176-177) | 2.25 / 9 / 36, 1.125 / 4.5 / 18 | yes; not limiting | corner.joints |
| `G_MOUNT_END_FITTING` (178) | 0.3 / 0.8 / 2.0 | yes | corner.joints |
| `G_STRAP_END_TO_END` (179) | 0.082 / 0.133 / 0.176 | yes per 8A.3; see S8 | camera strap only |
| `G_MOTOR_PATH` (180) | 0.01 / 0.02 / 0.15 | yes (review) | corner.links |
| `G_STATOR_KICK` (181) | 0.3 / 1.0 / 3.0 | nominal yes; low is 3 times below 4 x M3 handbook | corner.joints |
| `G_JETSON_TIM`, `G_PORT_SPREAD` (182-183) | 2 / 5 / 20, 3 / 5 / 8 | yes | corner.joints |
| `G_M4_PER_BOLT` (184) | 0.25 / 0.6 / 1.0 | yes (review) | corner.joints |
| `G_EPS_PLATE`, `G_COVER_PLATE` (186-187) | 0.3 / 1 / 3, 0.1 / 0.5 / 2 | yes | corner.joints |
| `HEAT_PIPE_G_ON/OFF`, thresholds, `Q_MAX` (189-194) | 0.14 / 0.37 / 1.3; 0.01 / 0.016 / 0.03; +2 / -2 C; 10 W | yes for bolted ends | G by corner.links; rest no |
| `LENS_SWITCH_*` (196-199) | 0.6 / 0.9 / 1.2; 0.015 / 0.018 / 0.02; 5 / 0 C | measured in 8 Torr CO2; vacuum OPEN | no (N11) |
| `PAD_VIS_NODE`, `PAD_SWIR_NODE` (201-202) | lens barrels | open reading (B3) | no |
| Default finishes: cover, plate AZ-93; cavity, assembly, Jetson face, motor face black anodize (289-296) | | all guesses; cavity, assembly and Jetson face drive results | yes |
| `P_JETSON_OTHER_W`, `P_JETSON_MIN_W` (159-160) | 10, 6 W | yes | schedule fields |
| `STARBOARD_BLOCKED_BASELINE` (boundaries:82) | 0.75 | yes | yes |
| `MOUNT_G_NOMINAL_W_PER_K` (86) | 1.0 W/K | not as baseline (B1) | yes |
| hardware temperature = mount temperature (207) | 0 / 30 C | no for cold (S4) | yes |
| `RESEARCH_BLOCKED/HARDWARE_C/FACILITY_C` (88-102) | notes plus review 0.90 nadir | yes as sweep; pairing fixed (S4) | level only |
| `OFF_FACILITY_HARDWARE_C` (104) | -40 C | warm for a cold case (S9) | yes |
| `TRAY_AREA_M2`, `TRAY_FINISH`, `TRAY_CAPACITANCE_J_PER_K`, `TRAY_G_PLATE_W_PER_K` (105-108) | 1 m^2, clear anodize, 18 kJ/K, 1 W/K | guesses; no source | yes |
| `IMAGING_MIN_DEFAULT`, `JETSON_ECLIPSE_DEFAULT_W`, `MOTOR_IDLE_DEFAULT_W` (110-112) | 45 min, 10 W, 0 W | yes; motor idle is an owner question | yes |

## 4. Topology

Conduction network from `conductor_table` and `build_case` (hot-corner values in W/K):

```
vis_lens_front   -- vis_lens_barrel   0.030  (front element)
vis_lens_barrel  -- vis_camera        0.030  (C-mount)
swir_lens        -- swir_camera       0.030  (C-mount)
vis_camera       -- camera_mount      0.100  (camera bolts)
swir_camera      -- camera_mount      0.100  (camera bolts)
vis_lens_barrel  -- end_fitting       2.250  (visible pad)
swir_lens        -- end_fitting       1.125  (SWIR pad)
camera_mount     -- end_fitting       0.300  (end fitting bolts)
end_fitting      -- backstop          0.082  (camera strap)
camera_mount     -- motor_stator      0.010  (shaft and bearings)
motor_stator     -- kick_stbd         0.300  (flange)
jetson           -- kick_port_jetson  2.000  (die TIM)
kick_port_jetson -- kick_port_rest    3.000  (spreading)
kick_port_jetson -- kick_stbd         0.082  (second strap, or the heat pipe)
backstop         -- kick_port_rest    0.401  (2 x M4 and in-plane)
backstop         -- kick_stbd         0.401
kick_port_rest   -- plate             0.459  (2 x M4 and in-plane)
kick_stbd        -- plate             0.459
eps              -- plate             0.300
cover            -- plate             0.100
plate            -- facility          1.000  (on-facility) or tray (off-facility)
```

Against INPUTS section 4: lens to camera, cameras to mount, end fitting and strap to backstop,
motor as the only mechanical path, Jetson on the outer port face, second strap from the Jetson
footprint node to starboard, EPS on the plate, backstop to both kickplates: all present and
at the right nodes. No extra link. No backstop-to-plate link (none is GIVEN). The only open
point is the pad end (B3). The joint values 0.401 and 0.459 W/K reproduce by hand
(2 x 0.25 W/K in series with 2.02 and 5.57 W/K of plate).

Radiating surfaces by node: `kick_port_jetson`, the two cameras, the visible lens barrel, the
end fitting and the EPS have none; `camera_mount` carries 0.0478 m^2 (five faces of the
assembly box).

## 5. Hand calculation of case (a)

Loads: 50.0 W internal plus 31.25 W absorbed environment = 81.25 W. The environment is: Jetson
outer face 11.9 W (0.009 m^2 x 0.9 x 1414 x sin 75 deg = 11.1 W of sunlight alone), +z opening
8.2 W, port plate 6.7 W, backstop 1.6 W, +x opening 1.5 W, cover 0.9 W, starboard 0.5 W.
Rejected: 18.3 W to the facility, 63.0 W by radiation. One-node check: the model has
0.0794 m^2 of emittance x area to space and 0.0194 m^2 to the 30 C hardware; 63 W then needs
337 K (64 C). The radiating nodes are between 32 and 94 C. Consistent.

| Step | Heat (W) | G (W/K) | Hand dT (K) | Model dT (K) |
|---|---|---|---|---|
| Jetson to plate under it (36.9 load - 7.6 emitted) | 29.3 | 2.0 | 14.6 | 14.6 |
| Footprint to rest of port plate (29.3 - 2.0 strap) | 27.3 | 3.0 | 9.1 | 9.1 |
| Port plate to mounting plate | 10.1 | 0.459 | 22.0 | 22.0 |
| Port plate to backstop | 6.1 | 0.401 | 15.2 | 15.2 |
| Mounting plate to facility (30 C) | 18.3 | 1.0 | 18.3 | 18.3 |
| EPS to mounting plate | 5.0 | 0.3 | 16.7 | 16.7 |
| Motor stator to starboard (10.1 - 2.2 emitted) | 7.8 | 0.3 | 26.1 | 26.1 |
| Starboard to mounting plate | 3.3 | 0.459 | 7.1 | 7.1 |
| End fitting to backstop (strap) | 1.39 | 0.082 | 16.9 | 16.9 |
| Camera mount to end fitting | 0.31 | 0.3 | 1.0 | 1.0 |
| Camera to camera mount (bolts 3.83 W, C-mount 1.17 W) | 5.0 | 0.13 | 38.5 | 38.3 |
| Visible front element below barrel | 0.69 | 0.03 | 22.9 | 22.9 |

Emission checks by hand: Jetson face 0.82 x 0.009 m^2 x sigma x (367.2 K)^4 = 7.6 W; port
plate 0.87 x 0.021 x sigma x (343.4)^4 = 14.4 W; backstop 0.87 x 0.0165 x sigma x (328.2)^4 =
9.4 W; motor face (75 percent toward 30 C hardware) 2.2 W. All agree with the model.

Imaging assembly balance: 10.0 W cameras + 4.2 W absorbed through the openings = 14.2 W in;
out: 8.4 W by radiation through the openings, 4.5 W by radiation to the cavity walls, 1.4 W by
the strap, -0.1 W by the motor path (the stator is hotter and feeds heat in).

Camera temperature chain: 30.0 (facility) + 18.3 (mount) + 6.8 (plate to backstop level) +
16.9 (strap) + 1.0 + 38.3 = 111.3 C.

Decision on the 111 C:
- Real: the structure runs at 55 to 70 C and the camera mount at 62 to 73 C in every corner
  at beta +75 with continuous full power, because 81 W must leave through about 0.1 m^2. The
  visible camera limit of 45 C is exceeded by 20 K even in the cold corner. That part is a
  consequence of the inputs (and it gets 17 K worse without the facility sink, B1).
- Artifact: the last 38 K. It is one joint at an unsupported low value, the pad reading, and
  the missing camera radiating area (B3). The hot corner also takes every conductance at
  its low end at once; that is what a corner is, but it should be reported next to the
  nominal value (75.9 C) and not alone.
- Not the cause: the default finishes of the cavity and assembly (cavity or assembly in AZ-93
  changes the camera by -4 to +2 K). The Jetson face finish matters for the structure
  (-4.5 K at the cameras, -16.5 K at the Jetson with white Jetson and motor faces). A low-emittance assembly
  is far worse (chromate: 199 C), which confirms that radiation, not the strap, carries the
  camera heat.

## 6. Exterior radiation and environment loads

- Areas and normals: port 0.0210 m^2 (-y), Jetson face 0.0090 (-y), starboard 0.0251 (+y),
  motor face 0.0049 (+y), backstop 0.0165 (-x), cover 0.0094 (+x), exposed plate (+z). Correct;
  footprints counted once. Edge faces missing (S6).
- Blocked fraction: space link `e A (1 - b)`, hardware link `e A b`, flux scaled by `1 - b`
  (`tcs/boundaries.py:588-594`). The two links always sum to `e A`
  (`test_exterior_links_cover_whole_hemisphere`). With every view blocked by hardware at one
  temperature the whole payload settles at that temperature to 1e-6 K in both poses
  (`test_isothermal_surroundings_give_isothermal_payload`), so no link is missing or doubled.
- Earth: each face radiates to 3 K over its whole unblocked hemisphere and receives Earth
  infrared as a load (`e A OLR F`, F = 0.294 side, 0.891 nadir). This is the standard
  equivalent form. No double counting and no missing Earth view. Hand check of the port face
  at beta +75 agrees to 1e-6 (`test_port_face_load_hand_calc`).
- Openings: emission links and absorbed infrared fractions are reciprocal to 1e-9 m^2
  (`test_opening_exchange_reciprocity`).
- Open points: S4, S5, S6, N9.

## 7. Cavity radiation

- Enclosure: closed box 0.1875 x 0.125 x 0.150 m, leak fraction 0, rows sum to 1. Openings:
  +z (whole face, 0.0234 m^2, the aperture) and the part of +x above the cover (0.0094 m^2).
  INPUTS says the aperture is open and the cover is on the plate; it does not say that the
  rest of the ram side is open. Owner question.
- Assembly box: 0.12 x 0.10 x 0.07 m, centred, 12.5 mm from each kickplate, 15 mm below the
  opening plane when operating, 34 mm from the cover plane when stowed. Sensible for a 1 kg
  assembly; surface 0.0548 m^2 is at the upper end of the 0.03 to 0.06 m^2 of the conduction
  review. The hood (GIVEN part) has no geometry.
- Node mapping: port inner face to `kick_port_rest`, starboard, backstop, plate and cover to
  their nodes, five box faces to `camera_mount`, front face to the two lens nodes. Correct as
  intended; see B2 and B3 for the two problems.
- Entering flux: treated as diffuse from the opening surface. Correct for faces parallel to
  the opening (N10).
- Sunlight trapping: the claim is right. Effective solar absorptance of the +z opening
  (1 - escape): 0.78 with black cavity and assembly, 0.67 with an AZ-93 cavity and a black
  assembly, 0.39 with both in AZ-93 (flat AZ-93 is 0.15). Effective emittance of the opening is
  0.84 to 0.87 in all three. An all-white cavity therefore has an absorptance to emittance
  ratio of 0.45, not 0.16.
- Lens-front simplification: not acceptable as built (B2). The finish of a lens front is glass
  (emittance about 0.85 to 0.9 is fine; solar absorptance of the front element is low because
  light passes into the barrel), not the assembly finish; give it its own optical pair.
- Lens barrels: with the pads on the barrels they follow the end fitting within 1 K, and own
  radiating area is second order. With the pads on the cameras the barrel hangs on the C-mount
  (0.03 to 0.5 W/K), and its own radiation (about 0.03 W/K at 250 K for 0.0085 m^2) is as
  large as the low C-mount value. Since the lenses are the cold-critical items and the pad
  reading is open, give the barrels their own area (B3).

## 8. Boundaries

- On-facility baseline against the owner statements: 0 and 30 C, starboard blocked, port, ram
  and wake clear, nadir sees the Earth: implemented as stated. Not implemented as stated: the
  heat-sink guidance (B1). ASSUMED additions: 0.75 for "blocked", hardware at the mount
  temperature (S4).
- Facility heat flow: 1 W/K with 18 W is not an acceptable baseline. See B1 for the proposed
  baseline (isolated mount 0.05 W/K, flow reported and flagged, exposed plate area sized to
  close, 1 and 5 W/K as cases that need an Aegis allowance). The owner also expects the plate
  to "stabilize temperature through eclipse"; an isolated mount removes that, and the cold
  on-facility case then fails at the lenses when unpowered (-30 C). Both ends must be shown;
  this is the main strategy choice of the study and it needs an Aegis number.
- Off-facility tray: a two-sided flat plate normal to body z, payload-side area reduced by
  the payload plate, environment in the payload attitude. The decoupled tray reproduces the
  hand value of a two-sided plate (196.8 K edge-on at beta 0, `test_tray_plate_radiative_
  equilibrium`). The tray is not a warm bias: it warms the payload by 18 K at beta 75 and
  cools it by 23 K at beta 0. Coverage by the other carriers (up to 8 per tray) is not
  modelled, the side faces do not see the tray (S5), and area, finish, capacitance and
  conductance are guesses with no source. Use it as one bound next to the adiabatic mount.
- Attitude: fixed in LVLH, which is right for the arm and the worksite. 24 axis-aligned
  attitudes plus random ones are available.
- Neighbor and station blockage: independent fractions multiplied, one hardware temperature.
  Fine as a sweep. The -40 C default is a heat source in the cold case (S9).

## 9. Schedules

- Imaging is centred on orbit noon and clipped to the sunlit arc; the eclipse is centred on
  orbit midnight, consistent with the environment module. No camera or motor power in eclipse
  (`test_schedule_no_imaging_in_eclipse_and_average`).
- Jetson: 25 W imaging, 10 W idle in sunlight, 10 W in eclipse by default, 25 W heater mode by
  one field. The 5 to 7 W minimum and "off" are not named states (N8).
- EPS: 10 percent of input, 5.0 W at 45 W delivered (N7).
- Steps: two samples 2 s apart, probed outside the step; environment interpolated
  periodically. Orbit-average power at beta 0 with full operation: 34.880 W expected from
  `(1 - f) 50 + f 10 / 0.9` with f = 0.3888; model 34.880 W. `steady_loads_w` is the
  trapezoid average of the schedule by construction.
- A cyclic solve of that case converges in 4 orbits with a relative energy imbalance of 3e-4.

## 10. Reporting helpers

- `summarize`: min, max, time-weighted mean; margins are raw differences with the right sign
  (`test_summary_margins_are_raw_differences`). Uses the wrong Jetson limit (S2).
- `heat_flows`: conductor flows positive from node a to node b; `mount` positive from the
  plate into the facility (equals G times the temperature difference to 1e-6 W); the sum of
  `ext`, `open` and `mount` equals the total load on-facility. Gaps in N6.
- `energy_check`: steady imbalance 2e-9 W in case (a); cyclic 3e-4 relative.
- Limits table: correct for lenses, cameras and motor; Jetson see S2; guideline see N2.

## 11. The author's tests

Confirm the implementation against itself (they read back constants or compare two runs of
the same code): `test_camera_strap_nominal_and_override`, `test_corrected_conductor_bands`,
`test_heat_pipe_and_lens_switch`, most of `test_given_masses_powers_limits` (a transcription
check; it also freezes the wrong Jetson limit), `test_off_facility_adiabatic_and_tray`.

Real checks: owner radiating area, finish fields, enclosure closure, opening fractions,
steady and cyclic energy balance, mirror symmetry, face mapping at beta +75, schedule average,
heat pipe branches. `test_free_space_reference_band` and `test_camera_heat_split_against_
scoping` are loose bands (+/- 5 K; 2 to 4.9 W).

Important behavior with no test before this review: any hand-calculated temperature;
blocked-fraction links and flux scaling; equilibrium in isothermal surroundings; opening
reciprocity; the stowed lens view of the cover; lens-front area; imaging window placement and
the eclipse states; margin signs; the sign of the mount flow; the tray plate against a hand
value; heat flow into the facility against the guidance; attitude variants (XVV_NEG, YVV);
the research-alternative boundary values; the lens strap switch in any solve;
`self_consistent` of a steady result with a switch.

## 12. Questions only the payload owner (or Aegis) can answer

1. What do the gap pads touch: the lens barrels or the camera bodies? (26 K at the cameras.)
2. Camera mounting: bolt size and count, size of the contact face.
3. Real finish of the camera mount, hood, cameras and lens barrels (the rotating assembly),
   and of the cavity interior (inner kickplate faces, backstop, plate, cover).
4. Lens cover: size, position on the ram side, and what else closes the ram side. Is there
   hood geometry around the lens fronts?
5. What faces port on the Jetson (bare carrier board, a lid, a plate) and its finish.
6. Aegis: is any heat flow into (or out of) the mounting surface allowed, how many watts, and
   is a thermal isolator at the interface allowed or required? Bolt pattern of the interface.
7. Mounting plate size and thickness, and whether it is inside the 6.1 kg.
8. Backstop: which dimension spans between the kickplates (0.110 m does not reach across the
   0.125 m gap), and is the wake side fully closed?
9. Where the EPS sits on the mounting plate (inside the cavity or outside) and its size.
10. Motor: is the 10 W continuous whenever powered, or only while slewing; power when idle.
11. Strap: does 0.2 W/K include the end fittings; is the imaging end fitting the strap end
    block or a separate part bolted to it?
12. Lens front aperture diameters and barrel sizes (visible and SWIR).
13. Is "50 percent utilization" a fraction of the orbit or of the sunlit arc?
14. Temperature of the station structure that fills the starboard view, if Aegis can share
    any number.
15. Transfer tray: size, finish, how carriers are arranged and which payload faces are
    covered.

## 13. Gate state at the end of the review

While this review ran, another agent edited `tcs/finishes.py`, `tcs/network.py`,
`tcs/radiation.py`, `tcs/solve.py` and their tests (one of those edits left a transient
line-length error in `tcs/solve.py`, since fixed by its author). Case (a) was re-run after
those edits and is unchanged (cameras 111.3 C, 18.3 W into the facility).

Final run, repository root, with `tests/test_review_m2.py` included:
- pytest: 160 passed, 6 xfailed. All 6 xfails are the strict defect tests of this review
  (B1, B2, B3, S1, S2, S3).
- `ruff check thermal_multi_node_sim/tcs thermal_multi_node_sim/tests`: all checks passed.
- `mypy thermal_multi_node_sim/tcs`: no issues in 9 source files.
- `tests/test_review_m2.py` alone: 14 passed, 6 xfailed; `ruff format --check` clean.
