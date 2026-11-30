# Thermal Coating Study -- Organized Inputs

Single source of truth for every agent working on this study. Read this file first.

## 0. Rules for this folder

- This study is STANDALONE. It imports nothing from the rest of the repository.
- Everything else in the repository is OUTDATED for thermal purposes. Do not read it and do
  not use any value from it. The only valid inputs are this file and the files under
  `thermal_coating_study/`.
- SI units only. ASCII characters only. Temperatures are written in deg C unless marked K.
- Every number carries a status tag:
  - GIVEN      -- stated by the payload owner. Do not change without asking.
  - DERIVED    -- arithmetic from GIVEN values. Scoping level only.
  - VERIFIED   -- read from a source that was actually opened.
  - SNIPPET    -- from a search-result snippet; source not opened.
  - ASSUMED    -- placeholder that needs confirmation.
  - OPEN       -- not known yet.
- Research notes go under `thermal_coating_study/research/`, one file per topic.

## 1. Goal of the study

Choose the thermal coating for the two kickplates (the main radiating surfaces) and any
other passive thermal measures, using a multi-node thermal model. Candidate kickplate
coatings (GIVEN): AZ-93 white paint, silver Teflon tape, regular anodize.

Required analyses (GIVEN):
- Steady-state ("indefinite") hot case and cold case.
- Transient cases over the orbit for a range of solar beta angles.
- Visual outputs that support a decision on coating and other thermal measures.
- Fidelity: about 20 to 30 nodes is more than acceptable; fewer is allowed.

## 2. Mission phases

### 2.1 Off-facility phase (GIVEN unless tagged)
- Step 1, transfer: the station robotic arm moves the transfer tray holding the experiment
  from the JEM airlock to ELC-3. Up to 1 week.
- Step 2, worksite: the tray is attached to the ISS and acts as the work site while
  experiments are moved one by one to their facility locations. Up to 1 week.
- Total: up to 2 weeks.
- Fully unpowered.
- A battery of 4 Wh is available if a heater is wanted. The owner expects this to be too
  small. DERIVED: 4 Wh = 14.4 kJ = 12 mW average over 14 days, 24 mW over 7 days.
- Orientation of the experiment on the transfer tray: OPEN. NASA decides later; the owner
  has little control. The attitude must be bounded, not assumed.
- The owner expects more faces to view deep space than on-facility (4 faces instead of 2)
  and expects the transfer week to be worse than the worksite week (not certain).
- The imaging assembly is stowed. The lenses then look at an aluminum cover that is
  attached to the mounting plate. The cover reduces radiative loss from the lenses.

### 2.2 On-facility phase (GIVEN unless tagged)
- Facility: TAMU-SPIRIT (Aegis Aerospace) on ELC-3. The payload interface plate (mounting
  plate) is bolted to the pallet carrier surface.
- Duration: 6 months.
- Powered. Total about 50 W when fully operating (breakdown in section 5).
- Duty cycle: the fraction of time the instrument runs at full power. The 50 percent
  figure is representative only. Duty cycle is a DESIGN PARAMETER of the study; results
  must show performance against duty cycle, not at one value.
- Imaging does not run in eclipse. The Jetson is on the whole time. Assume the Jetson can
  be made to dissipate 25 W in eclipse if that helps (it can act as a heater).
- The aperture is open. The lenses see the Earth the whole time on-facility.
- Mounting surface temperature: 0 to 30 C, an Aegis estimate believed to come from a
  sensor on an earlier, similar mission. Aegis cannot share its thermal model (CUI).
- The owner was told NOT to sink extra heat into the facility surface. The plate is still
  expected to stabilize temperature through eclipse. Its controlled temperature is OPEN;
  the owner assumes it is designed around the ISS average temperature.

### 2.3 Provider guideline (GIVEN)
- Aegis design guideline: -46 C to +55 C. Most earlier experiments stayed inside it.

## 3. Orientation and geometry

### 3.1 Directions on-facility (GIVEN unless tagged)
- Mounting plate normal: nadir. The payload hangs on the Earth-facing (nadir) side of the
  carrier. The mounting plate, the pallet carrier and the rest of the TAMU-SPIRIT facility
  block the zenith direction.
- Stowed lens direction: ram.
- Kickplates face port and starboard.
- Port kickplate: carries the Jetson (right side in the CAD images).
- Starboard kickplate: carries the motor in a cut-out (left side in the CAD images).
- The owner believes ISS structure blocks the starboard view of deep space. Only port,
  ram, and wake (stern) see deep space in a meaningful way on-facility.
- Backstop direction: wake.
- The Jetson is on the OUTER face of the port kickplate. The die sits directly on that
  outer face, so the underside of the Jetson faces port.

### 3.2 Dimensions (GIVEN, estimates)
- Payload envelope: 0.200 m x 0.150 m x 0.150 m (length, width, height).
- Total payload mass: 6.1 kg.
- Kickplates: 0.200 m x 0.150 m x 0.0125 m each, two plates.
- Backstop: spans the gap between the kickplates, so 0.125 m x 0.150 m x 0.0125 m
  (0.150 m less two plate thicknesses). This SUPERSEDES the earlier 0.110 m width.
- Area blocked on the starboard kickplate by the motor: 0.070 m x 0.070 m.
- Area blocked on the port kickplate by the Jetson: 0.100 m x 0.090 m.
- Mounting plate size and thickness: OPEN. (SNIPPET: a MISSE pallet carrier plate is about
  0.45 m x 0.24 m with up to 0.254 m hardware height and about 20 kg.)
- Mounting plate exposed area is a DESIGN VARIABLE. The goal is to MINIMIZE the exposed
  mounting plate surface, to limit the volume the payload takes on the carrier. Fallback
  if the design does not close: use the entire carrier space for cooling, which displaces
  another experiment. The study must show how much plate area is needed.
- Lens cover: aluminum, about 0.050 m high x 0.100 m long x 0.00625 m thick. It fully
  blocks the lenses when they are stowed. Its finish is free (a design parameter).

### 3.3 Radiating area (GIVEN definition, DERIVED value)
- Owner definition: two kickplates plus backstop minus the two blocked areas.
- DERIVED: 2 x 0.0300 + 0.01875 - 0.0049 - 0.0090 = 0.06485 m^2 with the 0.125 m
  backstop. (Earlier scoping notes used 0.0626 m^2 from the superseded 0.110 m width.)
- The inner sides of the structure are partly exposed and also radiate. A closed-box
  treatment misses this. The model must include the inner faces and the open cavity.

### 3.4 Materials (GIVEN)
- Kickplates, backstop, camera mount, mounting plate, hood: aluminum 6061-T6.
- Thermal end fittings: copper.
- Fasteners: steel bolts.

## 4. Heat paths (GIVEN unless tagged)

Imaging assembly (rotates; moved by the motor):
- Each lens is attached to its camera.
- Both cameras are bolted with steel bolts to the aluminum camera mount (about 0.2 kg).
- The top of the camera mount is open. A thermal gap pad sits on the TOP FACE OF EACH
  CAMERA BODY and is compressed by a copper thermal end fitting (about 0.1 kg) with steel
  bolts. The pads do NOT touch the lens barrels.
- Gap pad material: TIM-GAP-HTC-16. Pad areas: 0.050 m x 0.030 m (visible side) and
  0.025 m x 0.030 m (SWIR side). Thickness follows from the rated compression: OPEN.
- From that end fitting a flexible copper strap runs about 0.125 m to a second end fitting
  on the backstop. Rated conductance about 0.2 W/K at 300 K. The owner believes this is the
  overall value between the end fittings. The strap is pure copper from the Technology
  Applications Inc. (TAI) CuTS copper thermal strap catalog.
- The only mechanical connection of the imaging assembly to the structure is through the
  motor. The heat path does not change with pointing angle.

Structure:
- The backstop is attached to both kickplates.
- The motor sits in a cut-out of the starboard kickplate.
- The Jetson is on the face of the port kickplate; the die is in contact with the plate.
  The top of the board (die side) faces starboard into the port plate; the underside of
  the board faces port, outward. The board is a PCB that will be conformally coated; the
  coating is not selected, so the finish of that outward face is a parameter.
- The motor draws no power while holding position.
- The finish of the cavity interior is a design parameter.
- A second flexible copper strap links the area around the Jetson die to the starboard
  kickplate. Rated about 0.2 W/K at 300 K (ASSUMED the same rating applies to each strap).
- The EPS (power conversion) is mounted on the mounting plate.
- Kickplate and backstop joints: M3 or M4 steel bolts, at least two per joint. All bolted
  joints are filled with thread-locking compound (Loctite).

## 5. Components

### 5.1 Mass (GIVEN)
| Item | Mass (kg) |
|---|---|
| Whole payload | 6.1 |
| Imaging assembly total | about 1.0 |
| Visible camera | 0.065 |
| SWIR camera | 0.035 |
| Visible lens | 0.260 |
| SWIR lens | 0.109 |
| Camera mount | about 0.200 |
| Thermal end fitting | about 0.100 |
| Jetson | 0.400 |
| Motor | 0.489 |

### 5.2 Power when fully operating (GIVEN)
| Item | Power (W) | Location |
|---|---|---|
| Jetson | 25 tracking, about 10 other tasks, 5 to 7 minimum | port kickplate |
| Visible camera | 5 | imaging assembly |
| SWIR camera | 5 | imaging assembly |
| Motor | 10 | starboard kickplate |
| EPS losses | 5 | mounting plate |
| Total | 50 | |

Jetson on/off switching and its power level are design parameters. The SWIR camera has no
thermoelectric cooler as far as the owner knows; its model is OPEN.

### 5.3 Temperature limits (GIVEN)
| Item | Cold survival (C) | Minimum turn-on (C) | Hot operating (C) |
|---|---|---|---|
| Visible lens | -20 (cracks) | -20 | 60 |
| SWIR lens | -20 (cracks) | -20 | 60 |
| Visible camera | -25 | -5 | 45 |
| SWIR camera | -50 (not at risk) | -20 | 85 |
| Motor | -30 | -20 | 70 |
| Jetson | not at risk for now | -20 | 90 at die, about 80 at the cooled surface |

- All cold limits are survival limits. Cold operating limits do not matter because the
  payload does not image in eclipse.
- The -20 C lens limit is the datasheet value. The lenses will be cold-tested later to
  find a real survival temperature, so the study must report lens temperature as a value
  that a different limit can be compared with, not only pass or fail at -20 C.
- Die heat-flux density near the Jetson die is a known separate problem. Out of scope now.
- Margin on model predictions: NONE. Report the raw calculation against the limits.

## 6. Design levers and constraints (GIVEN)

- Stationary components: any PASSIVE measure is allowed.
- Rotating components (imaging assembly): coatings only.
- Avoid multilayer insulation. NASA is moving away from it.
- Coating per face may differ.
- Heat pipes are of interest to the owner on stationary parts. Aegis raised safety
  concerns about them; the safety case must be researched before they are carried.
- Operational levers: utilization (duty cycle), Jetson power level and on/off schedule,
  Jetson as an eclipse heater on-facility, the 4 Wh heater battery off-facility.

## 7. Scoping checks (DERIVED, to be verified by the model)

- Lumped heat capacity: 6.1 kg x about 900 J/kg/K = about 5.5 kJ/K (ASSUMED mostly
  aluminum).
- Radiating 50 W from 0.0626 m^2 at emittance 0.9 to deep space with zero environmental
  load needs about 354 K (81 C). Radiating 25 W needs about 297 K (24 C). The external
  kickplate and backstop area alone is marginal for 50 W continuous; inner faces, the
  mounting plate, and utilization matter.
- 10 W of camera heat through one 0.2 W/K strap gives a 50 K rise above the backstop if
  the strap is the only path. The motor path in parallel is OPEN.
- With zero internal power the equilibrium temperature depends on the ratio of solar
  absorptance to infrared emittance and on the environment. All three candidate coatings
  have low ratios and run cold. Rough estimate: about -60 C for AZ-93 or silver Teflon and
  -25 to -55 C for anodize in eclipse-heavy orbits. The off-facility cold case is unlikely
  to close with kickplate coating alone.
- The copper strap ties the lenses (the most cold-sensitive parts) to the radiators. This
  helps on-facility and hurts off-facility.

## 8. Research results so far (first pass, low-cost agents)

Most NASA and vendor PDFs could not be opened in the first pass. Treat SNIPPET values as
leads, not as inputs.

### 8.1 Orbit and environment
- Inclination 51.6 deg, altitude about 400 to 420 km, period about 92.8 min (DERIVED).
- Beta angle range: -75 to +75 deg (SNIPPET).
- Eclipse fraction, cylindrical shadow (DERIVED):
  f = arccos( sqrt(h (h + 2 R)) / ((R + h) cos(beta)) ) / pi, f = 0 if the argument > 1.
  About 0.39 at beta = 0 and h = 420 km.
- Fully sunlit above beta = arcsin(R / (R + h)), about 70 deg at 420 km (DERIVED).
- Solar constant: hot 1414 to 1422 W/m^2, cold 1315 to 1322 W/m^2 (SNIPPET).
- Albedo: 0.25 cold, 0.30 nominal, 0.35 hot (SNIPPET).
- Earth infrared: nominal about 241 W/m^2; hot and cold design values OPEN.
- Attitudes: +XVV baseline; YVV may be flown at high beta (VERIFIED from ISS handbook
  pages). Face mapping for -XVV and YVV: OPEN.
- WARNING: the first-pass claim that ram, wake and zenith faces see no albedo is WRONG for
  side-facing plates. Side faces see the Earth. View factors must be derived.

### 8.2 Facility
- MISSE-type carriers: ram, wake, zenith, nadir faces; up to 50 W at 28 VDC (VERIFIED from
  the ISS National Lab page).
- TAMU-SPIRIT: Aegis facility for Texas A&M experiments, based on the MISSE-FF design, on
  ELC-3 (press releases; facility confirmed by owner).
- MISSE-16 flight temperatures: about -34 C (wake) to +45 C (zenith) over about six months
  (SNIPPET, paper NTRS 20230014023 not opened).
- Mount thermal interface, transfer environment, origin of -46/+55 C: OPEN.

### 8.3 Coatings (solar absorptance / infrared emittance)
| Surface | Absorptance | Emittance | Status |
|---|---|---|---|
| AZ-93, new | 0.15 +/- 0.02 | 0.91 +/- 0.02 | SNIPPET |
| Z-93 after LEO exposure | 0.14 to 0.15 clean; 0.16 to 0.23 contaminated | OPEN | SNIPPET |
| Silver Teflon, new | about 0.085; vendor < 0.10 | 0.75 to 0.85, rises with thickness | VERIFIED abstract and vendor listing |
| Anodize (clear, chromic, black) | OPEN | OPEN | no numbers found |
| Aeroglaze Z306 black | > 0.95 | 0.90 | VERIFIED vendor page |
| Alodine on aluminum | OPEN | < 0.10 | SNIPPET |

### 8.4 Materials and joints
- Conductivity near 300 K: Al 6061-T6 167 W/m/K; OFHC copper 390 to 401 W/m/K; 304
  stainless about 14.4 W/m/K (VERIFIED from engineering tables).
- Specific heat: Al 6061 896 J/kg/K; copper 385 J/kg/K (VERIFIED).
- Bolted-joint conductance per bolt, strap end-fitting losses, standard margin values:
  OPEN.
- Radiation exchange: Gebhart-factor formulation for diffuse gray enclosures (VERIFIED).
- No open-source thermal package was found worth depending on. Plan: numpy and scipy only.

### 8.5 Components (typical commercial values, not this hardware)
- Small visible machine-vision camera: operating 0 to 50 C, storage -30 to 60 C (VERIFIED
  datasheets for one product family).
- Uncooled SWIR camera: about 6 W; cooled units 10 W or more with a 55 C case limit
  (SNIPPET).
- C-mount lens storage limits as tight as -10 to 60 C for one vendor (VERIFIED).
- Jetson Orin Nano thermal design guide values: OPEN.

## 8A. Checked findings (second pass; these SUPERSEDE section 8 where they differ)

Each line is the value after an independent review. Details and sources are in
`research/` and `research/reviews/`. Where research disagrees with a GIVEN statement, the
GIVEN statement is the baseline and the research value is a sensitivity case.

Scope of that rule (GIVEN): the owner's statements are the baseline for the ON-FACILITY
phase only (mounting surface 0 to 30 C, starboard blocked, port, ram and wake clear). For
the OFF-FACILITY phase there is no owner baseline: the study must derive reasonable
thermal boundary conditions itself and state them.

### 8A.1 Finishes (absorptance a / emittance e; start of life, then after 6 months)
| Finish | a | e | Notes |
|---|---|---|---|
| AZ-93 | 0.15 -> 0.16, high 0.18 | 0.91, low case 0.87 | contamination is the main risk |
| Silver Teflon 10 mil | 0.09 -> up to 0.11 | 0.85, low case 0.80 | adhesive rated to about -40 C |
| Silver Teflon 5 mil | 0.08 -> up to 0.10 | 0.78, low case 0.74 | largely specular |
| Clear sulfuric anodize | 0.27 to 0.70, darkens +0.01 to +0.06 early | 0.67 to 0.88 | must be specified; carry as a range |
| Black anodize on 6061 | 0.70 nominal, 0.70 to 0.90 | 0.82 to 0.89 | |
| Polished aluminum | 0.14 | 0.03 | |
| Chromate conversion coat | 0.24 to 0.50 | 0.04 to 0.14 | |
| Vapor-deposited aluminum tape | 0.08 to 0.20 | 0.02 to 0.04 | |
| Electroless nickel | 0.39 to 0.42 | 0.07 to 0.09 | |
| Bare copper | 0.30 to 0.32, tarnished 0.55 | 0.02 to 0.04 | |
- Emittances in the references are normal or untyped, not hemispherical.
- An ELC requirement limits specular reflectivity to 10 percent for surfaces that view the
  ISS (wording VERIFIED; whether it flows down to this payload is OPEN).

### 8A.2 Environment (h = 410 km)
- Earth view factor: 0.891 nadir-facing, 0.294 side-facing, 0 zenith-facing (VERIFIED by
  two independent derivations).
- Eclipse: 36.1 / 34.5 / 24.4 / 0 min at beta 0 / 30 / 60 / 75 deg. Full sun above about
  70 deg; do not use beta = 70 as a test point.
- Positive beta: the PORT face is sunlit all orbit in +XVV; starboard is shaded.
- Solar constant 1414 / 1367 / 1322 W/m^2 (hot / nominal / cold). Albedo and Earth infrared
  pairs from NASA/TM-2001-211221 are tabulated in `research/orbital_heating.md`; a few
  digits await a clean copy (effect about 1 K).
- Albedo on side faces must be integrated over the visible Earth. The sub-satellite
  shortcut is wrong by up to 66 percent at high beta.
- +XVV is flown about 95 percent of the time. Check -XVV and YVV as variants.
- Unpowered free-space reference temperature: -78 to -100 C for white or silver finishes;
  -90 to -103 C for any finish with no direct Sun. Real hardware is probably 10 to 40 K
  warmer (tray conduction, station infrared), but this is not a bound.

### 8A.3 Conduction
- Camera strap end to end with bolted ends: 0.08 / 0.13 / 0.18 W/K if the 0.2 W/K rating
  excludes the end joints.
- Radiation from the imaging assembly to the cavity (0.02 to 0.33 W/K) is comparable to
  the strap and must be modeled.
- Motor path, rotor to stator: 0.01 / 0.02 / 0.15 W/K.
- Lens to camera: 0.03 / 0.15 / 0.5 W/K. Visible lens front element 2.5 to 8 K below the
  barrel.
- Plates are near-isothermal (fin efficiency 0.98). One node per plate plus spreading
  resistors; two nodes for the port plate.
- Total heat capacity about 4.8 kJ/K. Imaging assembly time constant 24 to 90 min.
- The Jetson strap carries 7 to 10 percent of the Jetson heat.
- Bolt, bearing and thread conductances are ASSUMED handbook-style ranges. Sweep them.

### 8A.4 Facility
- ELC-3 is on the zenith side of truss segment P3, next to the port solar array joint.
- ELC requirement: a payload "must not use the ELC as a heat sink" (VERIFIED wording;
  applies at facility level, flow-down to this payload is OPEN). Model the mounting plate
  as a payload node with a swept conductance to a facility node, and report the heat flow
  into the facility.
- Facility node temperature for sensitivity: -20 / +15 / +45 C. Baseline is the GIVEN
  0 to 30 C.
- The on-facility cold extreme is the sun-blocked high-beta case.
- Past transfer trays were outside about 2.5 to 7 days.
- Station blockage fractions per face are guesses; treat as a sweep.

### 8A.5 Heat pipes
- Only copper-water is worth carrying. Water: about 101 kPa at 100 C, 232 kPa at 125 C.
  Sealed-container class limits: 304 kPa maximum design pressure, 152 kPa before proof or
  burst evidence is needed; pressure vessel above 690 kPa or 19,307 J (VERIFIED).
- Frozen (below about 2 C at the cold end) a pipe conducts through its wall only: 0.01 /
  0.016 / 0.03 W/K. Model as on above about 2 C with a power limit.
- On conductance depends on the end joints: 0.6 / 1.4 / 5 W/K with embedded ends, 0.14 /
  0.37 / 1.3 W/K with bolted ends.
- A white radiator fed only by frozen pipes can latch off.
- Open risks: freeze rupture, maximum design pressure at the hottest unpowered case,
  survival below -60 C, about 2800 powered freeze-thaw cycles in 180 days.

## 9. Open items

For research agents:
1. Per-face environmental heat flux against beta angle and orbit position; hot and cold
   environment parameter sets; bounding approach for the unknown transfer attitude.
2. Verified coating properties at start and after 6 months; passive alternatives to
   multilayer insulation; passive variable-conductance options.
3. Conductance of every joint and link, including the motor path to the imaging assembly,
   TIM-GAP-HTC-16 properties, and the Jetson interface.
4. ELC-3 surroundings (view blockage, effective sink temperatures per direction), the
   transfer and worksite environment, and any published flight temperature data.

For the payload owner:
- Mounting plate size and thickness.
- Which ELC-3 site TAMU-SPIRIT uses, and where on the facility the payload sits.
- Exact TAI CuTS strap model, to confirm the 0.2 W/K rating and what it includes.

## 10. Research notes index

- `research/orbital_heating.md` -- per-face environmental heat load against beta.
- `research/conduction_network.md` -- conductances, capacitances, proposed node list.
- `research/facility_boundary.md` -- ELC-3 surroundings, facility interface, transfer.
- `research/coatings_and_passive_options.md` -- finishes and passive options.
- `research/heat_pipes.md` -- heat pipe options and safety.
- `research/reviews/` -- independent checks of the notes above. Read the review before
  trusting a number from the matching notes file.
