# Thermal Multi-Node Simulation -- Organized Inputs

Single source of truth for every agent working on this study. Read this file first.

## 0. Rules for this folder

- This study is STANDALONE. It imports nothing from the rest of the repository.
- Everything else in the repository is OUTDATED for thermal purposes. Do not read it and do
  not use any value from it. The only valid inputs are this file and the files under
  `thermal_multi_node_sim/`.
- SI units only. ASCII characters only. Temperatures are written in deg C unless marked K.
- Every number carries a status tag:
  - GIVEN      -- stated by the payload owner. Do not change without asking.
  - DERIVED    -- arithmetic from GIVEN values. Scoping level only.
  - VERIFIED   -- read from a source that was actually opened.
  - SNIPPET    -- from a search-result snippet; source not opened.
  - ASSUMED    -- placeholder that needs confirmation.
  - OPEN       -- not known yet.
- Research notes go under `thermal_multi_node_sim/research/`, one file per topic.

## 1. Goal of the study

Choose the thermal coating for the two kickplates (the main radiating surfaces) and any
other passive thermal measures, using a multi-node thermal model. Candidate kickplate
coatings (GIVEN): AZ-93 white paint, silver Teflon tape, regular anodize.
SUPERSEDED by the next lines.

- Candidate coatings (GIVEN 2026-11-30, first update): AZ-93 white paint, silver Teflon
  tape 10 mil (254 um) and silver Teflon tape 5 mil (127 um) only. Anodize is no longer a
  candidate. SUPERSEDED by the next line (AZW/LA-II added).
- Candidate coatings (GIVEN 2026-11-30, second update): four coatings: AZ-93 white paint,
  AZW/LA-II white paint, silver Teflon tape 5 mil (127 um) and silver Teflon tape 10 mil
  (254 um). Values in section 8A.1 table A. The limitations of silver Teflon (specular
  reflectivity, adhesive cold rating, 10 mil flammability thickness) are noted beside it in
  8A.1; they do not exclude it.
- Coverage (GIVEN 2026-11-30): one coating covers every exposed surface of the payload,
  except the lens fronts, the Jetson, the camera bodies, the thermal straps and the motor
  face, which keep fixed finishes (section 8A.1). The study compares the four candidate
  coatings on that basis, not a coating per face. The candidate and coverage lines above
  are SUPERSEDED by the next line.
- Thermal simulation redesign (GIVEN 2026-12-01): the tool is no longer a
  coating trade. It is a thermal simulation for design work. The goal of a design change is
  that the largest and the smallest temperature of every node stay inside the limits of
  that node. Silver Teflon tape 10 mil (254 um) is the finish of the 28 surfaces that took
  the coating, the faces of the inner cavity included (finish `silver_teflon_10mil` in
  `graphs/baseline.json`). AZ-93, AZW/LA-II and silver Teflon 5 mil are not used by the
  tool; their values stay in section 8A.1 as reference. A backup finish is changed by
  hand in a graph file. Specification: `design/thermal_sim_redesign_spec.md`.

Required analyses (GIVEN):
- Steady-state ("indefinite") hot case and cold case.
- Transient cases over the orbit for a range of solar beta angles.
- Visual outputs that support a decision on coating and other thermal measures.
- Fidelity: about 20 to 30 nodes is more than acceptable; fewer is allowed.

How the tool covers these analyses since the redesign (2026-12-02): the steady hot and cold
cases are the bound cases (`bound_hot`, `bound_cold`), which are checks of the analysis,
not design criteria; the orbit cases (`orbit`) give the repeating orbit at one beta angle
each; a `transient` case runs from a start state. A case file (`cases/<name>.json`) lists
the cases. The designer reads `margins.csv` of a run. See `README.md`.

## 2. Mission phases

- Environments (GIVEN 2026-11-30): the model has three separate environments, each solved
  on its own: on-facility (section 2.2), transfer (step 1 of 2.1) and worksite (step 2 of
  2.1).
- Coating life per environment (GIVEN 2026-11-30, first update): beginning-of-life coating
  values for the off-facility environments (transfer and worksite); end-of-life (6 months)
  values for the on-facility environment (section 8A.1). SUPERSEDED by the next line.
- Coating life (GIVEN 2026-11-30, second update): the beginning-of-life (BOL) and the
  6-month end-of-life (EOL) absorptance of every coating are both inputs. Which one a run
  uses is chosen when the run is started, for any of the three environments (section 8A.1).
  SUPERSEDED by the next line.
- Life (GIVEN 2026-12-01, thermal simulation redesign): the life (`bol` or `eol`) is
  a field of each `orbit` and `transient` case of a case file, not a choice made when a run
  is started. A hot bound case searches both lives; a cold bound case does not depend on
  the life.

### 2.1 Off-facility phase (GIVEN unless tagged)
- Step 1, transfer: the station robotic arm moves the transfer tray holding the experiment
  from the JEM airlock to ELC-3. Up to 1 week.
- Step 2, worksite: the tray is attached to the ISS and acts as the work site while
  experiments are moved one by one to their facility locations. Up to 1 week.
- Total: up to 2 weeks.
- Fully unpowered.
- A battery of 4 Wh is available if a heater is wanted. The owner expects this to be too
  small. DERIVED: 4 Wh = 14.4 kJ = 12 mW average over 14 days, 24 mW over 7 days
  (arithmetic re-checked 2026-11-30: 11.9 and 23.8 mW).
- Orientation of the experiment on the transfer tray: OPEN. NASA decides later; the owner
  has little control. The attitude must be bounded, not assumed.
- The owner expects more faces to view deep space than on-facility (4 faces instead of 2)
  and expects the transfer week to be worse than the worksite week (not certain).
- The imaging assembly is stowed. The lenses then look at an aluminum cover that is
  attached to the mounting plate. The cover reduces radiative loss from the lenses.

### 2.2 On-facility phase (GIVEN unless tagged)
- Facility: TAMU-SPIRIT (Aegis Aerospace) on ELC-3. The payload interface plate (mounting
  plate) is bolted to the pallet carrier surface. Site and slot (GIVEN 2026-12-01, Aegis):
  ELC-3 Site 3; the PC sits in nadir slot N3 (section 2.4, answers 5 and 6).
- Duration: 6 months.
- Powered. Total about 50 W when fully operating (breakdown in section 5).
- The payload does not share the 60 W of its Pallet Carrier with any other experiment
  (GIVEN 2026-11-30). The 60 W carrier limit (section 5.2) is therefore the payload's own.
- Design case, power removal (GIVEN 2026-11-30): facility power to the payload can be
  removed at any time and for any duration. The design must tolerate this at any point of
  the on-facility phase: the unpowered payload must stay within its survival limits, and
  each item must be at or above its operating cold limit (section 5.3) before it is
  switched on again. This agrees with the guide text "Power may be removed from the
  experiment at any time without warning" (QRG 2.2.1, section 5.2).
- Duty cycle: the fraction of time the instrument runs at full power. The 50 percent
  figure is representative only. Duty cycle is a DESIGN PARAMETER of the study; results
  must show performance against duty cycle, not at one value.
- Imaging does not run in eclipse. The Jetson is on the whole time. Assume the Jetson can
  be made to dissipate 25 W in eclipse if that helps (it can act as a heater).
- The aperture is open. The lenses see the Earth the whole time on-facility.
- Mounting surface temperature: 0 to 30 C, an Aegis estimate believed to come from a
  sensor on an earlier, similar mission. Aegis cannot share its thermal model (CUI).
  NOT USED (GIVEN 2026-11-30): the owner does not consider the 0 to 30 C estimate reliable
  and sets it aside for now. Kept here for history.
- Carrier (mounting surface) temperature used by the model's environment file: +45 C hot,
  -35 C cold (ASSUMED 2026-11-30), from the measured MISSE-16 carrier extremes -34.3 C to
  +44.8 C (VERIFIED, section 8.2; a different facility, MISSE-FF on ELC-2). It stays
  ASSUMED until Aegis supplies a design range. SUPERSEDED (GIVEN 2026-12-01): Aegis cannot
  supply a carrier temperature (section 2.4, answer 4). The +45 C hot / -35 C cold stays
  ASSUMED and no longer waits for Aegis. The -46 to +50 C of answer 4 is not a boundary
  temperature (section 2.4, owner decisions).
- The owner was told NOT to sink extra heat into the facility surface. The plate is still
  expected to stabilize temperature through eclipse. Its controlled temperature is OPEN;
  the owner assumes it is designed around the ISS average temperature.
  ANSWERED 2026-12-01 (GIVEN 2026-12-01, Aegis; section 2.4, answer 1): the rule is a
  generic rule that protects the PC electronics under the deck. The DRRM conducts little
  heat to the facility, so the PC rejects its own heat. Aegis gives no limit in watts; "a
  few Watts" has not been a problem. Aegis cannot supply the PC temperature (answer 4).
  Mount decision (GIVEN 2026-12-01): the payload supplies its own isolators at the PC
  interface; the PC stays a fixed-temperature boundary node (section 2.4).

### 2.3 Provider guideline (GIVEN)
- Aegis design guideline: -46 C to +55 C. Most earlier experiments stayed inside it.
- VERIFIED (TAMU-SPIRIT Quick Reference Guide, Fall 2026, August 2026, section 2.1.7,
  https://engineering.tamu.edu/_files/_documents/_content-documents/TAMU-SPIRIT-Quick-Reference-Guide-2026-A11y1.pdf):
  "All experiments must be capable of withstanding temperatures of -50 F (-46 C) to 130 F
  (55 C) unpowered." The guide also states that "Industrial Grade" components with
  operating ranges of -40 to 85 C have historically been sufficient for both operating and
  survival temperatures. In the guide the range is a requirement on unpowered hardware, not
  only a guideline (see section 11, questions for the owner). SUPERSEDED (GIVEN
  2026-11-30): the -46 C to +55 C range is a design recommendation from Aegis, not a hard
  requirement on this payload, whatever the guide wording. The owner is working with Aegis
  on it.
- 2026-12-01: Aegis answer 4 (section 2.4) quotes -46 to +50 C as its usual means of
  compliance ("passively withstand"); the guide prints 55 C [130 F] (VERIFIED, above). Both
  are recorded. The owner states (GIVEN 2026-12-01) that these temperatures are for the
  design of the experiment, not the actual temperatures on the PC, and that -46 C and
  +50 C cannot simply be the design limits of the payload; this study predicts the actual
  temperatures. `study.json` keeps -46 / +55 C (the published value) as the grey guideline
  band. Whether Aegis means +50 C or +55 C is still open (section 9).

### 2.4 Answers from Aegis (GIVEN 2026-12-01)

The payload owner relayed seven answers from Aegis Aerospace on 2026-12-01. The answers are
quoted exactly; each is tagged "GIVEN 2026-12-01, Aegis". Research of the same day is in
`research/pc_mount_and_deck.md` and `research/site3_geometry.md`.

1. Q: You mentioned that we should not sink heat into the PC. Is there a maximum tolerance
   wattage?
   A: "No, it's a generic rule we have to protect the PC electronics under deck. The DRRM
   mechanism does not allow that much heat conductance to the Facility, so all the PC
   electronics have to be bonded to the chassis for their own heat rejection. For payloads
   only generating a few Watts it has not been a problem. But for larger heat rejection, it
   is not a resource we can guarantee at any time, and thus we levy the requirement for
   experiments to have their own thermal management."
   Effect on the study:
   - Aegis gives no limit in watts; "a few Watts" is the only scale. The tool reports the
     heat through the mount (q_mount); it applies no limit.
   - The heat-sink rule is levied on experiments: the payload rejects its own heat.
   - "DRRM" is not explained in the public guide (QRG Fall 2026: the string does not occur;
     Figs. 11 and 12 show only an unlabelled fixture under one end of the PC).
2. Q: Conductance of the standard bolts of the PC interface; any thermal insulator washers
   between the PC surface and our mounting plate?
   A: "The Bolts are A286 steel into 18-8 helicoils. The threaded holes have been alodined.
   No insulation is installed."
   Effect on the study:
   - The earlier `mount` value 0.05 W/K rested on isolating washers on the carrier; Aegis
     installs none. Any isolator is payload hardware (owner decision below).
   - Bare #8-32 joint on the anodized deck (DERIVED): 0.21 W/K per bolt (0.057 to 0.51),
     0.84 W/K with 4 bolts (0.23 to 2.0), 1.9 W/K with 9 bolts (0.51 to 4.6).
   - With G10 washers (DERIVED): 0.017 W/K per bolt (0.007 to 0.031), 0.07 W/K with 4 bolts,
     0.10 W/K with 6. Model `mount` 0.10 W/K (ASSUMED), bracket 0.03 to 0.20 W/K.
3. Q: Exact material, finish and thickness of the PC surface?
   A: "Deck is 6061-T651 Aluminum. It is Alodined with chemical conversion coating per
   MIS-DTL-5541, Class 3. After Alodine, holes are plugged and remaining surfaces are
   anodized per MIS-A-8625, Type II, Class1 (clear)."
   Effect on the study:
   - "MIS-" is read as MIL-DTL-5541 and MIL-A-8625 (VERIFIED in the specification texts:
     Type II is sulfuric acid anodize, Class 1 is non-dyed). The thickness was not answered.
   - The exposed deck is clear sulfuric anodize, not a conversion coat: `finishes.pc_plate`
     a 0.45 (0.35 to 0.55), eH 0.79 (0.62 to 0.85), DERIVED (was 0.40 / 0.10).
   - 6061-T651 conductivity is taken equal to 6061-T6, 167 W/m/K (ASSUMED, section 8.4).
4. Q: How should the ISS, PC, transfer tray and worksite be thermally approximated (fixed
   temperature nodes with blocked views; which temperatures; or a flux boundary)?
   A: "I'm not sure I have a good answer here without the ISS thermal model, which
   unfortunately I am unable to share. We usually comply by having payloads be able to
   passively withstand -46 to +50 C."
   Effect on the study:
   - Aegis cannot supply a carrier temperature. The `facility` node stays ASSUMED +45 C hot
     / -35 C cold (MISSE-16 extremes); `neighbours` and `station` are unchanged.
   - -46 / +50 C is not a boundary temperature (owner decision below). The guide prints
     55 C; `study.json` keeps -46 / +55 C as the guideline band (section 2.3).
5. Q: Which nadir slot of the 3 would our PC occupy?
   A: "You can probably have your pick as most others have not sought that location. I
   imagine N3 would probably be best for Earth viewing."
   Effect on the study:
   - N3 is adopted. The guide has no slot names (no N1, N2, N3). Which physical end of the
     nadir face N3 is: not found; the model ASSUMES the ram end. Site 3 is at the ram end of
     the ELC deck, so a ram-end slot sees less deck; this fits "best for Earth viewing",
     but it is a guess.
   - What slots N1 and N2 hold is not known; `neighbours` stays ASSUMED +35 / -10 C.
6. Q: Which ELC-3 site, and the rough facility dimensions?
   A: "ELC-3 Site 3. Facility dimensions are roughly 46" L x 34" W x 38" H."
   Effect on the study:
   - Facility 1.168 m x 0.864 m x 0.965 m [46 x 34 x 38 in]. 0.965 m lies along y, away
     from the ELC (DERIVED, high confidence). 0.864 m along x (ram-wake) is ASSUMED; it gives
     a carrier pitch of 0.288 m, inside the 0.25 to 0.29 m of `research/zenith_view.md` 2.3.
   - Site 3 is the inboard site PFAP3 (VERIFIED, Proposer's Guide): the ELC is on the port
     side of the facility. The geometry is mirrored to Site 3 (section 3.1, surface
     `facility_underside`, `sky`).
7. Q: Pitch and roll of the facility with respect to LVLH; polar plots from the nadir slot?
   A: "The majority of the time the Facility is LVLH, Ram is truly Ram etc. Sometimes the ISS
   does weird orientations for various reasons (even flying backwards or sideways), but
   infrequently. The polar plots are CUI, but the TAMU SPIRIT program has them and can
   share/show them to you as appropriate. Ask to see the document "EC-4833", which they have
   in their CUI Box."
   Effect on the study:
   - No fixed pitch or roll is entered: `placement.rotate` stays empty. The +XVV attitude
     stays the baseline; -XVV and YVV stay variants (section 8A.2).
   - EC-4833 is CUI, held by the TAMU SPIRIT program. Its content is not copied into this
     repository; only the regions derived for the model are entered, after the owner
     clears them.

Owner decisions (GIVEN 2026-12-01):
- Site: the on-facility geometry is mirrored to ELC-3 Site 3 (the inboard site). The
  earlier statement "ISS structure blocks the starboard view; port, ram and wake see deep
  space" (section 3.1) is SUPERSEDED until the polar plots of EC-4833 are seen.
- Mount: the payload design supplies its own isolators (insulating washers and bushings)
  at the PC interface. The PC stays a fixed-temperature boundary node. The bare joint is
  kept as a documented bracket.
- -46 to +50 C: for the design of the experiment, not the actual PC temperatures; several
  items have warmer cold limits (section 5.3). NOT USED as a boundary temperature. The
  carrier stays ASSUMED +45 C hot / -35 C cold; Aegis cannot supply it.
- Slot: N3 is adopted; the model ASSUMES that N3 is the ram-end slot.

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
  SUPERSEDED (GIVEN 2026-12-01): the geometry is mirrored to ELC-3 Site 3 until the polar
  plots of EC-4833 are seen (section 2.4). Directions at Site 3 (ASSUMED regions, all on
  the `station` node; `research/site3_geometry.md`):
  - Port side (the Jetson side): the ExPA plate and the ELC-3 deck above the mount plane
    (region `elc_deck_upper`, azimuth 190 to 350 deg) and the inboard wall of ELC-3 and its
    equipment (region `elc_wall_port`, 60 deg cap toward -y; 0.75 of the view of a
    port-facing face, range 0.60 to 0.90).
  - Starboard side (the motor side): open, except far truss, radiators and modules below
    the horizontal (region `starboard_far`, azimuth 30 to 150 deg, elevation -45 to
    -16 deg; 0.20 of the view of a starboard-facing face, range 0.10 to 0.30). It covers a
    part of the Earth (the limb is 19.3 deg below the horizontal).
  - Consequence for the Sun: the Jetson (port kickplate) faces the ELC wall. At positive
    beta the port face is shaded; at negative beta the starboard (motor) face is sunlit
    (the Sun at beta -75 deg stays above the `starboard_far` region).
  - Half turn (not adopted): a half turn of the payload on the carrier (`placement.rotate`)
    puts the Jetson on the open side. It is a design option for the owner after EC-4833 is
    seen (section 9).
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
  0.45 m x 0.24 m with up to 0.254 m hardware height and about 20 kg.) SUPERSEDED for the
  payload limits by the next line; the snippet was not opened and is kept for history.
- TAMU-SPIRIT Pallet Carrier (PC) payload volume 0.381 m x 0.2032 m x 0.2286 m (L x W x H,
  15 x 8 x 9 in), maximum payload mass 10 kg; payloads attach to holes spaced 3 in x 2 in
  (0.0762 m x 0.0508 m), threaded #8-32; the volume includes room for power connections
  and mounting (VERIFIED, TAMU-SPIRIT Quick Reference Guide Fall 2026, section 2.1.5 and
  Figure 13). DERIVED: the 0.200 x 0.150 x 0.150 m envelope and 6.1 kg fit these limits.
- Facility (GIVEN 2026-12-01, Aegis): roughly 46 x 34 x 38 in (L x W x H), 1.168 m x
  0.864 m x 0.965 m. Axes: 0.965 m along y, away from the ELC (DERIVED); 0.864 m along x,
  ram-wake (ASSUMED; 46 in along x is equally supported); so 1.168 m along z. The PC is in
  slot N3, taken as the ram-end slot of three at a pitch of 0.288 m (section 2.4).
- PC deck (GIVEN 2026-12-01, Aegis): 6061-T651 aluminum, conversion coated (MIL-DTL-5541
  Class 3), holes plugged, then clear sulfuric anodize (MIL-A-8625 Type II Class 1) on the
  remaining surfaces. Deck thickness, anodize thickness and seal: OPEN.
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
  Arithmetic re-checked 2026-11-30: 0.06485 m^2 (new) and 0.0626 m^2 (old) both correct.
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
- VERIFIED (TAI CuTS Catalog 2022, page 3, "Conductance predictions and thermal interface
  materials"; copy opened at https://wiki.nikhef.nl/vuv/images/1/14/2022_CuTS%C2%AE_Catalog_-_TAI%281139%29.pdf):
  "All Predictions assume the use of a TIM like eGRAF HT1205 or Indium foil, and account for
  interface resistance losses." So a catalog rating includes the end interfaces when a TIM
  is used, which agrees with the owner's belief. Catalog values at 300 K: UltraFlex I 26x1
  rope 0.31 / 0.16 W/K and 18x1 rope 0.21 / 0.11 W/K at 100 / 200 mm rope length
  (catalog pages 4 to 5). DERIVED (1/G linear in length): about 0.25 and 0.17 W/K at
  125 mm, so 0.2 W/K at 0.125 m lies between these two standard ropes. The exact model is
  still OPEN (section 9).
- Strap end interface (GIVEN 2026-11-30): the thermal strap ends will use indium as the
  interface material. So the 0.2 W/K rating applies end to end, including the end
  interfaces (the catalog rating includes them when a TIM is used, above). The lower set
  for dry bolted ends (0.08 / 0.13 / 0.18 W/K, section 8A.3) is NOT APPLICABLE. ASSUMED:
  this applies to both straps (camera strap and Jetson strap).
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

### 5.0 Component identification and datasheet sources (added 2026-11-30)

The product pages named by the owner were tried first. Where a page refused automated
access, the same part number was read from another page or datasheet. Read 2026-11-30
unless marked.

| Key | Component (manufacturer, part number) | Source actually opened |
|---|---|---|
| [D1] | Visible lens: Edmund Optics 100 mm f/2.8 Cr Series Fixed Focal Length Lens, stock #15-521 | Given US page (edmundoptics.com/p/.../49691/) returned HTTP 403. Opened the same product on the India site, https://www.edmundoptics.in/p/100mm-f28-cr-series-fixed-focal-length-lens/49691/ . Its 8-page spec sheet (drawing 15521) was opened by `research/uncoated_surface_optics.md` [C1], not re-opened here |
| [D2] | SWIR lens: Edmund Optics 50 mm C Series Fixed Focal Length SWIR Lens, stock #23-224 | Given US page returned HTTP 403. Opened the same product on the Taiwan site, https://www.edmundoptics.com.tw/p/50mm-c-series-fixed-focal-length-swir-lens/52455/ . Spec sheet and drawing 23224 opened by `uncoated_surface_optics.md` [C2] |
| [D3] | Visible camera: JAI Go-X GOX-8901C-USB (colour model of the GOX-8901-USB) | Given B&H page returned HTTP 403. Opened the JAI datasheet "GOX-8901-USB", dated December 15, 2020, copy at https://www.1stvision.com/cameras/JAI/dataman/Datasheet_GOX-8901-USB.pdf |
| [D4] | SWIR camera: Attollo Engineering Phoenix 5 series SWIR camera core (Phoenix VGA5 640 x 512 or HD5 1280 x 1024) | Given datasheet opened: XM000049 R.2025.09.26, https://attolloengineering.com/wp-content/uploads/2025/03/XM000049-Phoenix-VGA-5-and-HD-5-Datasheet.pdf |
| [D5] | Computer: NVIDIA Jetson Orin Nano Super Developer Kit (P3766: Jetson Orin Nano 8GB module with heat sink on a reference carrier board) | Given marketplace.nvidia.com page timed out. Opened: NVIDIA product page https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/ ; NVIDIA kit datasheet 3575392 (Dec 2024), copy at https://cdn-reichelt.de/documents/datenblatt/A300/JETSON-ORIN-DATASHEET-NANO-DEVELOPER-KIT-3575392-R24.pdf ; NVIDIA developer blog on the Orin Nano Developer Kit (size); module data sheet DS-11105-001 v0.1 (preliminary, Sept 20, 2022), copy at https://connecttech.com/ftp/pdf/nvidia_jetson_orin_datasheet.pdf ; NVIDIA developer forum thread 370802 (operating range). Added in the second update (2026-11-30), opened: [D5a] NVIDIA "Jetson Orin Nano Developer Kit Carrier Board Specification" SP-11324-001_v1.3, December 2024, from the NVIDIA download server (developer.download.nvidia.com, via developer.nvidia.com/downloads/assets/embedded/secure/jetson/orin_nano/docs/jetson_orin_nano_devkit_carrier_board_specification_sp.pdf); [D5b] NVIDIA "Jetson Orin NX Series and Jetson Orin Nano Series Modules Thermal Design Guide" TDG-11127-001_v1.5, May 2025, same server (via developer.nvidia.com/downloads/jetson-orin-nx-orin-nano-series-thermal-design-guide); [D5c] the v0.1 module data sheet re-opened (page 1, page 27); [D5d] NVIDIA Jetson Linux Developer Guide r36.4, "Jetson Orin Nano Series, Jetson Orin NX Series and Jetson AGX Orin Series" (docs.nvidia.com), thermal specifications table; [D5e] NVIDIA developer forum threads 370802, 374400, 371988 (replies by the NVIDIA account ChrisB_NV). Developer kit user guide (docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/): index, hardware layout and additional-docs pages opened, no temperature statement; its specifications page returned HTTP 404. Not opened: the current module data sheet DS-11105-001 (v1.7, Feb 2026): the NVIDIA link needs a login and the distributor copy (static6.arrow.com) timed out |
| - | Motor | No manufacturer or part number given; no datasheet checked |
| - | EPS | No manufacturer or part number given; no datasheet checked |

### 5.1 Mass (GIVEN)
| Item | Mass (kg) | Datasheet value | Tag, source |
|---|---|---|---|
| Whole payload | 6.1 | PC limit 10 kg (facility limit, not a datasheet mass) | VERIFIED limit, QRG 2.1.5 |
| Imaging assembly total | about 1.0 | - | - |
| Visible camera | 0.065 | 0.062 (62 g); an Edmund listing gives 65 g | VERIFIED [D3] "Weight 62 g"; 65 g from `uncoated_surface_optics.md` [C5], not re-opened |
| SWIR camera | 0.035 | 0.032 (32 g, "core, no lens"); interface (personality) board mass not published | VERIFIED [D4] |
| Visible lens | 0.260 | not published | [D1] has no weight field |
| SWIR lens | 0.109 | 0.107 (107 g) | VERIFIED [D2] "Weight (g): 107" |
| Camera mount | about 0.200 | - | - |
| Thermal end fitting | about 0.100 | - | - |
| Jetson | 0.175 (was GIVEN 0.400) | developer kit 0.175 kg ("The Developer Kit Weighs 0.175kg"; whether this includes the heatsink and fan is not stated) | VERIFIED [D5a] chapter 4, p.29; adopted as the model value by the owner, GIVEN 2026-11-30 (third update) |
| Motor | 0.489 | no datasheet | - |

The GIVEN masses stay the model values, except the Jetson. The camera and lens datasheet
values differ by 2 to 3 g. Jetson (GIVEN 2026-11-30, third update): the model value is the
NVIDIA kit weight, 0.175 kg (was 0.400 kg). The whole-payload mass stays 6.1 kg; in the
example graph the 0.225 kg difference is carried by the mounting plate, whose mass is the
remainder of the total (plate size OPEN).

### 5.1A Outer dimensions (datasheet, added 2026-11-30)
| Item | Outer dimensions | Tag, source |
|---|---|---|
| Visible lens #15-521 | length 82.73 mm, outer diameter 50 mm; front thread M46 x 0.75 (female); C-mount | VERIFIED [D1] |
| SWIR lens #23-224 | length 53.70 mm, outer diameter 35.8 mm; filter thread M30.5 x 0.50 (female); f/2 to f/22; C-mount | VERIFIED [D2] |
| Visible camera GOX-8901C-USB | 29 mm x 29 mm x 51.5 mm (H x W x L); C-mount | VERIFIED [D3] |
| SWIR camera Phoenix 5 core | 20.32 mm x 25.25 mm x 25.25 mm (L x W x H), core without lens and without personality board | VERIFIED [D4] |
| Jetson Orin Nano Super Developer Kit | 100 mm x 79 mm x 21 mm; "height includes feet, carrier board, module, and thermal solution" | VERIFIED [D5], NVIDIA developer blog |
| Jetson Orin Nano module (inside the kit) | 69.6 mm x 45 mm, 260-pin SO-DIMM | VERIFIED [D5], DS-11105-001 v0.1 |
| Jetson kit, other NVIDIA values (second update) | carrier board 100.00 x 79.00 mm (Figure 4-1); kit datasheet 3575392: "103mm x 90.5mm x 34.77mm (Height includes feet, carrier board, module, and thermal solution)" | VERIFIED [D5a] p.29; kit datasheet 3575392 Dec24 p.2 (re-opened). The kit datasheet and the blog differ; not resolved |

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

The values in the table above are the owner's BUDGET values. The model uses them. The
datasheet values below are for comparison only (added 2026-11-30):

| Item | Budget (GIVEN, model value) | Datasheet value | Tag, source |
|---|---|---|---|
| Jetson | 25 / about 10 / 5 to 7 | kit power "7W-25W" (Super); module 7 W and 15 W modes in the preliminary module data sheet (pre-Super) | VERIFIED [D5] product page and kit datasheet 3575392; DS-11105-001 v0.1 |
| Visible camera | 5 | 4.2 W typical at +12 V (6-pin, +10 to +25 V DC); 4.35 W typical at +5 V (USB 3.0 bus power) | VERIFIED [D3] |
| SWIR camera | 5 | core 1.6 W at 30 Hz; 1.8 W (VGA5) or 2.0 W (HD5) at 60 Hz; input 5 V +/-10 percent. USB-C, MIPI and Camera Link need a "personality board", whose power is NOT published | VERIFIED [D4] |
| Motor | 10 | no datasheet | - |
| EPS losses | 5 | no datasheet | - |
| Total | 50 | facility limit for a Pallet Carrier: 60 W total for all experiments on the carrier; up to two power sources, each set between 4.6 and 35 V, each limited to 2 A; "Power may be removed from the experiment at any time without warning" | VERIFIED, QRG Fall 2026 section 2.2.1. The payload does not share the carrier's 60 W with any other experiment (GIVEN 2026-11-30) |

- The camera budgets are above the datasheet values: visible 5 W against 4.2 to 4.35 W
  typical; SWIR 5 W against 1.6 to 2.0 W for the core plus an unpublished interface board.
  The budget is kept; the datasheet values bound how much of the budget is real heat.

### 5.3 Temperature limits (rewritten 2026-11-30, second update: four limits per item)

Definitions (GIVEN 2026-11-30):
- Survival limits (cold, hot): the range the UNPOWERED item must stay within to avoid
  damage. Source: the datasheet "storage" or "non-operating" range, or a manufacturer
  statement.
- Operating limits (cold, hot): the range the item must be within WHILE IT IS POWERED.
  Source: the datasheet "operating" range. Operating cold replaces the earlier "minimum
  turn-on" column: it is the temperature the item must be above before it is switched on.
- "not published": the manufacturer publishes no value. "not available": there is no
  datasheet and no owner value. A survival value is never copied into an operating cell,
  or the reverse.
- Maximum rate: the largest allowed rate of temperature change, where one is stated.

Table 5.3-1. Four limits per item (model values; deg C; tag in brackets):

| Item | Survival cold | Survival hot | Operating cold | Operating hot | Max. rate of change | Source |
|---|---|---|---|---|---|---|
| Visible lens, Edmund #15-521 | -20 [GIVEN] | +70 [GIVEN] | not published (manufacturer: closer to 20 C is ideal) [GIVEN] | not published (manufacturer: closer to 20 C is ideal) [GIVEN] | 2 C/min (0.033 K/s) [GIVEN] | Owner, 2026-11-30, quoting the manufacturer. The [D1] page and spec sheet publish no temperature |
| SWIR lens, Edmund #23-224 | -20 [VERIFIED] | +60 [VERIFIED] | not published (manufacturer: closer to 20 C is ideal) [GIVEN] | not published (manufacturer: closer to 20 C is ideal) [GIVEN] | 2 C/min (0.033 K/s) [GIVEN] | Survival: [D2] storage -20 to +60 C. Operating and rate: owner, 2026-11-30, quoting the manufacturer |
| Visible camera, JAI GOX-8901C-USB | -25 [VERIFIED] | +60 [VERIFIED] | -5 [VERIFIED] | +45 [VERIFIED] | not published | [D3]: storage -25 to +60 C, operating -5 to +45 C, both ambient (note 3) |
| SWIR camera, Attollo Phoenix 5 | -50 [VERIFIED] | +85 [VERIFIED] | -40 [VERIFIED] | +71 [VERIFIED] | not published | [D4]: storage -50 to +85 C, operating -40 to +71 C |
| Motor (no part number) | -30 [GIVEN] | not available | -20 [GIVEN] | +70 [GIVEN] | not available | Owner values; no datasheet. Operating cold -20 C was the "minimum turn-on" |
| Jetson Orin Nano Super Developer Kit (module plus carrier board) | not published for the kit [VERIFIED] | not published for the kit [VERIFIED] | -20 [GIVEN] (kit publishes 0 [VERIFIED]) | 90 at the die [VERIFIED, v0.1 data sheet] (kit publishes +35 ambient, not used) | not published | Operating cold: owner, 2026-11-30 (third update), see note 1. [D5a] SP-11324-001_v1.3, section 1.2, p.3: "Developer kit operating temperature range 0 C to 35 C"; [D5a] gives no storage value. Module and die limits: note 2 |
| EPS (no part number) | not available | not available | not available | not available | not available | No datasheet and no owner value |
| Silver Teflon tape with 3M 966 adhesive (only if a silver Teflon coating is chosen) | -60 continuous (Sheldahl); 3M service rating -40 [VERIFIED in `coating_values_check.md`] | +120 continuous (Sheldahl) [VERIFIED in `coating_values_check.md`] | not applicable (passive) | not applicable (passive) | not published | [RB] p.67, [3M]; section 8A.1. Zero peel strength at about -45 C; untested for a slow soak below -45 C |

Ordering check (survival cold <= operating cold < operating hot <= survival hot), on the
cells that have values: every row passes. Visible camera -25 <= -5 < 45 <= 60; SWIR
camera -50 <= -40 < 71 <= 85; motor -30 <= -20 < 70 (survival hot not available); Jetson
-20 < 90 (survival limits not published); visible lens -20 < 70 and SWIR lens -20 < 60
(operating limits not published); silver Teflon tape -60 < 120. No row breaks the order.
The check is not complete for the motor, the Jetson, the EPS and the lens operating side.

Table 5.3-2. Earlier owner values replaced or re-assigned (history):

| Item | Earlier values (GIVEN, before the second update of 2026-11-30) | Now in table 5.3-1 |
|---|---|---|
| Visible lens | cold survival -20 (cracks); minimum turn-on -20; hot operating 60 | survival -20 / +70 (was GIVEN 60 C hot); turn-on -20 removed: the manufacturer gives no operating limit |
| SWIR lens | cold survival -20 (cracks); minimum turn-on -20; hot operating 60 | survival -20 / +60 (storage); turn-on -20 removed; 60 C is the published storage maximum, so it is survival hot, not operating hot |
| Visible camera | cold survival -25; minimum turn-on -5; hot operating 45 | same values; survival hot +60 added (storage) |
| SWIR camera | cold survival -50; minimum turn-on -20; hot operating 85 | operating cold -40 (was GIVEN -20); operating hot +71 (was GIVEN 85); 85 C is the storage maximum, now survival hot |
| Motor | cold survival -30; minimum turn-on -20; hot operating 70 | same values in the four-limit cells |
| Jetson | cold survival "not at risk for now"; minimum turn-on -20; hot 90 at die, about 80 at the cooled surface | operating cold -20 (GIVEN, kept by the owner in the third update against the kit's published 0 C); operating hot 90 at the die; kit range 0 / +35 in note 1; die values in note 2; the 80 C cooled-surface value is in no NVIDIA document opened (note 2) |

Notes:
1. Jetson, choice of range. There are two kinds of range: the developer kit operating
   range 0 to 35 C [D5a] and the module or SoC junction (die) range (note 2). The owner
   flies the developer kit (module plus carrier board), so the kit range is in the table;
   the junction range applies to the die only and is kept in note 2. [D5a] does not say
   where the 0 to 35 C applies; it is a kit-level range for the kit with its own heatsink
   and fan, read here as the temperature of the air around the kit (ASSUMED). In vacuum,
   with the die on the kickplate, there is no surrounding air, so no model node is exactly
   that location.
   - Third update (GIVEN 2026-11-30): the owner accepts operation of the Jetson below
     0 C. It is not a large issue for some components of the board and can be a problem
     for others. The model keeps the owner's earlier operating cold limit of -20 C
     (inside the module junction minimum of -25 C, note 2). The kit's 35 C is an
     ambient-air value and is not used; operating hot is 90 C at the die.
   - NVIDIA forum thread 370802 (opened; reply by the NVIDIA account ChrisB_NV, 21 May
     2026) quotes the same specification and adds: "There is no specific survival
     temperature spec for the Dev Kit carrier." Thread 374400 (opened; same account,
     25 June 2026) repeats 0 to 35 C and says the 5-year operating lifetime of the module
     data sheet applies.
   - Not found in [D5a] (text of all pages searched): storage temperature, humidity, ramp
     rate, altitude. The developer kit user guide pages opened (index, hardware layout,
     additional docs) state no temperature; its specifications page returned HTTP 404.
     The kit datasheet 3575392 and the product page state no temperature.
2. Jetson module and SoC limits (not in the table; they apply to the die and the module):
   - Junction temperature Tj -25 C to +90 C: DS-11105-001 v0.1 (PRELIMINARY, September 20,
     2022), page 1, "Operating Requirements: Temp. Range (TJ)*: -25 C - 90 C", footnote
     "See the future Jetson Orin Nano Thermal Design Guide for details" [D5c], VERIFIED.
     This was the source of the earlier "90 C at die". v0.1 has no storage temperature.
   - TDG-11127-001_v1.5, May 2025 [D5b], VERIFIED: Table 2-1 "Jetson Orin Module Thermal
     Specifications", p.6: "Maximum Orin SoC operating temperature T.SoC = 99 C" (above it
     software reduces clock speeds) and "Orin SoC shutdown temperature T.SoC = 105 C";
     T.SoC is the junction temperature Tj; all power modes, MAXN_Super included, follow
     Table 2-1. Section 5.3, p.35: sensor accuracy +/-3 C. Section 5.5, p.36: "Orin SoC is
     rated to operate at a junction temperature not to exceed 105 C", enforced by hardware
     shutdown; "After the failsafe shutdown, the user will have to manually turn the
     system on by pressing the power button or equivalent input." Table 3-8, p.19 (Orin
     Nano 8GB, 25 W mode; its note 5: also MAXN_Super): LPDDR5 case limit 85 C, inductors
     155 C (its note 4: "Thermal specifications are preliminary estimates"); total
     dissipated power 24.54 W.
   - Jetson Linux Developer Guide r36.4 [D5d], VERIFIED: thermal specifications table, Orin
     NX / Nano zones (cpu, gpu, cv, soc): software throttling 99.0 C, hardware throttling
     103.0 C, software shutdown 104.5 C, hardware shutdown 105.0 C.
   - The v0.1 maximum Tj (90 C) and the TDG v1.5 maximum operating T.SoC (99 C) differ.
     The current module data sheet (DS-11105-001 v1.7, February 2026) was not opened (the
     NVIDIA link needs a login; the distributor copy timed out). SNIPPET: its revision
     history says v1.7 corrected a storage temperature reference. So its Tj range and its
     module storage range are not known here.
   - Module storage: NVIDIA forum thread 371988 (opened; ChrisB_NV, 3 and 5 June 2026): the
     data sheet storage specification "is for the module in storage (not deployed/installed
     in a carrier) or during transportation"; "Once the module is in service, the operating
     temperature specs apply." The values in that thread are in an image and were not read.
   - Minimum operating or cold boot temperature: no Orin Nano value found other than Tj min
     -25 C [D5c] and the kit 0 C [D5a]. For the Orin NX (a different module) NVIDIA forum
     thread 350485 (opened; ChrisB_NV, November 2025): "The -25 C from the Orin NX Data
     Sheet is the minimum operating Tj (junction temp) of the SoC" and "The Orin NX module
     as a whole is qualified to operate at a minimum of -25 C".
   - Not found in [D5b] (text searched): storage temperature, minimum temperature, humidity,
     ramp rate. The earlier GIVEN "about 80 C at the cooled surface" is not in [D5b] or any
     other document opened; not checkable.
3. Visible camera: both ranges are ambient temperatures, not case temperatures; the
   operating range is stated at 20 to 80 percent relative humidity [D3].
4. SWIR camera: [D4] does not say whether its ranges are case or ambient.
5. Lenses: the manufacturer publishes no operating range (SWIR sheet: "For questions
   regarding operating temperature please contact our support team" [D2]). The lenses
   will be cold-tested later to find a real survival temperature, so the study must report
   lens temperature as a value that a different limit can be compared with, not only pass
   or fail at -20 C. The 2 C/min limit is on the lens temperature; the study must report
   the largest lens rate of change.
   (Check 2026-11-30, first update: the -20 C limit is the published storage minimum for
   the SWIR lens [D2]; the visible lens page and spec sheet publish none [D1]. Second
   update: the owner states the manufacturer rates the visible lens -20 C to +70 C for
   survival, GIVEN.)
6. The Aegis -46 C to +55 C (section 2.3) is a design recommendation, not a hard
   requirement (GIVEN 2026-11-30). For comparison only: the survival cold limits of the
   lenses (-20 C), the visible camera (-25 C) and the motor (-30 C) are warmer than -46 C;
   every published survival hot limit is at or above +60 C.
7. The earlier note "All cold limits are survival limits. Cold operating limits do not
   matter because the payload does not image in eclipse." is SUPERSEDED: an operating cold
   limit applies before each switch-on, facility power can be removed at any time
   (section 2.2), and the Jetson is on the whole time on-facility.
8. Die heat-flux density near the Jetson die is a known separate problem. Out of scope now.
9. Margin on model predictions: NONE. Report the raw calculation against the limits.
10. Cells with no value: motor survival hot and rate; Jetson survival cold, survival hot
    and rate; all EPS cells; lens operating cold and hot (not published); camera rates
    (not published). Open items in section 9.

## 6. Design levers and constraints (GIVEN)

- Stationary components: any PASSIVE measure is allowed.
- Rotating components (imaging assembly): coatings only.
- Avoid multilayer insulation. NASA is moving away from it.
- Multilayer insulation is still avoided (GIVEN 2026-11-30).
- Coating per face may differ. SUPERSEDED (GIVEN 2026-11-30): one coating, chosen from
  AZ-93, silver Teflon 10 mil and silver Teflon 5 mil, covers every exposed surface except
  the lens fronts, the Jetson, the camera bodies, the thermal straps and the motor face
  (section 1). Candidate list SUPERSEDED by the next line.
- One coating, chosen from the four candidates AZ-93, AZW/LA-II, silver Teflon 5 mil and
  silver Teflon 10 mil (GIVEN 2026-11-30, second update), covers every exposed surface
  except the fixed finishes above. Silver Teflon limitations (section 8A.1) are conditions
  to clear, not exclusions. SUPERSEDED (owner decision of 2026-12-01, section 1): silver
  Teflon 10 mil is the finish; the choice among four candidates is closed.
- Power removal (GIVEN 2026-11-30): facility power can be removed at any time and for any
  duration; the design must tolerate this at any point of the mission (section 2.2).
- Aegis -46 C to +55 C: a design recommendation, not a hard requirement (GIVEN 2026-11-30,
  section 2.3).
- Facility power: the 60 W Pallet Carrier limit is not shared with other experiments
  (GIVEN 2026-11-30, section 2.2).
- Heat pipes are of interest to the owner on stationary parts. Aegis raised safety
  concerns about them; the safety case must be researched before they are carried.
- Operational levers: utilization (duty cycle), Jetson power level and on/off schedule,
  Jetson as an eclipse heater on-facility, the 4 Wh heater battery off-facility.

## 7. Scoping checks (DERIVED, to be verified by the model)

- Lumped heat capacity: 6.1 kg x about 900 J/kg/K = about 5.5 kJ/K (ASSUMED mostly
  aluminum). SUPERSEDED by the node sum about 4.8 kJ/K (section 8A.3); arithmetic of the
  5.5 kJ/K line re-checked (5.49 kJ/K).
- Radiating 50 W from 0.0626 m^2 at emittance 0.9 to deep space with zero environmental
  load needs about 354 K (81 C). Radiating 25 W needs about 297 K (24 C). The external
  kickplate and backstop area alone is marginal for 50 W continuous; inner faces, the
  mounting plate, and utilization matter. (0.0626 m^2 is the superseded area. DERIVED
  2026-11-30 with the current 0.06485 m^2 (section 3.3): 351 K (77 C) for 50 W and 295 K
  (22 C) for 25 W. The old values re-check as 353.7 K and 297.4 K.)
- 10 W of camera heat through one 0.2 W/K strap gives a 50 K rise above the backstop if
  the strap is the only path. The motor path in parallel is OPEN.
- With zero internal power the equilibrium temperature depends on the ratio of solar
  absorptance to infrared emittance and on the environment. All three candidate coatings
  have low ratios and run cold. Rough estimate: about -60 C for AZ-93 or silver Teflon and
  -25 to -55 C for anodize in eclipse-heavy orbits. The off-facility cold case is unlikely
  to close with kickplate coating alone. (SUPERSEDED: the free-space reference values are
  in section 8A.2; anodize is no longer a candidate, section 1. "All three candidate
  coatings" refers to the original list; the current four candidates are in section 1.)
- The copper strap ties the lenses (the most cold-sensitive parts) to the radiators. This
  helps on-facility and hurts off-facility.

## 8. Research results so far (first pass, low-cost agents)

Most NASA and vendor PDFs could not be opened in the first pass. Treat SNIPPET values as
leads, not as inputs.

### 8.1 Orbit and environment
- Inclination 51.6 deg, altitude about 400 to 420 km, period about 92.8 min (DERIVED;
  re-checked: 92.56 / 92.77 / 92.97 min at 400 / 410 / 420 km).
- Beta angle range: -75 to +75 deg (SNIPPET). Now VERIFIED: External Payloads Proposer's
  Guide to the ISS, GSFC 420-01-09, 2015, Table 3.1.3-2: +XVV and -XVV "-75 <= beta <=
  +75"; +YVV only -75 to +10 deg; -YVV only -10 to +75 deg; +/-ZVV at most 3 hours.
- Eclipse fraction, cylindrical shadow (DERIVED):
  f = arccos( sqrt(h (h + 2 R)) / ((R + h) cos(beta)) ) / pi, f = 0 if the argument > 1.
  About 0.39 at beta = 0 and h = 420 km (re-checked: 0.3875).
- Fully sunlit above beta = arcsin(R / (R + h)), about 70 deg at 420 km (DERIVED;
  re-checked: 70.22 / 69.98 / 69.75 deg at 400 / 410 / 420 km).
- Solar constant: hot 1414 to 1422 W/m^2, cold 1315 to 1322 W/m^2 (SNIPPET). SUPERSEDED:
  VERIFIED 2026-11-30 in NASA/TM-2001-211221 section 3.1 (NTRS 20020004360, PDF opened):
  hot 1414, median 1367, cold 1322 W/m^2, with an optional +/-5 W/m^2 for measurement
  uncertainty and solar cycle (this explains the snippet ranges).
- Albedo: 0.25 cold, 0.30 nominal, 0.35 hot (SNIPPET). SUPERSEDED by the paired TM values
  of section 8A.2.
- Earth infrared: nominal about 241 W/m^2; hot and cold design values OPEN. SUPERSEDED:
  the TM-2001-211221 Table 4.2.3-2 mean for 30 to 60 deg inclination is albedo 0.22 and
  OLR 234 W/m^2 (VERIFIED, text layer of the NTRS PDF); hot and cold pairs in section
  8A.2. The 241 W/m^2 value was not traced to that table.
- Attitudes: +XVV baseline; YVV may be flown at high beta (VERIFIED from ISS handbook
  pages). Face mapping for -XVV and YVV: OPEN. (The face mapping is DERIVED in
  `research/orbital_heating.md` section 1.4; +XVV about 95 percent of flight time is
  VERIFIED in the Proposer's Guide.)
- WARNING: the first-pass claim that ram, wake and zenith faces see no albedo is WRONG for
  side-facing plates. Side faces see the Earth. View factors must be derived.

### 8.2 Facility
- MISSE-type carriers: ram, wake, zenith, nadir faces; up to 50 W at 28 VDC (VERIFIED from
  the ISS National Lab page). SUPERSEDED for this facility by the next line (the ISS
  National Lab page was not re-opened).
- TAMU-SPIRIT (VERIFIED, TAMU-SPIRIT Quick Reference Guide Fall 2026, August 2026,
  sections 1.2, 2.1.5, 2.2.1): the flight facility holds up to 12 carriers, "3 SCs/PCs on
  each of the four sides"; power is limited to 50 W on a Science Carrier (SC) and 60 W on
  a Pallet Carrier (PC), shared by all experiments on the carrier; up to two power
  sources per experiment, each 4.6 to 35 V and 2 A; power may be removed at any time
  without warning. PC payload volume and mass: section 3.2. For this payload the PC
  60 W is not shared with any other experiment (GIVEN 2026-11-30, section 2.2).
- TAMU-SPIRIT: Aegis facility for Texas A&M experiments, based on the MISSE-FF design, on
  ELC-3 (press releases; facility confirmed by owner). The guide confirms the MISSE basis;
  it does not name the ELC.
- MISSE-16 flight temperatures: about -34 C (wake) to +45 C (zenith) over about six months
  (SNIPPET, paper NTRS 20230014023 not opened). Now VERIFIED (NTRS 20230014023 full text
  opened, Plis et al.): minimum -34.3 C, Dec 2022, swing side of the MSC on the wake face;
  maximum +44.8 C, Oct 2022, swing side of the MSC on the zenith face; exposure 193 d
  (wake), 173 d (zenith), 183 d (ram). Facility MISSE-FF (on ELC-2, per
  `research/facility_boundary.md`), not TAMU-SPIRIT.
- Mount thermal interface, transfer environment, origin of -46/+55 C: OPEN. (The -46/+55 C
  source is now known: QRG 2.1.7, section 2.3; the owner treats it as a design
  recommendation, GIVEN 2026-11-30.) Mount thermal interface ANSWERED IN PART 2026-12-01:
  A286 bolts into 18-8 helicoils, no insulation (section 2.4, answer 2; 8A.4).
- Site (GIVEN 2026-12-01, Aegis): ELC-3 Site 3. VERIFIED (Proposer's Guide GSFC 420-01-09,
  Fig. 3.1.1-2, Table 3.1.6-1, Table 3.4.8-1): Site 3 is the inboard ExPA site PFAP3
  (ram/zenith viewing); its interface face is -Y, so the facility projects +Y (starboard)
  and the ELC is on its port side. CODEX is on Site 3 since November 2024 (SNIPPET); its
  operations ended September 2025 (VERIFIED, NASA CODEX page). No public source places
  TAMU-SPIRIT on Site 3; only the Aegis answer does.
- Facility dimensions 1.168 x 0.864 x 0.965 m [46 x 34 x 38 in] and PC deck material and
  finish (GIVEN 2026-12-01, Aegis): sections 3.2 and 8A.4.

### 8.3 Coatings (solar absorptance / infrared emittance)

SUPERSEDED by section 8A.1 (kept for history).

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
  Check 2026-11-30: Engineering ToolBox "Thermal conductivity of metals" (opened) lists
  stainless type 304 14.4 W/m/K at 20 C, electrolytic copper 390 W/m/K at 0 to 25 C and
  copper 401 W/m/K at 0 C: confirmed. Al 6061-T6 not listed there; the MatWeb/ASM page
  refused the connection. Wikipedia "6061 aluminium alloy" (opened, secondary) states
  "around 152 W/m K" at 25 C for 6061-T6, unsourced, and 151 to 202 W/m/K for the alloy.
  167 W/m/K is kept; 152 W/m/K is a low sensitivity value (9 percent; the plates are near
  isothermal, section 8A.3).
- Specific heat: Al 6061 896 J/kg/K; copper 385 J/kg/K (VERIFIED). Check 2026-11-30:
  Wikipedia lists 897 J/kg/K for 6061 (secondary); consistent.
- Bolted-joint conductance per bolt, strap end-fitting losses, standard margin values:
  OPEN. ANSWERED IN PART 2026-12-01 for the #8-32 mount bolts (DERIVED,
  `research/pc_mount_and_deck.md`; section 8A.4). The other items stay OPEN.
- Radiation exchange: Gebhart-factor formulation for diffuse gray enclosures (VERIFIED).
- No open-source thermal package was found worth depending on. Plan: numpy and scipy only.

### 8.5 Components (typical commercial values, not this hardware)

SUPERSEDED by the datasheet values of this hardware in section 5 (kept for history).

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
phase only (mounting surface 0 to 30 C, starboard blocked, port, ram and wake clear). The
0 to 30 C mounting surface is NOT USED (GIVEN 2026-11-30, section 2.2); the model uses the
ASSUMED carrier temperature +45 C hot / -35 C cold until Aegis supplies a range.
SUPERSEDED (GIVEN 2026-12-01, section 2.4): "starboard blocked, port, ram and wake clear"
is replaced by the Site 3 mirror (port walled by ELC-3, starboard open, section 3.1); Aegis
cannot supply a carrier range, so +45 / -35 C stays ASSUMED. For
the OFF-FACILITY phase there is no owner baseline: the study must derive reasonable
thermal boundary conditions itself and state them.

### 8A.1 Finishes (current state, replaced 2026-11-30)

Notation: a = solar absorptance; eH = total hemispherical infrared emittance near 300 K
(the model needs eH); eN = normal emittance. Source of the coating values:
`research/coating_values_check.md` (sources opened by that check: AZ Technology AZ-93
product page [AZ], NASA/TP-2013-217498 MISSE tables [TP13], Sheldahl Red Book Rev E [RB],
Henninger NASA RP-1121 [HEN], GSFC 1974 silver Teflon report NTRS 19740009173 [G74],
3M 966 data sheet [3M], NASA CR-165657 [CR81], Proposer's Guide [PG]). The values were
accepted by the owner (GIVEN 2026-11-30). They were not re-opened in this update, except
the specular wording in [PG].

Decisions (GIVEN 2026-11-30):
- Candidate coatings: AZ-93, silver Teflon 10 mil, silver Teflon 5 mil only. SUPERSEDED
  (GIVEN 2026-11-30, second update): four candidates, AZ-93, AZW/LA-II, silver Teflon
  5 mil and silver Teflon 10 mil (table A).
- One coating covers every exposed surface except the lens fronts, the Jetson, the camera
  bodies, the thermal straps and the motor face (fixed finishes, table B).
- Beginning-of-life (BOL) values for the off-facility environments (transfer and
  worksite); end-of-life values after 6 months (EOL) for the on-facility environment.
  SUPERSEDED (GIVEN 2026-11-30, second update): BOL and EOL absorptance are both inputs
  for every coating; which one a run uses is chosen when the run is started, for any
  environment. The column headings of table A no longer tie a value to an environment.
- Silver Teflon limitations are noted beside it, not used to exclude it (GIVEN
  2026-11-30, second update); see "Silver Teflon conditions" below table A.

Decisions (GIVEN 2026-12-01, thermal simulation redesign; these SUPERSEDE the candidate
and life lines above):
- The coating trade is closed. The tool has no coating axis. Silver Teflon 10 mil is an
  ordinary finish, `silver_teflon_10mil` in `graphs/baseline.json`: absorptance 0.08 (BOL)
  and 0.10 (EOL), eH 0.81, `min_temp_c` -40 C (the 3M service rating of the adhesive). It
  covers the 28 surfaces that took the coating, the faces of the inner cavity included.
- Table A is the record of the trade. Only its silver Teflon 10 mil row is used by the
  tool. The AZ-93, AZW/LA-II and silver Teflon 5 mil rows are reference values, NOT USED
  by the tool. A backup finish is a second finish record in a graph file, and the owner
  changes the `finish` of the surfaces by hand.
- Life: each `orbit` and `transient` case of a case file names `bol` or `eol`. It is not
  chosen when a run is started. A hot bound case takes the largest load over both lives;
  a cold bound case has no sunlight, so the life has no effect on it.
- The silver Teflon conditions below now apply to the main result of the tool, not to
  one candidate. The tool treats the specular film as diffuse.

Table A. Candidate coatings of the trade (reference values; only the silver Teflon 10 mil
row is used by the tool, as the finish `silver_teflon_10mil`):

| Coating | a BOL | a EOL 6 months | eH (BOL and EOL) | Basis and tags |
|---|---|---|---|---|
| AZ-93 white paint (at >= 5 mil, 127 um) | 0.15 | 0.16 | 0.87 | a: vendor 0.15 +/- 0.02 and MISSE flight change 0 to +0.01 on ISS (VERIFIED [AZ], [TP13] Table 12). eH: DERIVED from eN 0.91 (VERIFIED [AZ], [TP13]) x ASSUMED ratio eH/eN 0.955. eN did not change in flight |
| AZW/LA-II white paint (7 to 13 mil; a quoted at >= 10 mil) | 0.09 | 0.10 (upper 0.12) | 0.87 | Added 2026-11-30 (second update), values GIVEN by the owner from `research/coating_requirements.md` (vendor values, not re-opened here). a BOL: vendor 0.09 +/- 0.02. a EOL: 0.10; upper 0.12 uses the vendor 4-year MISSE change +0.03 in full (DERIVED). eH: DERIVED, eN 0.91 (vendor) x ASSUMED ratio 0.955, as AZ-93. "Nonspecular white"; vendor minimum temperature -180 C. Condition in that note: confirm price, lead time and adhesion of the thick film on 6061 |
| Silver Teflon (Ag-FEP) tape, 10 mil (254 um), 3M 966 adhesive | 0.08 | 0.10 | 0.81 | a: typical 0.08 to 0.09, acceptance limit <= 0.10, MISSE change 0 to +0.02 (VERIFIED [RB] p.67, [HEN] p.16, [TP13] Table 22). EOL 0.10 is the conservative value (expected 0.09). eH: DERIVED from eN 0.85 to 0.88 (VERIFIED) x ratio 0.945 (VERIFIED for 5 mil in [G74], ASSUMED for 10 mil) |
| Silver Teflon (Ag-FEP) tape, 5 mil (127 um), 3M 966 adhesive | 0.075 | 0.09 | 0.76 | a: [G74] average 0.085, as low as 0.075; limit <= 0.09; MISSE showed no rise (VERIFIED). EOL 0.09 is the conservative value (expected 0.08). eH 0.76: calorimetric hemispherical value at 300 K (VERIFIED [G74]) |

- Sensitivity values (not model values): EOL upper a 0.18 / 0.11 / 0.10 (AZ-93 / silver
  Teflon 10 mil / 5 mil; AZW/LA-II upper 0.12, in table A); AZ-93 eH range
  0.85 to 0.89; 10 mil eH 0.80 to 0.83; 5 mil eH 0.75 to 0.77; AZ-93 a = 0.23 is a Mir
  stress case with heavy contamination, not an ISS expectation ([TP13] p.17).
- The previous emittances 0.91 / 0.85 / 0.78 were normal values. eH lowers radiated heat
  by about 3 to 5 percent in the hot case.
- The Sheldahl 10 mil row "eN >= 0.80, eH >= 0.85" [RB] p.67 is physically inconsistent
  (eH above eN for a dielectric mirror) and is not used. Question to Sheldahl OPEN.

Silver Teflon conditions (GIVEN 2026-11-30, second update; noted beside the coating, not
used to exclude it; details in the findings below and `research/coating_requirements.md`):
- Specular: smooth silver Teflon is about 90 percent specular, against the ISS limit of
  10 percent specular reflectivity (SSP 57003 paragraph 3.4.3). It needs agreement from
  NASA through Aegis.
- Adhesive: the 3M 966 adhesive is rated -40 C (3M) to -60 C (Sheldahl), against colder
  predicted temperatures. It needs a cold-soak coupon test.
- Flammability thickness (10 mil only): the 10 mil tape is 0.31 mm with adhesive, against
  a 0.25 mm allowance (NASA-STD-6016C 4.2.1.1 g, as cited in `coating_requirements.md`).
  The 5 mil tape is below it.

Adhesive temperature finding (silver Teflon tapes, both thicknesses; VERIFIED in
`coating_values_check.md` section 4):
- 3M 966 data sheet: "Low Temperature Service: -40 F (-40 C)". This is a service rating,
  not a tested failure point.
- Sheldahl rates the assembled tape with 966 at -60 to 120 C continuous and -185 to 230 C
  intermittent; footnote: "Zero peel strength of acrylic pressure sensitive adhesive is at
  about -45 C"; the rating is "independent of film thickness" ([RB] p.67).
- Test record: 5 mil tape with 966 on aluminum delaminated in the first liquid-nitrogen
  immersion (thermal shock, [CR81]); 5 mil tape with a different 3M acrylic (467) stayed
  bonded through slow vacuum cycles to -136 C ([G74]). No source covers a slow two-week
  soak at -60 to -100 C with 966.
- Model flag: "3M service rating -40 C; Sheldahl continuous -60 C; untested for this use
  below -45 C". A coupon test is needed before relying on tape colder than that. A 10 mil
  film carries about twice the edge peel load of 5 mil (ASSUMED, elementary mechanics).

Specular finding:
- Requirement wording (VERIFIED, re-opened 2026-11-30, Proposer's Guide GSFC 420-01-09,
  section 3.1.3): "External payload surfaces with a view to any ISS or other external
  payload surface shall have a specular reflectivity of 10% or less (SSP 57003, Revision
  H, Section 3.4.3)." Whether Aegis flows it down to this payload: OPEN.
- Smooth silver Teflon is about 90 percent specular; embossed about 15 percent ([CR81],
  VERIFIED in the check); both exceed 10 percent as written. AZ-93 is "Nonspecular white"
  ([AZ]). The model treats all surfaces as diffuse; for the payload's own node
  temperatures the error is small, for glint onto the lenses, the cavity or neighbours it
  is not modelled (ASSUMED reasoning, `coating_values_check.md` section 5).
- Static dissipation: if conductive surfaces are required (OPEN), the ITO silver Teflon
  tape has a <= 0.14 (5 mil) or <= 0.15 (10 mil) and is rated only to -75 C intermittent
  ([RB], VERIFIED in the check).

Table B. Uncoated (fixed-finish) surfaces (model values; source
`research/uncoated_surface_optics.md`, accepted by the owner, GIVEN 2026-11-30; no BOL /
EOL split):

| Surface | Finish as found | a | eH | Range a / eH | Tag, source |
|---|---|---|---|---|---|
| Visible lens front (#15-521) | optical glass, 425 to 675 nm BBAR, recessed in M46 x 0.75 thread | 0.90 (effective) | 0.84 | 0.80-0.95 / 0.78-0.88 | a DERIVED: the model treats the front as opaque, sunlight that passes the glass is absorbed in the black lens and camera; eH DERIVED from glass eN 0.900 x eH/eN 0.936 (VERIFIED, Lohrengel et al. 1996) |
| SWIR lens front (#23-224) | optical glass, 900 to 1700 nm BBAR | 0.85 (effective) | 0.84 | 0.75-0.95 / 0.78-0.88 | as above; more visible light is reflected by the SWIR coating |
| Visible camera body (GOX-8901C-USB) | lime-green top and sides, black front, rear and base (datasheet photos) | 0.65 | 0.81 | 0.45-0.90 / 0.76-0.86 | finish type ASSUMED (anodize or paint not published); values from GSFC green and black anodize (Kauder NASA/TP-2005-212792, VERIFIED in the note) |
| SWIR camera body (Phoenix 5) | black housing plates, PCB edges, rear connector board | 0.85 | 0.83 | 0.65-0.94 / 0.75-0.87 | finish type ASSUMED; black anodize basis (Kauder) |
| Jetson outward face (populated board, conformal coat not selected) | solder mask, components, connectors | 0.80 | 0.85 | 0.55-0.95 / 0.70-0.90 | ASSUMED; mask colour and coat unknown; sweep a |
| Motor face | not researched | 0.85 | 0.83 | - | ASSUMED (black anodize), as in `design/DESIGN.md` 4.2 |
| Thermal straps, bare copper | bare OFHC copper | 0.30 | 0.03 | 0.30-0.32 (tarnished 0.55) / 0.02-0.04 | from the earlier 8A.1 table (reference list below) |

- Old placeholders (superseded): lens front 0.05 / 0.88; camera bodies and Jetson board
  0.70 / 0.855. The lens absorptance is the change that matters: 0.05 dropped about 85
  percent of the absorbed solar and albedo load on the lens front. For a cold-case
  sensitivity the lens a may be swept down to 0.05.

Reference list of other finishes (NOT A CANDIDATE; earlier 8A.1 values, a then e, e
normal or untyped):
- Clear sulfuric anodize: a 0.27 to 0.70, darkens +0.01 to +0.06 early; e 0.67 to 0.88.
  Not a candidate.
- Black anodize on 6061: a 0.70 nominal, 0.70 to 0.90; e 0.82 to 0.89. Not a candidate.
- Polished aluminum: 0.14 / 0.03. Not a candidate.
- Chromate conversion coat: 0.24 to 0.50 / 0.04 to 0.14. Not a candidate.
- Vapor-deposited aluminum tape: 0.08 to 0.20 / 0.02 to 0.04. Not a candidate.
- Electroless nickel: 0.39 to 0.42 / 0.07 to 0.09. Not a candidate.
- Bare copper: 0.30 to 0.32, tarnished 0.55 / 0.02 to 0.04. Not a coating candidate;
  used as the fixed strap finish in table B.
- Earlier candidate rows, superseded by table A: AZ-93 0.15 -> 0.16 (high 0.18), e 0.91
  (low 0.87); silver Teflon 10 mil 0.09 -> up to 0.11, e 0.85 (low 0.80); silver Teflon
  5 mil 0.08 -> up to 0.10, e 0.78 (low 0.74).

### 8A.2 Environment (h = 410 km)
- Earth view factor: 0.891 nadir-facing, 0.294 side-facing, 0 zenith-facing (VERIFIED by
  two independent derivations). Re-checked 2026-11-30 with the closed forms (Earth sphere
  at R_E + 30 km): 0.8912 / 0.2939 at 410 km.
- Eclipse: 36.1 / 34.5 / 24.4 / 0 min at beta 0 / 30 / 60 / 75 deg. Full sun above about
  70 deg; do not use beta = 70 as a test point. CORRECTED 2026-11-30 (DERIVED): those are
  the 400 km values. At h = 410 km: 36.1 / 34.4 / 24.1 / 0 min (fractions 0.389 / 0.371 /
  0.260 / 0); full sun above 69.98 deg; period 92.77 min.
- Positive beta: the PORT face is sunlit all orbit in +XVV; starboard is shaded.
  (2026-12-01: at Site 3 the ELC wall on the port side shades the port face; section 3.1.)
- Solar constant 1414 / 1367 / 1322 W/m^2 (hot / nominal / cold). Albedo and Earth infrared
  pairs from NASA/TM-2001-211221 are tabulated in `research/orbital_heating.md`; a few
  digits await a clean copy (effect about 1 K). Check 2026-11-30: solar constants VERIFIED
  (TM section 3.1, NTRS PDF opened). The Table 4.2.3-2 rows (medium inclination) read from
  the same PDF text layer equal the note's table in every row, for example 90 min cold
  0.16/239, 0.19/218, 0.30/200 and hot 0.31/204, 0.26/257, 0.22/274; mean 0.22 / 234.
  This is the same OCR layer, so the clean-copy check is still open.
- For comparison, the ELC environment table in the Proposer's Guide (Table 3.1.3-1,
  VERIFIED): cold 1321 W/m^2, albedo 0.2, OLR 206 W/m^2 at 500 km; hot 1423 W/m^2, 0.4,
  286 W/m^2 at 278 km. Not used; it is an unpaired envelope.
- Albedo on side faces must be integrated over the visible Earth. The sub-satellite
  shortcut is wrong by up to 66 percent at high beta.
- +XVV is flown about 95 percent of the time. Check -XVV and YVV as variants.
- Unpowered free-space reference temperature: -78 to -100 C for white or silver finishes;
  -90 to -103 C for any finish with no direct Sun. (Check 2026-11-30: the no-Sun range
  holds for the high-emittance finishes, -94 to -103 C; the low-emittance placeholders give
  -86 and -64 C, `research/orbital_heating.md` 6.2. These values use the old normal
  emittances 0.91 / 0.80, not table A of 8A.1.) Real hardware is probably 10 to 40 K
  warmer (tray conduction, station infrared), but this is not a bound.

### 8A.3 Conduction
- Camera strap end to end with bolted ends: 0.08 / 0.13 / 0.18 W/K if the 0.2 W/K rating
  excludes the end joints. (The TAI catalog states that its predictions include interface
  losses with a TIM such as graphite or indium foil, VERIFIED, section 4. So 0.2 W/K is
  the end-to-end value with a TIM at both ends; the 0.08 / 0.13 / 0.18 W/K set applies only
  to ends bolted without a TIM.) NOT APPLICABLE (GIVEN 2026-11-30, second update): the
  strap ends use indium, so the model uses 0.2 W/K end to end (section 4).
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
- Mount joint, payload to PC (2026-12-01): 0.10 W/K with payload isolators (ASSUMED,
  bracket 0.03 to 0.20 W/K); bare joint 0.84 W/K with 4 bolts. Values and basis in 8A.4
  and `research/pc_mount_and_deck.md`.

### 8A.4 Facility
- ELC-3 is on the zenith side of truss segment P3, next to the port solar array joint.
  (Check 2026-11-30: Proposer's Guide section 3.1, opened: "ELC3 is port zenith"
  (VERIFIED). "Next to the port solar array joint" is DERIVED from the truss order in
  `research/facility_boundary.md`, not stated in an opened source.)
- ELC requirement: a payload "must not use the ELC as a heat sink" (VERIFIED wording;
  applies at facility level, flow-down to this payload is OPEN). Model the mounting plate
  as a payload node with a swept conductance to a facility node, and report the heat flow
  into the facility. ANSWERED 2026-12-01 (GIVEN 2026-12-01, Aegis; section 2.4, answer 1):
  Aegis levies on experiments the requirement to have their own thermal management. There
  is no limit in watts; "a few Watts" has not been a problem. The tool reports q_mount.
- Site 3 (GIVEN 2026-12-01, Aegis; VERIFIED in the Proposer's Guide as the inboard site
  PFAP3, section 8.2). Slot N3, ASSUMED to be the ram end of the nadir face.
- Facility 1.168 x 0.864 x 0.965 m [46 x 34 x 38 in] (GIVEN 2026-12-01, Aegis); axes in
  section 3.2. Model surface `facility_underside`: x -0.72 to 0.144 m, y -0.7225 to
  0.2425 m, z -0.144 m (ASSUMED; was x -0.56 to 0.56 m, y -0.2425 to 0.3225 m).
- PC deck (GIVEN 2026-12-01, Aegis): 6061-T651, clear sulfuric anodize (MIL-A-8625 Type II
  Class 1) over a MIL-DTL-5541 Class 3 conversion coat. Model optics `finishes.pc_plate`:
  a 0.45 (0.35 to 0.55), eH 0.79 (0.62 to 0.85) for aged clear anodize (DERIVED; was
  0.40 / 0.10, read as a chromate conversion coat).
- Mount joint (GIVEN 2026-12-01, Aegis: A286 bolts into 18-8 helicoils, holes alodined, no
  insulation). DERIVED, `research/pc_mount_and_deck.md`:
  - Bare #8-32 joint on the anodized deck: 0.21 W/K per bolt (0.057 to 0.51); 0.84 W/K
    with 4 bolts (0.23 to 2.0); 1.9 W/K with 9 bolts (0.51 to 4.6).
  - With G10 washers: 0.017 W/K per bolt (0.007 to 0.031); 0.07 W/K with 4 bolts, 0.10 W/K
    with 6. Ultem: 0.04 / 0.06 W/K with 4 / 6 bolts. Titanium washers do not isolate
    (0.4 to 0.6 W/K).
  - Radiation across the joint: 0.007 W/K (bare plate underside), 0.023 W/K
    (conversion-coated), 0.12 W/K (anodized underside).
  - Model `mount` 0.10 W/K (ASSUMED; payload isolators, owner decision), bracket 0.03 to
    0.20 W/K (was 0.05 W/K, bracket 0.05 to 5 W/K, "isolating washers on the carrier").
- Facility node temperature for sensitivity: -20 / +15 / +45 C. Baseline is the GIVEN
  0 to 30 C. SUPERSEDED (GIVEN 2026-11-30, second update): the 0 to 30 C is NOT USED. The
  model's environment file assumes a carrier temperature of +45 C hot / -35 C cold
  (ASSUMED, from the MISSE-16 carrier extremes -34.3 / +44.8 C, section 8.2) until Aegis
  supplies a design range (section 2.2). SUPERSEDED (GIVEN 2026-12-01): Aegis cannot supply
  a range (section 2.4, answer 4); +45 / -35 C stays ASSUMED.
- The on-facility cold extreme is the sun-blocked high-beta case.
- Past transfer trays were outside about 2.5 to 7 days.
- Station blockage fractions per face are guesses; treat as a sweep.

### 8A.5 Heat pipes
- Only copper-water is worth carrying. Water: about 101 kPa at 100 C, 232 kPa at 125 C.
  Sealed-container class limits: 304 kPa maximum design pressure, 152 kPa before proof or
  burst evidence is needed; pressure vessel above 690 kPa or 19,307 J (VERIFIED).
  Check 2026-11-30: water saturation pressure (IAPWS-IF97) 101.4 kPa at 100 C and
  232.2 kPa at 125 C (DERIVED, confirmed). NASA-STD-5019A with Change 4 (revalidated
  2025-09-05, standards.nasa.gov, opened): pressure vessel at stored energy of 19,307 J
  "or greater", MDP greater than 690 kPa, or a fluid above 103 kPa that creates a
  catastrophic hazard; sealed container MDP 152 kPa or less needs nothing more, above
  152 kPa up to 304 kPa needs burst margin or a proof test, above 304 kPa not allowed
  (VERIFIED, items g, h, i).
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
  ANSWERED 2026-12-01: ELC-3 Site 3, nadir slot N3 (section 2.4, answers 5 and 6).
- Exact TAI CuTS strap model, to confirm the 0.2 W/K rating and what it includes.
  (What it includes is answered: indium at the ends, so the rating applies end to end,
  GIVEN 2026-11-30. The exact model is still open.)
- (2026-12-01) Ask the TAMU SPIRIT program to show document EC-4833 (CUI polar plots). Do
  not copy its content here; enter only the derived regions, after clearance (section 2.4).
- (2026-12-01) Design the isolators at the PC interface: material, washer size, bolt count
  and torque. State the finish of the mounting plate underside (it sets the radiation
  across the joint, 0.007 to 0.12 W/K, section 8A.4).
- (2026-12-01) Decide on a half turn of the payload on the carrier (Jetson on the open
  starboard side, section 3.1) after EC-4833 is seen.

Temperature-limit cells with no value (section 5.3, table 5.3-1; added 2026-11-30):
- Motor: survival hot and maximum rate of change (no datasheet; part number not given).
- EPS: all four limits and the rate (no datasheet; part number not given).
- Jetson: survival cold and hot (NVIDIA publishes none for the kit; the module storage
  range is in the current module data sheet DS-11105-001 v1.7, not opened), rate of change
  (none found), and the earlier "about 80 C at the cooled surface" (not found).
- Lenses: operating cold and hot (the manufacturer publishes none; "closer to 20 C is
  ideal"). The lens cold test is planned.
- Cameras: maximum rate of change (not published).

Waiting for Aegis (GIVEN 2026-11-30: Aegis answers are not available yet; the model works
with assumed values until then; status of each line as of 2026-12-01, section 2.4):
- Design temperature range of the carrier (mounting) surface. Until then the model uses
  the ASSUMED +45 C hot / -35 C cold (section 2.2); the 0 to 30 C estimate is not used.
  NOT AVAILABLE (answer 4): Aegis cannot share the ISS thermal model; +45 / -35 C stays
  ASSUMED.
- Status of the -46 C to +55 C design recommendation (the owner is working with Aegis).
  ANSWERED IN PART (answer 4): "passively withstand -46 to +50 C"; +50 or +55 C: below.
- Agreement from NASA, through Aegis, for a specular surface (silver Teflon, about 90
  percent specular against the 10 percent limit). Still open.
- Whether the ELC heat-sink restriction, a static-dissipation requirement and the
  materials requirements flow down to this payload (section 8A.1, 8A.4). Heat-sink rule
  ANSWERED (answer 1): levied on experiments, no limit in watts. Static dissipation and
  materials: still open.
- Facility surroundings: view blockage per direction and the controlled temperature of
  the facility surface (sections 2.2, 8A.4; questions in `research/zenith_view.md` and
  `research/coating_requirements.md`). Site, slot and dimensions ANSWERED (answers 5, 6);
  polar plots only in the CUI document EC-4833 (answer 7, owner action above); controlled
  temperature NOT AVAILABLE (answer 4).

Waiting for Aegis (added 2026-12-01):
- Which physical end of the nadir face N3 is (the model ASSUMES the ram end), and what
  slots N1 and N2 hold.
- Which of 46 in and 34 in lies along ram-wake (the model ASSUMES 34 in, 0.864 m).
- Deck thickness, anodize thickness and seal.
- Bolt torque of the PC interface bolts.
- The conductance of the DRRM.
- Whether +50 C (answer 4) or +55 C (QRG 2.1.7) is meant.

## 10. Research notes index

- `research/orbital_heating.md` -- per-face environmental heat load against beta.
- `research/conduction_network.md` -- conductances, capacitances, proposed node list.
- `research/facility_boundary.md` -- ELC-3 surroundings, facility interface, transfer.
- `research/coatings_and_passive_options.md` -- finishes and passive options.
- `research/heat_pipes.md` -- heat pipe options and safety.
- `research/reviews/` -- independent checks of the notes above. Read the review before
  trusting a number from the matching notes file.
- `research/coating_values_check.md` -- check of AZ-93, silver Teflon 10 mil and 5 mil
  against primary sources: BOL and 6-month absorptance, hemispherical emittance, adhesive
  temperature, specular limit (source of table A in 8A.1).
- `research/uncoated_surface_optics.md` -- datasheet findings for the five components and
  absorptance / emittance of the uncoated surfaces (source of table B in 8A.1 and of the
  section 5 cross-check).
- `research/coating_requirements.md` -- requirements that limit the choice of coating (the
  10 percent specular limit of SSP 57003, flammability, outgassing, charge dissipation,
  low-temperature adhesion), a coating matrix, the viable set and questions for Aegis.
- `research/zenith_view.md` -- what the payload sees on its mount side on the facility
  (payload carrier plate, facility underside, ELC deck), view factors per face, the cost of
  the earlier whole-hemisphere approximation, and questions for Aegis.
- `research/pc_mount_and_deck.md` -- mount joint with and without isolators, PC deck
  optics, check of the MIL-DTL-5541 and MIL-A-8625 specifications (source of the 2026-12-01
  `mount` and `finishes.pc_plate` values).
- `research/site3_geometry.md` -- ELC-3 Site 3 evidence, the three sky regions, facility
  dimensions and slot N3, what stays unknown (source of the 2026-12-01 `sky` and
  `facility_underside` values).

## 11. Change log (2026-11-30 update)

Scope: datasheet values for the five components, the owner's decisions of 2026-11-30, and
a check of the other numbers. Only this file was changed. "Opened" means the page or PDF
was fetched and read in this update; values carried from a research note are marked so.

### 11.1 Changes

| Section | Was | Is now | Why | Source |
|---|---|---|---|---|
| 1 | Candidates AZ-93, silver Teflon, regular anodize, for the kickplates | AZ-93, silver Teflon 10 mil, silver Teflon 5 mil; one coating on all exposed surfaces except lens fronts, Jetson, camera bodies, straps, motor face. Old line kept, marked SUPERSEDED | Owner decision | GIVEN 2026-11-30 |
| 2 | (no statement) | Three environments: on-facility, transfer, worksite; BOL coating values off-facility, EOL (6 months) on-facility | Owner decision | GIVEN 2026-11-30 |
| 2.3 | -46 to +55 C as an Aegis guideline | Same, plus the guide text: a requirement to withstand -46 to +55 C unpowered | Source opened | QRG Fall 2026, 2.1.7 |
| 3.2 | Carrier plate SNIPPET 0.45 x 0.24 m, 0.254 m, 20 kg | Kept as history; PC payload volume 0.381 x 0.2032 x 0.2286 m, 10 kg, #8-32 holes on 3 x 2 in (VERIFIED) | Source opened | QRG 2.1.5, Fig. 13 |
| 4 | Strap rating, owner belief that 0.2 W/K is between end fittings | Note added: TAI predictions include interface losses with a TIM; catalog values bracket 0.2 W/K at 0.125 m | Source opened | TAI CuTS Catalog 2022, p.3 to 5 |
| 5.0 | (none) | Manufacturer and part number per component and the source actually opened | Task | [D1] to [D5] |
| 5.1 | Masses only | Datasheet column: visible camera 62 g, SWIR camera 32 g (core), SWIR lens 107 g; visible lens and Jetson not published. GIVEN masses unchanged | Datasheets | [D2], [D3], [D4] |
| 5.1A | (none) | Outer dimensions of all five components | Datasheets | [D1] to [D5] |
| 5.2 | Budgets only | Datasheet column beside the unchanged budgets: Jetson 7 to 25 W; visible camera 4.2 / 4.35 W typical; SWIR core 1.6 to 2.0 W, interface board not published; PC limit 60 W, 2 sources, 4.6 to 35 V, 2 A each | Datasheets, guide | [D3], [D4], [D5], QRG 2.2.1 |
| 5.3 | SWIR camera hot operating 85 C (GIVEN) | 71 C (VERIFIED, operating max); 85 C is the storage max | Datasheet | [D4] |
| 5.3 | SWIR camera minimum turn-on -20 C (GIVEN) | -40 C (VERIFIED, operating min); -20 C kept visible | Datasheet; task rule to use the datasheet limit | [D4] |
| 5.3 | SWIR camera cold survival -50 C (GIVEN) | -50 C, now VERIFIED (storage min) | Datasheet | [D4] |
| 5.3 | Visible camera -25 / -5 / 45 C (GIVEN) | Same values, VERIFIED (storage min, operating min, operating max); storage max +60 C added | Datasheet | [D3] |
| 5.3 | SWIR lens -20 / -20 / 60 C (GIVEN) | Survival -20 and hot 60 VERIFIED as storage -20 / +60; operating range not published | Datasheet | [D2] |
| 5.3 | Visible lens -20 / -20 / 60 C (GIVEN) | Unchanged; datasheet publishes none | Datasheet checked | [D1] |
| 5.3 | Jetson 90 C at die (GIVEN) | 90 C VERIFIED (Tj max); Tj min -25 C; kit ambient 0 to 35 C noted; storage not published | Datasheet, forum | [D5] |
| 5.3 | Columns: survival, turn-on, hot operating | Added datasheet operating min / max, storage min / max, limit for the model | Task | - |
| 6 | "Coating per face may differ" | Kept, marked SUPERSEDED by one coating; "multilayer insulation still avoided" added | Owner decision | GIVEN 2026-11-30 |
| 7 | 354 K (81 C) / 297 K (24 C) from 0.0626 m^2 | Kept; current-area values 351 K (77 C) / 295 K (22 C) added | Area superseded in 3.3 | DERIVED |
| 7 | 5.5 kJ/K | Kept, marked SUPERSEDED by 4.8 kJ/K (8A.3) | Two values for one quantity | 8A.3 |
| 7 | -60 C AZ-93 / silver; -25 to -55 C anodize | Marked SUPERSEDED by 8A.2; anodize not a candidate | Consistency | 8A.2 |
| 8.1 | Beta -75 to +75 SNIPPET | VERIFIED, with the allowed YVV and ZVV ranges | Source opened | Proposer's Guide Table 3.1.3-2 |
| 8.1 | Solar constant 1414 to 1422 / 1315 to 1322 SNIPPET | SUPERSEDED: 1414 / 1367 / 1322 W/m^2 VERIFIED, +/-5 W/m^2 optional | Source opened | TM-2001-211221 sec. 3.1 |
| 8.1 | Albedo 0.25 / 0.30 / 0.35; OLR about 241 | SUPERSEDED: TM paired values (8A.2); mean 0.22 / 234 W/m^2 | Source opened | TM Table 4.2.3-2 |
| 8.2 | Carriers up to 50 W at 28 VDC | SUPERSEDED for this facility: SC 50 W, PC 60 W, 4.6 to 35 V, 2 A per source, 3 carriers per side, 12 in total | Source opened | QRG 1.2, 2.2.1 |
| 8.2 | MISSE-16 about -34 to +45 C, SNIPPET | VERIFIED -34.3 C (Dec 2022, wake, swing side) to +44.8 C (Oct 2022, zenith, swing side); 173 to 193 d | Source opened | NTRS 20230014023 full text |
| 8.3 | Coating table | Marked SUPERSEDED by 8A.1 | Consistency | - |
| 8.4 | Material values | Check notes added; Al 6061-T6 152 W/m/K noted as low sensitivity | Sources opened | Engineering ToolBox; Wikipedia |
| 8.5 | Typical component values | Marked SUPERSEDED by section 5 | Consistency | - |
| 8A.1 | Old finish table (normal emittances, start then 6 months) | Table A (BOL a, 6-month a, eH per coating), adhesive and specular findings, table B (uncoated surfaces), reference list marked "not a candidate" | Owner decision and accepted research | `coating_values_check.md`, `uncoated_surface_optics.md` |
| 8A.1 | AZ-93 e 0.91; 10 mil e 0.85; 5 mil e 0.78 | eH 0.87 / 0.81 / 0.76 | Model needs hemispherical values | `coating_values_check.md` |
| 8A.1 | 10 mil a 0.09 -> up to 0.11; 5 mil 0.08 -> up to 0.10 | BOL 0.08 / 0.075; EOL 0.10 / 0.09 | Owner-accepted values | `coating_values_check.md` |
| 8A.1 | Lens front 0.05 / 0.88; camera bodies and Jetson board 0.70 / 0.855 | Visible lens 0.90 / 0.84; SWIR lens 0.85 / 0.84; JAI 0.65 / 0.81; Attollo 0.85 / 0.83; Jetson face 0.80 / 0.85; motor face 0.85 / 0.83 (ASSUMED) | Owner-accepted values | `uncoated_surface_optics.md`; `design/DESIGN.md` 4.2 |
| 8A.2 | Eclipse 36.1 / 34.5 / 24.4 / 0 min "at h = 410 km" | 36.1 / 34.4 / 24.1 / 0 min at 410 km (old values are the 400 km row) | Arithmetic | DERIVED, matches `research/reviews/orbital_heating_review.md` item 2 |
| 8A.2 | "-90 to -103 C for any finish with no direct Sun" | Kept; note that it holds for high-emittance finishes only and uses the old emittances | Consistency with the source table | `orbital_heating.md` 6.2 |
| 8A.2 | Pairs "await a clean copy" | Solar constants VERIFIED; pair digits re-read from the same text layer, equal | Source opened | TM-2001-211221 |
| 8A.3 | Strap 0.08 / 0.13 / 0.18 W/K if rating excludes ends | Note: catalog rating includes ends with a TIM; the set applies to ends without a TIM | Source opened | TAI CuTS Catalog 2022 p.3 |
| 8A.4 | ELC-3 location | "ELC3 is port zenith" VERIFIED; "next to the SARJ" DERIVED | Source opened | Proposer's Guide 3.1 |
| 8A.5 | Pressure and class thresholds | Re-derived and re-read; confirmed | Arithmetic, source opened | IAPWS-IF97; NASA-STD-5019A Change 4 |
| 10 | Index | Added `coating_values_check.md`, `uncoated_surface_optics.md` | Task | - |

### 11.2 Checked and confirmed

| Number | How checked |
|---|---|
| Battery 4 Wh = 14.4 kJ; 12 / 24 mW over 14 / 7 d | Arithmetic (11.9 / 23.8 mW) |
| Radiating area 0.06485 m^2 (old 0.0626 m^2) | Arithmetic |
| Kickplate 0.0300 m^2, backstop 0.01875 m^2, kickplate mass 1.01 kg at 2700 kg/m^3 | Arithmetic |
| Lumped heat capacity 5.5 kJ/K (5.49) | Arithmetic |
| 354 K / 297 K for 50 / 25 W from 0.0626 m^2, e 0.9 | Arithmetic (353.7 / 297.4 K) |
| 10 W / 0.2 W/K = 50 K | Arithmetic |
| Period about 92.8 min | Kepler: 92.56 / 92.77 / 92.97 min at 400 / 410 / 420 km |
| Eclipse fraction about 0.39 at beta 0, 420 km | Formula: 0.3875 |
| Full sun above about 70 deg | 70.22 / 69.98 / 69.75 deg at 400 / 410 / 420 km |
| Earth view factor 0.891 nadir, 0.294 side, 0 zenith | Closed forms at 410 km, sphere R_E + 30 km: 0.8912, 0.2939 |
| Beta range -75 to +75 deg; YVV and ZVV limits | Proposer's Guide Table 3.1.3-2, opened |
| +XVV about 95 percent of flight time | Proposer's Guide, opened ("95% of Flight Time") |
| Solar constant 1414 / 1367 / 1322 W/m^2 | TM-2001-211221 section 3.1, opened |
| Albedo / OLR pairs, mean 0.22 / 234 | TM Table 4.2.3-2, same OCR text layer as the note |
| MISSE-16 -34.3 / +44.8 C | NTRS 20230014023 full text, opened |
| ELC-3 "port zenith" | Proposer's Guide 3.1, opened |
| "Must not use the ELC as a heat sink" wording | Proposer's Guide 3.1.3, opened |
| 10 percent specular reflectivity wording | Proposer's Guide 3.1.3, opened |
| Space sink 3 K | Proposer's Guide 3.1.3, opened |
| Aegis -46 to +55 C | QRG 2.1.7, opened (worded there as a requirement on unpowered hardware; the owner treats it as a design recommendation, GIVEN 2026-11-30, section 2.3) |
| 3 carriers per side, 12 carriers | QRG 1.2, opened |
| Water 101 kPa at 100 C, 232 kPa at 125 C | IAPWS-IF97 |
| 152 / 304 / 690 kPa, 19,307 J | NASA-STD-5019A Change 4, opened |
| 304 stainless 14.4 W/m/K; copper 390 to 401 W/m/K | Engineering ToolBox, opened |
| Al 6061 specific heat 896 J/kg/K | Wikipedia 897 J/kg/K (secondary) |
| Strap 0.2 W/K at 300 K over 0.125 m is a catalog-class value | TAI CuTS Catalog 2022 tables, opened |
| SWIR lens 0.109 kg (107 g); visible camera 0.065 kg (62 g); SWIR camera 0.035 kg (32 g core) | Datasheets [D2], [D3], [D4] |
| Visible camera limits -25 / -5 / 45 C | Datasheet [D3] |
| SWIR camera cold survival -50 C; no cooler ("uncooled imaging") | Datasheet [D4] |
| Jetson 25 W maximum; 90 C at die | [D5] kit datasheet "7W-25W"; DS-11105-001 v0.1 Tj max 90 C. (Second update: 90 C is the preliminary v0.1 value; TDG v1.5 gives 99 C maximum operating and 105 C shutdown, section 5.3 note 2) |
| PC limits (60 W, 10 kg, volume) hold the 50 W, 6.1 kg, 0.200 x 0.150 x 0.150 m payload | Arithmetic against QRG 2.1.5, 2.2.1 |

### 11.3 Could not be checked

| Number | What would close it |
|---|---|
| Visible lens mass 0.260 kg and limits -20 / -20 / 60 C | Not published for #15-521; ask Edmund support; weigh the lens. (Limits answered 2026-11-30 by the owner: manufacturer survival -20 to +70 C, no operating range; mass still open) |
| SWIR lens operating range | Edmund asks users to contact support; ask them |
| Jetson mass (was 0.400 kg) | Third update: NVIDIA kit weight 0.175 kg adopted by the owner; whether it includes the heatsink and fan is not stated, so weigh the flight hardware |
| Jetson storage temperature; kit 0 to 35 C (from a forum quote) | Open the Jetson Orin Nano Developer Kit Carrier Board Specification (SP-11324) and the current module data sheet from the NVIDIA download center. (Second update: SP-11324-001_v1.3 opened, kit 0 to 35 C VERIFIED, no storage value; module data sheet v1.7 still not opened, needs an NVIDIA login) |
| Jetson cooled-surface limit about 80 C | Thermal Design Guide TDG-11127-001 (not opened). (Second update: v1.5 opened; no 80 C surface value in it; still not checkable) |
| SWIR camera interface (personality) board power, mass, size | Ask Attollo; measure input current on the bench |
| Motor and EPS masses, power, limits | No part numbers given |
| Al 6061-T6 167 W/m/K | MatWeb / ASM refused the connection; a handbook copy |
| TM-2001-211221 pair digits | Only the OCR text layer was read; a clean scan |
| ISS National Lab "50 W at 28 VDC" (superseded) | Not re-opened; not needed |
| MISSE carrier plate SNIPPET 0.45 x 0.24 m, 20 kg | Not opened; superseded by the QRG limits for this payload |
| Transfer-tray history 2.5 to 7 d; station blockage; facility node -20 / +15 / +45 C; station temperatures | From the research reviews, not re-opened here |
| Coating values in 8A.1 table A, adhesive and specular evidence (except [PG] wording) | Opened in `coating_values_check.md`, not re-opened here; open items there (AZ-93 eH, Sheldahl 10 mil row, 966 soak test) |
| Uncoated surface values in 8A.1 table B | Finish types ASSUMED; measure with a portable emissometer and solar reflectometer |
| Bolt, bearing, thread, motor-path and lens-to-camera conductances (8A.3) | ASSUMED ranges; test or vendor data |
| Heat pipe frozen and on conductances (8A.5) | From the heat pipe notes and review; vendor data |
| Mounting surface 0 to 30 C (GIVEN) | Ask Aegis for the sensor location and data (section 9). (Second update: NOT USED, set aside by the owner; the model uses the ASSUMED +45 / -35 C, section 2.2) |

### 11.4 Questions for the owner

| # | GIVEN statement | What a source says | Source | Status (second update) |
|---|---|---|---|---|
| 1 | "The -20 C lens limit is the datasheet value" (5.3) | True for the SWIR lens (storage -20 to +60 C). The visible lens #15-521 page and spec sheet publish no temperature limit. Where does the visible lens -20 / 60 C come from? | [D1], [D2] | ANSWERED 2026-11-30: the manufacturer rates the visible lens -20 C to +70 C for survival (GIVEN); survival hot is 70 C (was 60 C). No operating range is given (table 5.3-1) |
| 2 | SWIR lens "hot operating 60 C" | 60 C is published as a storage maximum; no operating range is published | [D2] | ANSWERED 2026-11-30: the manufacturer gives no operating temperature for either lens, only that closer to 20 C is ideal; 60 C is the SWIR lens survival hot (storage maximum); ramp limit 2 C/min for both lenses (GIVEN) |
| 3 | SWIR camera minimum turn-on -20 C | Datasheet operating minimum is -40 C. The table now uses -40 C as instructed; keep -20 C if it was meant as a margin | [D4] | ANSWERED 2026-11-30: use the datasheet value; operating cold -40 C (no -20 C margin asked for) |
| 4 | Jetson minimum turn-on -20 C | The module Tj minimum is -25 C, but NVIDIA's forum quotes a developer-kit operating range of 0 to 35 C (ambient). Which document governs the kit as flown? | [D5] | ANSWERED 2026-11-30: use NVIDIA's published information for the Jetson Orin Nano Super Developer Kit. Researched: kit operating 0 to 35 C (SP-11324-001_v1.3, VERIFIED) is in the table; module Tj and SoC limits in 5.3 note 2. Survival limits are not published for the kit |
| 5 | Aegis -46 to +55 C is a "guideline; most experiments stayed inside it" (2.3) | The Fall 2026 guide states it as a requirement: all experiments "must be capable of withstanding" -46 to +55 C unpowered. Lenses (-20 C), visible camera (-25 C storage) and motor (-30 C) are rated warmer than -46 C | QRG 2.1.7 | ANSWERED 2026-11-30: a design recommendation from Aegis, not a hard requirement; the owner is working with Aegis on it (section 2.3). 2026-12-01: Aegis quotes -46 to +50 C as its usual means of compliance; the owner states it is for design, not a boundary temperature; +50 or +55 C waits for Aegis (sections 2.3, 2.4) |
| 6 | Mounting surface 0 to 30 C (Aegis estimate) | MISSE-16 on MISSE-FF measured -34.3 to +44.8 C on carrier swing sides (mount sides about -17 to +43 C per `research/facility_boundary.md`). Different facility and ELC; confirm what the 0 to 30 C sensor measured | NTRS 20230014023 | ANSWERED IN PART 2026-11-30: the owner does not consider 0 to 30 C reliable; it is not used. The model assumes +45 C hot / -35 C cold (ASSUMED, MISSE-16). OPEN: the design range from Aegis. 2026-12-01: Aegis cannot supply a range (section 2.4, answer 4); +45 / -35 C stays ASSUMED; no longer waits for Aegis |
| 7 | Facility power "about 50 W" for this payload (2.2) | The PC limit is 60 W shared by all experiments on the carrier, two sources of at most 2 A each. Is the payload alone on its PC, and at what voltage does the EPS take power? | QRG 2.2.1 | ANSWERED IN PART 2026-11-30: the payload does not share the carrier's 60 W with any other experiment. OPEN: the voltage at which the EPS takes power |
| 8 | Strap rating "overall value between the end fittings" (4) | The TAI catalog rating assumes a TIM at both ends. Will the ends have a TIM (graphite or indium foil)? | TAI CuTS Catalog 2022 p.3 | ANSWERED 2026-11-30: indium at the strap ends; 0.2 W/K applies end to end; the dry-end set 0.08 / 0.13 / 0.18 W/K is not applicable |

## 11A. Change log (2026-11-30, second update)

Scope: the owner's review of the first update (four temperature limits per item) and the
owner's statements of 2026-11-30 (GIVEN). Only this file was changed. NVIDIA documents
marked "opened" were fetched and read in this update: [D5a] carrier board specification
SP-11324-001_v1.3 and [D5b] thermal design guide TDG-11127-001_v1.5 from the NVIDIA
download server; [D5c] module data sheet v0.1 (re-opened); [D5d] Jetson Linux Developer
Guide r36.4 thermal table; forum threads 370802, 374400, 371988, 350485; developer kit user
guide pages (no temperature); kit datasheet 3575392 (no temperature). Not opened: module
data sheet DS-11105-001 v1.7 (login needed; distributor copy timed out).

| Section | Was | Is now | Why | Source |
|---|---|---|---|---|
| 1 | Candidates AZ-93, silver Teflon 10 mil, silver Teflon 5 mil | Four candidates: AZ-93, AZW/LA-II, silver Teflon 5 mil, silver Teflon 10 mil; old line marked SUPERSEDED; silver Teflon limitations noted, not exclusions | Owner statement | GIVEN 2026-11-30 |
| 2 | BOL off-facility, EOL on-facility | BOL and EOL are both inputs; the run chooses one at start, for any environment; old line marked SUPERSEDED | Owner statement | GIVEN 2026-11-30 |
| 2.2 | (none) | Payload does not share the carrier's 60 W | Owner statement | GIVEN 2026-11-30 |
| 2.2 | (none) | Design case: power removed at any time, for any duration; survival limits when off, operating cold before switch-on | Owner statement | GIVEN 2026-11-30; QRG 2.2.1 |
| 2.2 | Mounting surface 0 to 30 C (input) | Marked NOT USED; model environment file assumes carrier +45 C hot / -35 C cold (ASSUMED) until Aegis gives a range | Owner statement | GIVEN 2026-11-30; MISSE-16 extremes, section 8.2 |
| 2.3 | -46 / +55 C called a requirement (first update) | Marked SUPERSEDED: a design recommendation, not a hard requirement; owner working with Aegis | Owner statement | GIVEN 2026-11-30 |
| 4 | Strap end interface open | Indium at the strap ends; 0.2 W/K end to end; dry-end set not applicable (both straps ASSUMED) | Owner statement | GIVEN 2026-11-30; TAI CuTS Catalog p.3 |
| 5.0 | [D5] sources of the first update | Added [D5a] to [D5e] and the list of what was not opened | Task | Opened sources |
| 5.1 | Jetson mass not published by NVIDIA | Kit 0.175 kg (VERIFIED); GIVEN 0.400 kg kept as model value; difference noted | Source opened | [D5a] chapter 4, p.29 |
| 5.1A | Kit 100 x 79 x 21 mm (blog) | Added carrier 100.00 x 79.00 mm and kit datasheet 103 x 90.5 x 34.77 mm; difference not resolved | Sources opened | [D5a] p.29; kit datasheet 3575392 p.2 |
| 5.2 | PC 60 W shared by all experiments on the carrier | Note: not shared for this payload | Owner statement | GIVEN 2026-11-30 |
| 5.3 | One table: datasheet operating, datasheet storage, cold survival, minimum turn-on, hot operating, limit for the model | Table 5.3-1: survival cold, survival hot, operating cold, operating hot, rate, source per item; definitions; ordering check; table 5.3-2 with the earlier owner values; notes | Owner review | GIVEN 2026-11-30 |
| 5.3 | Visible lens -20 / -20 / 60 C (origin unknown) | Survival -20 / +70 C; operating not published (closer to 20 C ideal); rate 2 C/min | Owner statement (manufacturer) | GIVEN 2026-11-30 |
| 5.3 | SWIR lens -20 / -20 / 60 C | Survival -20 / +60 C (storage, VERIFIED); operating not published (closer to 20 C ideal); rate 2 C/min | Owner statement; datasheet | GIVEN 2026-11-30; [D2] |
| 5.3 | Visible camera -25 / -5 / 45 C | -25 / +60 survival, -5 / +45 operating (all VERIFIED) | Datasheet | [D3] |
| 5.3 | SWIR camera -50 / -40 / 71 C, 85 C storage max | -50 / +85 survival, -40 / +71 operating (all VERIFIED); -20 C margin not kept | Datasheet; owner did not ask for the margin | [D4] |
| 5.3 | Motor -30 / -20 / 70 C | Survival cold -30, operating cold -20, operating hot 70 (GIVEN); survival hot and rate not available | No datasheet | GIVEN |
| 5.3 | Jetson: not at risk / turn-on -20 / 90 C die, about 80 C surface | Operating 0 / +35 C (kit, VERIFIED); survival not published for the kit; module Tj -25 / +90 (v0.1), SoC max operating 99 C, shutdown 105 C, LPDDR5 case 85 C and throttle thresholds in note 2 | Owner asked for NVIDIA's information on the kit | [D5a], [D5b], [D5c], [D5d], forum |
| 5.3 | (none) | EPS row, all cells not available | No datasheet, no owner value | - |
| 5.3 | (none) | Silver Teflon tape row: survival -60 (3M service -40) / +120 C; operating not applicable | Item with a limit in the file | 8A.1, `coating_values_check.md` |
| 5.3 | "Cold operating limits do not matter" | Marked SUPERSEDED (note 7): operating cold applies before each switch-on | Power-removal design case; four-limit definition | GIVEN 2026-11-30 |
| 6 | Candidate list of three; no power-removal, -46 / +55 C or 60 W lines | Four candidates; power removal design constraint; -46 / +55 C a recommendation; 60 W not shared | Owner statements | GIVEN 2026-11-30 |
| 7 | "All three candidate coatings" | Note: refers to the original list; four current candidates in section 1 | Consistency | - |
| 8.2 | Origin of -46 / +55 C OPEN | Source known (QRG 2.1.7); a design recommendation | Owner statement | GIVEN 2026-11-30 |
| 8.2 | PC 60 W "shared by all experiments on the carrier" | Note: not shared for this payload | Owner statement | GIVEN 2026-11-30 |
| 8A | Baseline mounting surface 0 to 30 C | Not used; ASSUMED +45 / -35 C | Owner statement | GIVEN 2026-11-30 |
| 8A.1 | Three candidates; BOL off-facility, EOL on-facility | Four candidates (AZW/LA-II row: a 0.09 BOL, 0.10 EOL, upper 0.12, eH 0.87); BOL / EOL chosen per run; table A headings changed; silver Teflon conditions listed | Owner statements | GIVEN 2026-11-30; `coating_requirements.md` (vendor values, not re-opened) |
| 8A.3 | Dry-end strap set 0.08 / 0.13 / 0.18 W/K applies without a TIM | Marked NOT APPLICABLE (indium ends) | Owner statement | GIVEN 2026-11-30 |
| 8A.4 | Facility node baseline 0 to 30 C | Marked SUPERSEDED; ASSUMED +45 / -35 C | Owner statement | GIVEN 2026-11-30 |
| 9 | Owner items only | Added: limit cells with no value; items waiting for Aegis (Aegis answers not available; model uses assumed values) | Owner statement | GIVEN 2026-11-30 |
| 11.2, 11.3 | -46 / +55 C "requirement"; Jetson 90 C; visible lens limits, kit range, 80 C, 0 to 30 C not checkable | Notes added with the second-update status | Consistency | This update |
| 11.4 | Eight questions, no status | Status column: 1, 2, 3, 4, 5, 8 answered; 6 and 7 answered in part | Owner statements | GIVEN 2026-11-30 |
| 5.1 (third update) | Jetson model mass 0.400 kg (GIVEN) | 0.175 kg, the NVIDIA kit weight; whole payload stays 6.1 kg, the difference goes to the mounting plate in the example graph | Owner statement | GIVEN 2026-11-30; [D5a] chapter 4, p.29 |
| 5.3 (third update) | Jetson operating cold 0 C / operating hot +35 C (kit range) | Operating cold -20 C (owner accepts operation below 0 C); operating hot 90 C at the die; kit range kept in note 1 | Owner statement | GIVEN 2026-11-30 |

## 11B. Change log (2026-12-01, answers from Aegis)

Scope: seven answers from Aegis Aerospace relayed by the payload owner, the owner's four
decisions of 2026-12-01 and the research of the same day (`research/pc_mount_and_deck.md`,
`research/site3_geometry.md`). Only this file was changed here; the model file values in
the "Is now" column were already entered in `environments/on_facility.json`. Old text is
kept and marked.

| Section | Was | Is now | Why | Source |
|---|---|---|---|---|
| 2.4 | (none) | New: seven questions and answers quoted, effect of each on the study, four owner decisions | Aegis answers | GIVEN 2026-12-01, Aegis; GIVEN 2026-12-01 |
| 2.2 | Facility: TAMU-SPIRIT on ELC-3 | Site 3, slot N3 added | Aegis answers 5, 6 | GIVEN 2026-12-01, Aegis |
| 2.2 | Carrier +45 / -35 C ASSUMED "until Aegis supplies a design range" | Aegis cannot supply one; stays ASSUMED; not waiting for Aegis (`nodes` `facility` unchanged, note rewritten) | Aegis answer 4; owner decision | GIVEN 2026-12-01 |
| 2.2 | Do not sink heat into the facility; controlled temperature OPEN | ANSWERED: generic rule protecting the PC electronics; no limit in watts; payload supplies isolators; PC stays a boundary node | Aegis answer 1; owner decision | GIVEN 2026-12-01, Aegis |
| 2.3 | -46 / +55 C (QRG), a design recommendation | Line added: Aegis quotes -46 / +50 C; for design only, not a boundary temperature; `guideline_c` stays -46 / +55 C | Aegis answer 4; owner statement | GIVEN 2026-12-01 |
| 3.1 | Starboard blocked; port, ram and wake see deep space | SUPERSEDED: Site 3 mirror; port walled (`sky` `elc_deck_upper` az 190 to 350 deg, was 10 to 170; `elc_wall_port` replaces `starboard`); `starboard_far` added; Sun consequence; half turn not adopted | Aegis answer 6; owner decision | GIVEN 2026-12-01; `research/site3_geometry.md` |
| 3.2 | (none) | Facility 1.168 x 0.864 x 0.965 m and axes; PC deck 6061-T651, anodized, thickness OPEN | Aegis answers 3, 6 | GIVEN 2026-12-01, Aegis |
| 8.2 | Mount thermal interface OPEN | ANSWERED IN PART; Site 3 evidence (inboard PFAP3, ELC on the port side); CODEX status | Aegis answers 2, 6; sources opened | GIVEN 2026-12-01, Aegis; Proposer's Guide Fig. 3.1.1-2, Tables 3.1.6-1, 3.4.8-1 |
| 8.4 | Bolted-joint conductance OPEN | ANSWERED IN PART for the mount bolts | Research | `research/pc_mount_and_deck.md` |
| 8A | "starboard blocked, port, ram and wake clear" | SUPERSEDED by the Site 3 mirror | Owner decision | GIVEN 2026-12-01 |
| 8A.2 | Port face sunlit at positive beta | Note: at Site 3 the ELC wall shades it | Consistency with 3.1 | DERIVED |
| 8A.3 | (none) | Mount joint line pointing to 8A.4 | Research | `research/pc_mount_and_deck.md` |
| 8A.4 | Heat-sink flow-down OPEN | ANSWERED: levied on experiments, no limit in watts | Aegis answer 1 | GIVEN 2026-12-01, Aegis |
| 8A.4 | `mount` 0.05 W/K, bracket 0.05 to 5 W/K ("isolating washers on the carrier") | `mount` 0.10 W/K ASSUMED, bracket 0.03 to 0.20 W/K; bare joint 0.84 W/K (4 bolts) to 1.9 W/K (9 bolts) documented | Aegis answer 2; owner decision | GIVEN 2026-12-01, Aegis; `research/pc_mount_and_deck.md` 4 |
| 8A.4 | `finishes.pc_plate` 0.40 / 0.10 (chromate conversion coat) | 0.45 / 0.79 DERIVED, bracket 0.35 to 0.55 / 0.62 to 0.85 | Aegis answer 3 | GIVEN 2026-12-01, Aegis; `research/pc_mount_and_deck.md` 2 |
| 8A.4 | `facility_underside` x -0.56 to 0.56 m, y -0.2425 to 0.3225 m | x -0.72 to 0.144 m, y -0.7225 to 0.2425 m, z -0.144 m (ASSUMED: 34 in along x, N3 at the ram end) | Aegis answers 5, 6 | GIVEN 2026-12-01, Aegis; `research/site3_geometry.md` 3 |
| 8A.4 | Carrier +45 / -35 C until Aegis supplies a range | SUPERSEDED: Aegis cannot supply one; stays ASSUMED | Aegis answer 4 | GIVEN 2026-12-01, Aegis |
| 9 | Owner: which ELC-3 site; waiting for Aegis: five items | Site ANSWERED; three owner actions added (EC-4833, isolators, half turn); old Aegis items marked; six new Aegis items (`nodes` `neighbours` note: N1 and N2) | Aegis answers | GIVEN 2026-12-01, Aegis |
| 10 | Index | Added `research/pc_mount_and_deck.md`, `research/site3_geometry.md` | Research | - |
| 11.4 | Rows 5 and 6 status (second update) | 2026-12-01 status added: -46 / +50 C for design; carrier range not available from Aegis | Aegis answer 4 | GIVEN 2026-12-01, Aegis |
| 12 | Rows 3.1, 4/8A.3, 8.2/8A.4 | Keys updated; row 2.4 added | Consistency | - |

## 11C. Change log (2026-12-02, thermal simulation redesign)

Scope: the owner's decisions of 2026-12-01 in `design/thermal_sim_redesign_spec.md`
(section 11 of that file) and the tool as built from it. No input value was changed. Old
text is kept and marked SUPERSEDED. No section was renumbered or renamed, so every
`"src": "INPUTS <section>"` of the tool files still names a heading.

| Section | Was | Is now | Why | Source |
|---|---|---|---|---|
| 1 | Goal: choose one of four candidate coatings | SUPERSEDED: a thermal simulation for design work; silver Teflon 10 mil on the 28 surfaces that took the coating; the other three candidates not used by the tool. Paragraph added on how the tool covers the required analyses | Owner decision | GIVEN 2026-12-01 |
| 2 | Life chosen when a run is started | SUPERSEDED: life is a field of each `orbit` and `transient` case | Owner decision | GIVEN 2026-12-01 |
| 6 | One coating chosen from four candidates | SUPERSEDED: silver Teflon 10 mil | Owner decision | GIVEN 2026-12-01 |
| 8A.1 | Table A: candidates of the trade; life chosen per run | Decisions block added; table A marked as reference, only the 10 mil row used (finish `silver_teflon_10mil`, `min_temp_c` -40 C); AZ-93, AZW/LA-II and 5 mil NOT USED by the tool | Owner decision | GIVEN 2026-12-01 |
| 12 | Rows that named `study.json` `coatings` and the flux sets `hot`, `cold`; `cases` of the environment files | Rows 1, 2.1, 2.2, 6, 8.1/8A.2, 8.2/8A.4, 8.3/8A.1 point to the finishes of the graph, the six flux sets with `side`, `solar_constant_w_per_m2`, `mission_window`, and `cases/baseline.json`; a line on `configs/` | Tool files changed | `design/thermal_sim_redesign_spec.md` 4.1 to 4.4 |
| title, paths | Title "Thermal Coating Study"; folder `thermal_coating_study/` | Title "Thermal Multi-Node Simulation"; folder `thermal_multi_node_sim/` | Owner decision | GIVEN 2026-12-02 |

## 12. Where the values of this file are held in the tool files (added 2026-12-01)

This file stays the record of what was stated and researched. The thermal tool
(`thermal.py`) reads only the files below; it does not read this file, except for the
section numbers that a `src` names (rule P2). A record whose `src` is `"INPUTS <section>"`
holds a value of that section. Paths are relative to `thermal_multi_node_sim/`.

| Section | File | Keys |
|---|---|---|
| 0 | all files | `tag` on each value (same tag words), `src`, `note` |
| 1 | `graphs/baseline.json` | `finishes.silver_teflon_10mil` and the `finish` of the 28 surfaces that took the coating (since 2026-12-02; until then `study.json` `coatings`, the swept candidates) |
| 2.1 | `environments/transfer.json`, `environments/worksite.json`; `cases/baseline.json` | environments: whole files: tray node, `mount`, `attitude` (free), `poses`; cases: the cases of `transfer` and `worksite` (until 2026-12-02 `cases` of the environment files) |
| 2.2 | `environments/on_facility.json`; `graphs/baseline.json`; `cases/baseline.json` | on-facility file: `nodes`, `mount`, `sky`; graph: `power`; cases: the cases of `on_facility` (until 2026-12-02 `cases` of the environment file) |
| 2.3 | `study.json` | `guideline_c` |
| 2.4 | `environments/on_facility.json` | `mount`, `finishes.pc_plate`, `nodes` (`facility`; `neighbours` with its surface `facility_underside`), `sky` |
| 3.1 | `graphs/baseline.json`; `environments/on_facility.json` | graph: `frame`; environment: `placement` (`rotate` empty), `attitude`, `sky` (`elc_deck_upper`, `elc_wall_port`, `starboard_far`) |
| 3.2, 3.3, 5.1A | `graphs/baseline.json` | `surfaces` of each node, `mass[].size_m`, `mount.footprint`, `totals` |
| 3.4, 8.4 | `graphs/baseline.json` | `materials` |
| 4, 8A.3 | `graphs/baseline.json`; environment files | graph: `conductors` (parts); environment: `mount.g_w_per_k` (on-facility 0.1 W/K, src INPUTS 2.4) |
| 5.0 | `graphs/baseline.json` | `label` and `note` of each node |
| 5.1 | `graphs/baseline.json` | `mass` of each node; `totals.mass_kg` |
| 5.2 | `graphs/baseline.json` | `power` (watts per mode); `totals.power_w` |
| 5.3 | `graphs/baseline.json` | `limits` of each node |
| 6 | graph files | `finishes` and the `finish` of each surface; a design change is a new graph file (until 2026-12-02 also `study.json` `coatings`) |
| 7 | none | scoping checks; the tool computes these results |
| 8.1, 8A.2 | `study.json` | `orbit`, `solar_constant_w_per_m2`, `mission_window`, `flux_sets` (six sets `high_albedo`, `high_combined`, `high_olr`, `low_albedo`, `low_combined`, `low_olr`, each with a `side`; until 2026-12-02 two sets `hot`, `cold`) |
| 8.2, 8A.4 | `environments/on_facility.json` | `nodes` (`facility`, `neighbours`, `station`) with `temp_c` (keys `high`, `low`), surface `facility_underside`, `finishes.pc_plate`, `mount` (values of 2026-12-01: src INPUTS 2.4) |
| 8.3, 8A.1 | `graphs/baseline.json`; environment files | `finishes`: the silver Teflon 10 mil record (table A) and the fixed finishes (table B); the other rows of table A are in no tool file (until 2026-12-02 `study.json` `coatings`) |
| 8.5 | none | superseded by section 5 |
| 8A.5 | none | no heat pipe in the example; a conductor `switch` holds one |
| 9 | all files | values tagged ASSUMED or OPEN; the validation report lists them (rule P1) |
| 10, 11, 11A, 11B, 11C | none | index and change logs |

The numerical settings of the tool (until 2026-12-02 `numerics` of `study.json`) are in
`configs/*.json`. No section of this file holds them. The mission window and the solar
constant come from `design/thermal_sim_redesign_spec.md` section 4.2.
