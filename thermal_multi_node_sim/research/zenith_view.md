# What the payload sees on its mount side (on-facility)

Topic: how good is "the whole zenith hemisphere, black, at the carrier temperature" (the
`zenith_side` region of `design/environments/on_facility.json`), and what should replace it.

Tags: VERIFIED (source opened), SNIPPET (search summary only), DERIVED (computed here from
VERIFIED or GIVEN inputs), ASSUMED (placeholder), GIVEN (owner statement, INPUTS.md).

Frame used throughout: the site frame of `on_facility.json` (+x ram, +y starboard, +z nadir,
origin at the centre of the mount footprint, mount plane z = 0, the mount side is z < 0).

---

## 1. The answer

**The 90 deg cap is not adequate.** It is wrong in two ways that partly cancel in the hot case
and add up in the cold case:

1. **It gives every side face too much warm view.** The cap puts 0.50 of each side face's
   view at the carrier temperature. What is really there (section 3) is: the payload carrier
   (PC) plate, 0.06 (ram, wake) to 0.24 (port, starboard) of the view; neighbour carriers and
   the facility underside, about 0.01 to 0.17; the ELC deck behind the facility, 0 to 0.24
   (starboard and ram/wake only, at station temperature, not carrier temperature); and open
   space, 0.01 (starboard) to 0.25 (port). The carrier plate is also probably not black (a
   conversion-coated plate is likely, section 4).
2. **It shades the Sun whenever the Sun is above the local horizontal.** At beta +75 deg the
   Sun swings +/-15 deg about the horizontal on the port side, so the cap removes half of the
   port face's direct Sun (7.2 of 14.4 W absorbed in the model below). The real structure
   removes 0 to 3.5 W of it. Earth infrared and albedo are not affected by the cap or by the
   real structure (section 5.3).

**What it costs** (isothermal-box model, section 5; mount 0.05 W/K; differences, not
absolute temperatures):

| Case | Cap minus best representative | Cap minus plausible range | Sign |
|---|---|---|---|
| Hot, 50 W, worst beta (+75) | -1.6 K | -4.0 to +1.1 K | cap slightly cold: too little Sun, too much warm IR, they cancel |
| Hot, 50 W, beta 0 | +2.4 K | -1.6 to +5.9 K | cap warm |
| Cold, idle 10 W, worst beta (-75) | **+11.1 K** | +7.6 to +16.1 K | cap warm: non-conservative |
| Unpowered, worst beta (-75) | **+13.6 K** | +9.3 to +20.0 K | cap warm: non-conservative |

With a 1 W/K mount the same differences shrink to about -1 / +4 / +4 K. The earlier estimate
of 20 to 30 K (`design/environment_investigation.md` 2.2) was the gap between "plate only" and
"whole half"; that gap is 2 to 5 K hot, 15 K idle and 19 K unpowered here, and the best
estimate lies close to the "plate only" end, 3 to 5 K above it.

**Recommended replacement** (section 6): drop `zenith_side`. Put the real PC (plate and box
sides, VERIFIED size 0.445 x 0.241 m) as near surfaces on `facility`; add one near rectangle
for the neighbour carriers and facility underside on a new boundary node `neighbours`
(35 / -10 C, ASSUMED); add one sky patch for the ExPA plate and ELC deck in the
starboard-zenith quarter on `station`. This simplified set reproduces the detailed geometry
within 0.4 K in all three cases.

**If one line must stay**, a 90 deg cap at **+37 C hot / -37 C cold** (not 30 / 0 C) matches
the bulk temperature of the representative geometry in all three cases, but it still puts the
port-face Sun wrong at high positive beta and puts the wrong per-face split on the Jetson
side. Use it only as a stop-gap.

**A larger open point surfaced on the way** (section 2.5): if the nadir slots next to the PC
hold other pallet carriers with hardware up to 0.229 m tall, those experiments fill 0.3 to
0.74 of the ram or wake face's view, below the mount plane. That would contradict "ram and
wake see deep space" (INPUTS 3.1) far more than anything on the zenith side. It is question 1
for Aegis.

---

## 2. What is on the mount side

### 2.1 Facts

| # | Fact | Tag | Source |
|---|---|---|---|
| F1 | ELC-3 is "Port upper, 2 Zenith payload sites": site PFAP5 is Wake/Zenith on the outboard side of the ELC deck, site PFAP3 is Ram/Zenith on the inboard side. The ELC figure shows the deck seen from its outboard and inboard sides, with zenith at the top: the deck stands up from the truss, its plane normal is along ISS +/-Y, and both payload sites are near its zenith end | VERIFIED | [PG] Fig. 3.1.1-2 (rendered and read) |
| F2 | ELC deck "about 14 feet by 16 feet" (4.3 x 4.9 m). ELC-3 FRAM-3 (top side) holds CODEX; FRAM-5 (keel side) holds TSIS; TAMU-SPIRIT is not listed | VERIFIED (Wikipedia, as of the fetch) | [WIKI] |
| F3 | ExPA payload envelope 1168 x 864 mm footprint on the ExPA plate, 1245 mm out from it | VERIFIED | [PG] Fig. 3.1.1-3 |
| F4 | TAMU-SPIRIT-FF "provides structural mounting and utilities to up to 12 SCs at a time (3 SCs/PCs on each of the four sides)". The faces are ram, wake, zenith and nadir. One MISSE photo is captioned "View of nadir face (right; one nadir SC slot is unoccupied) and ram face (left)" | VERIFIED | [QRG] 1.2; [ISSNL] |
| F5 | In that photo the carriers stand side by side, three per face, with their long axis pointing away from the ExPA base; opened science carriers (SC) fold their second half out beyond the free end of the facility | DERIVED (read from the photo) | [QRG] Fig. 2 |
| F6 | TAMU-SPIRIT PC: overall 17.5 x 9.5 in (0.445 x 0.241 m); box under the plate 4.5 in (0.114 m) deep with black sides; 8.54 in (0.217 m) including the interface fixture below it. Payload volume 15 x 8 x 9 in (0.381 x 0.203 x 0.229 m) above the plate, max 10 kg, 60 W shared by all experiments on the PC. Mounting holes #8-32 on a 3 x 2 in grid | VERIFIED | [QRG] 2.1.5, Fig. 11 to 13, Table 6 |
| F7 | The PC integration plate is drawn in a tan colour in the CAD render (Fig. 12) and white in the hole-pattern drawing (Fig. 13) | VERIFIED (render only; the finish is not stated) | [QRG] |
| F8 | MISSE science carrier (MSC): two hinged boxes, each 33 x 17.8 x 7.6 cm. MISSE pallet carrier (MPC): plate ~45 x ~24 cm, up to 25.4 cm hardware, ~20 kg. (The 0.45 x 0.24 m in INPUTS 3.2 is this MPC; the TAMU-SPIRIT PC of F6 is the controlling value) | VERIFIED | [ISSNL] |
| F9 | Facility mass about 435 kg (MISSE-FF) | SNIPPET | [SKY] |
| F10 | MISSE-FF was installed on ELC-2 site 3 "at +8 degree pitch" | SNIPPET | [PCE] |
| F11 | All experiments must withstand -46 to +55 C unpowered. "Power may be removed from the experiment at any time without warning." Deck temperature is reported monthly | VERIFIED | [QRG] 2.1.7, 2.2.1, 2.6 |
| F12 | "Due to the orientation of TAMU SPIRIT, we are unable to use the ISS's camera to view SC's/PC's" | VERIFIED (statement only) | [TAMU] |
| F13 | Which ELC-3 site TAMU-SPIRIT will use, which nadir slot the PC takes, what is in the other two nadir slots, the facility core dimensions | not found | - |

### 2.2 The tension in INPUTS 8A.4, resolved

"ELC-3 is on the zenith side of P3" and "the payload hangs on the nadir side of the carrier"
are compatible. The ELC deck stands vertically on top of the truss (F1); the ExPA plate is
on one face of that deck, and the facility projects horizontally from it along +/-Y (F1, F3,
F5). The facility therefore has its own ram, wake, zenith and nadir faces (F4), and its nadir
face is high above the truss (2 to 4 m, ASSUMED in `facility_boundary.md`). A PC in a nadir
slot hangs under the facility; the payload hangs under the PC.

The owner's "starboard is blocked" fits site PFAP5 (outboard): there the facility projects
port, the ExPA plate and the ELC deck are on its starboard side, and its free end points
port (DERIVED; also in `facility_boundary.md` 1.1 and its review). Site PFAP3 would mirror
everything (ELC to port, free end to starboard). This note uses PFAP5 (ASSUMED, consistent
with the owner's polar-plot statement).

Payload orientation on the PC: the payload is 0.200 m along ram-wake (kickplate length,
INPUTS 3.2) and the usable plate width is 0.203 m (F6). With the PC long axis along the
facility axis (Y), as in F5, the payload fits only with its length across the plate, which is
exactly the orientation the owner states (lenses ram, kickplates port and starboard). The
margin is 1.5 mm per side (DERIVED). If the PC were turned the other way, the payload would
have to turn 90 deg too.

### 2.3 Dimensioned description (site frame, metres)

What the payload sees on its mount side (z < 0), from near to far:

| Item | Where | Distance from the payload | Tag |
|---|---|---|---|
| PC plate (exposed margins) | z = 0; x -0.12 to +0.12; y over 0.445 m. Payload centred: 0.148 m margin to port and to starboard, 0.020 m to ram and to wake | 0 (shares the edges) | size VERIFIED; payload position ASSUMED |
| PC box sides (black) | from z = 0 up to z = -0.114 (-0.217 with the fixture) | 0.02 m (ram/wake), 0.15 m (port/stbd) | VERIFIED size, finish from render |
| Neighbour carriers (two, if the PC is in the middle slot; two on one side if in an end slot) | side by side along x at a pitch of about 0.25 to 0.29 m; their exposed decks at z = -0.15 (open SC, one 7.6 cm box) to 0 (flush) | 0.03 to 0.05 m gap from the PC edge | arrangement DERIVED from F5; pitch, levels ASSUMED |
| Facility underside between and around carriers | z about -0.14 to -0.22 | 0.15 to 0.4 m | ASSUMED |
| Facility ram and wake edges, with the ram-face and wake-face carriers projecting 0.15 to 0.35 m beyond | x = +/-0.36 to +/-0.55 (middle slot); one edge within 0.13 m in an end slot | 0.3 to 0.9 m | ASSUMED from F3, F6, F8 |
| Free end of the facility (port, PFAP5) | 0 to 0.10 m beyond the PC end | 0.15 to 0.35 m from the port face | ASSUMED |
| ExPA plate and ELC deck (starboard, PFAP5) | a vertical wall about 0.4 to 0.5 m beyond the PC end (ExPA 0.33 m thick per [PG] "13.06 in" ExPA height SNIPPET), spanning several metres | 0.4 to 0.8 m | ASSUMED |
| Beyond the facility to ram, wake and port, above the horizontal | open sky; the port arrays far away (handled by station regions, not here) | > 10 m | `facility_boundary.md` |

The cavity and the nadir face look away from the mount side and see none of this.

### 2.4 Temperatures of what is there: see section 4.

### 2.5 The neighbour hardware below the mount plane (outside the zenith question, but larger)

TAMU-SPIRIT-1 experiments "will be hosted on Pallet Carriers that are pre-integrated"
(SNIPPET, team FAQ quoted in search results). If a neighbour nadir slot holds a PC with
hardware hanging down to its 0.229 m limit, that hardware is 0.05 to 0.07 m from the payload's
ram (or wake) face. Monte Carlo (section 3 method): the ram face would see 0.74 of its view
filled by a full-volume neighbour, 0.46 by one 0.10 m tall, 0.31 to 0.56 by a narrower one
(DERIVED, geometry ASSUMED). A neighbour SC (opened) presents only a deck at or above the
mount plane and blocks nothing below it. This is a near surface on its own node, and it can
change the ram and wake faces from "mostly space" to "mostly a powered neighbour".

---

## 3. View factors per face

Method: cosine-weighted Monte Carlo, 200,000 rays per face, axis-aligned boxes for the PC,
neighbours, facility core, ram/wake carriers and the ExPA/ELC wall (zenith part only); the
existing 60 deg starboard cone is kept below the horizontal. Script outside the repository.
Checked against `tcs.radiation.perpendicular_rect_view_factor`: port face to a 0.1475 m
plate margin 0.217 closed form against 0.239 Monte Carlo (which includes the 0.02 m side
margins); ram face to a 0.0205 m margin 0.057 against 0.063. A plate that is infinitely long
but only as wide as the face gives 0.28; 0.50 needs an infinite plane in both directions.

Representative geometry ("rep"): PFAP5, PC in the middle nadir slot, payload centred on the
PC, neighbours are opened SCs (deck at z = -0.144), facility half-width 0.41 m plus 0.15 m
carriers on the ram and wake faces, free end 0.02 m beyond the PC, ExPA/ELC wall 0.43 m
beyond the inboard PC end. All of these except the PC size are ASSUMED.

Fractions of each face's whole view (the mount-side half is 0.50 of a side face's view):

| Face | Cap (as now) | Plate only | Rep: PC | Rep: neighbours + facility | Rep: ExPA/ELC wall | Rep: open space (mount side) | Simplified set (section 6): PC / underside / ELC patch / open |
|---|---|---|---|---|---|---|---|
| Port (-y, Jetson side) | 0.50 at carrier T | 0.24 | 0.24 | 0.04 | 0 | 0.22 | 0.24 / 0.01 / 0 / 0.25 |
| Starboard (+y, motor side) | 0.50 | 0.24 | 0.24 | 0.01 | 0.19 (+0.05 starboard cone) | 0.01 | 0.24 / 0.02 / 0.24 / 0.00 |
| Wake (-x, backstop) | 0.50 | 0.06 | 0.06 | 0.14 | 0.11 (+0.01 cone) | 0.18 | 0.06 / 0.17 / 0.13 / 0.14 |
| Ram (+x, cover and cavity opening) | 0.50 | 0.06 | 0.06 | 0.14 | 0.11 (+0.01 cone) | 0.18 | 0.06 / 0.17 / 0.13 / 0.14 |
| Nadir (cavity opening), nadir-facing edges | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The side edges of the kickplates and backstop (12.5 mm strips) behave like the face they are
parallel to.

Range over plausible geometry (mount-side fractions, rep in brackets):

| Variant (ASSUMED) | Port: PC / nbr / open | Stbd: PC / ELC | Ram, wake: PC / nbr / ELC / open |
|---|---|---|---|
| Rep | 0.24 / 0.04 / 0.22 | 0.24 / 0.19 | 0.06 / 0.14 / 0.11 / 0.18 |
| PC in an end slot (ram end) | 0.24 / 0.03 / 0.23 | 0.24 / 0.20 | ram 0.06 / 0.03 / 0.14 / 0.26; wake 0.06 / 0.20 / 0.09 / 0.13 |
| Payload at the free (port) end of the PC | 0.06 / 0.09 / 0.35 | 0.28 / 0.15 | 0.06 / 0.14 / 0.09 / 0.19 |
| Payload at the inboard end of the PC | 0.28 / 0.04 / 0.18 | 0.06 / 0.36 | 0.06 / 0.13 / 0.13 / 0.17 |
| No neighbours (empty slots) | 0.24 / 0.01 / 0.25 | 0.24 / 0.19 | 0.06 / 0.12 / 0.11 / 0.20 |
| Neighbour decks flush with the PC plate | 0.24 / 0.12 / 0.14 | 0.24 / 0.16 | 0.06 / 0.30 / 0.05 / 0.08 |
| Small facility (0.36 m half-width, no side carriers) | 0.24 / 0.04 / 0.23 | 0.24 / 0.19 | 0.06 / 0.12 / 0.11 / 0.19 |
| Large facility (0.55 m half-width, 0.35 m side carriers, 0.10 m end overhang) | 0.24 / 0.05 / 0.21 | 0.24 / 0.19 | 0.06 / 0.19 / 0.09 / 0.14 |

Read-out: the open part of the mount side is 0.08 to 0.35 of the face view, never zero except
on the starboard face. Up to 0.36 of a face's view is the ExPA/ELC wall, which is
station structure, not carrier. The PC is the only thing at the GIVEN carrier temperature and
fills 0.06 to 0.28.

---

## 4. Temperatures

| Item | Hot | Cold | Range | Tag and basis |
|---|---|---|---|---|
| PC plate and PC box (`facility`) | 30 C | 0 C | -17 to +43 C monthly extremes on MISSE-16 mount sides | GIVEN 0 to 30 C (INPUTS 2.2); range VERIFIED from [M16] Fig. 2 via `facility_boundary.md` 2.1. Whether the PC is controlled, floats or follows the facility: OPEN |
| Neighbour carriers and facility underside (`neighbours`, new) | 35 C | -10 C | -35 to +50 C | ASSUMED. Basis: MISSE-16 carriers -34 C (wake swing) to +45 C (zenith swing) monthly (VERIFIED via `facility_boundary.md`); the neighbours face nadir and see the Earth (warmer than a wake face in the cold case); powered up to 50 W per SC or 60 W per PC (VERIFIED [QRG]); a powered neighbour can exceed the facility. No nadir-face data exist publicly |
| ExPA plate and ELC deck (`station`) | 50 C | -50 C | -60 to +60 C | ASSUMED, as the existing `station` node (`facility_boundary.md` 1.3) |
| Neighbour PC hardware below the mount plane (if present) | 40 C | -20 C | -40 to +60 C | ASSUMED; it carries up to 60 W |
| Open space | 3 K | 3 K | - | VERIFIED [PG] |

Finishes of the near items (they matter as much as the geometry):

| Item | a / e | Tag |
|---|---|---|
| PC plate | 0.40 / 0.10 default; 0.85 / 0.85 sensitivity | ASSUMED: the tan render colour suggests a chromate conversion coat (INPUTS 8A.1: 0.24 to 0.50 / 0.04 to 0.14); not stated anywhere |
| PC box sides | 0.80 / 0.85 | ASSUMED: black in the render; black anodize values from INPUTS 8A.1 |
| Neighbour decks, samples, facility | 0.50 / 0.85 | ASSUMED mix |

Effect of the plate finish in the box model (rep geometry, plate reflecting space instead of
emitting at 30 / 0 C, an upper bound because reflections back to the payload are ignored):
hot -5 K, idle -8 K, unpowered -10 K. The study's Gebhart treatment will give the real value
once the finish is entered.

---

## 5. Effect on payload temperatures

### 5.1 Model

- Isothermal box, five outer faces: port 0.030 m^2 (AZ-93 0.16 / 0.87 with the Jetson PCB
  0.009 m^2 at 0.80 / 0.85: area mean 0.35 / 0.86), starboard 0.030 m^2 (with the 0.0049 m^2
  motor face: 0.27 / 0.86), wake 0.0225 m^2 (0.16 / 0.87), ram 0.0225 m^2 and nadir 0.030 m^2
  as apertures of the open cavity (effective 0.49 / 0.89 and 0.61 / 0.90, ASSUMED cavity
  values). Total 0.135 m^2 as in `environment_investigation.md`.
- Environment: `tcs.env.face_fluxes` with the hot and cold flux sets of `design/study.json`,
  410 km, solar-zenith albedo correction on, 180 steps per orbit, orbit-average steady state
  at 13 betas (-75 to +75 deg), +XVV, no attitude offsets.
- Direct Sun per face: geometric visibility per time step by ray cast (cap: blocked whenever
  the Sun is above the horizontal). The 60 deg starboard cone shades the Sun in every variant.
- Earth infrared and albedo: unblocked in all variants (same in all, so it cancels; see 5.3).
- Infrared: each face exchanges with black sinks in proportion to its view fractions
  (section 3); no reflections, no exchange between the surroundings.
- Mount 0.05 W/K to the carrier temperature (30 C hot, 0 C cold); sensitivity 1 W/K.
- Power: 50 W continuous (bounding hot), 10 W (idle), 0 W (unpowered).
- Variants: (a) cap; (b) PC alone (plate and box) with space beyond; (c) rep geometry with
  the section 4 temperatures; (d-warm) neighbour decks flush, large facility, payload at the
  inboard PC end, neighbours 50 / 0 C; (d-cold) no neighbours, small facility, payload at the
  free PC end, underside 20 / -35 C; (e) the simplified set of section 6.

Absolute values are those of a crude bulk model and must not be used as payload
temperatures. Use the differences.

### 5.2 Results

Mount 0.05 W/K. Hot: maximum over beta (at +75 in every variant). Cold and unpowered: minimum
over beta (at -75).

| Variant | Hot 50 W max | Hot 50 W at beta 0 | Idle 10 W min | Unpowered min |
|---|---|---|---|---|
| (a) 90 deg cap at 30 / 0 C | 82.0 | 77.1 | 1.5 | -16.5 |
| (b) PC alone | 79.9 | 71.7 | -13.6 | -35.1 |
| (c) representative | 83.6 | 74.7 | -9.6 | -30.1 |
| (d-warm) | 86.0 | 78.7 | -6.1 | -25.8 |
| (d-cold) | 80.9 | 71.2 | -14.6 | -36.5 |
| (e) simplified set of section 6 | 83.9 | 74.7 | -9.3 | -29.7 |
| (a) minus (c) | **-1.6** | **+2.4** | **+11.1** | **+13.6** |
| (a) minus (d) range | -4.0 to +1.1 | -1.6 to +5.9 | +7.6 to +16.1 | +9.3 to +20.0 |
| (c) minus (b) | +3.7 | +3.0 | +4.0 | +5.0 |

Mount 1 W/K (same variants): hot max 58.3 / 57.0 / 59.4 / 60.9 / 57.6; idle min 0.6 / -4.9 /
-3.5 / -2.3 / -5.3; unpowered min -5.9 / -11.6 / -10.2 / -8.9 / -12.0 C for (a) / (b) / (c) /
(d-warm) / (d-cold). Cap minus rep: -1.1 / +4.1 / +4.3 K.

Where the hot-case agreement comes from: the cap's infrared alone (with the real Sun) gives
87.2 C at beta +75, 3.6 K above (c); the cap's false Sun shading on the port face takes 5.2 K
off again. The agreement is a coincidence of two errors and does not hold per face: the cap
puts the Jetson (port) face too cold in Sun and too warm in infrared.

How sure:
- View fractions: +/-0.03 for the PC (its size is VERIFIED; only the payload's position on it
  is assumed); +/-0.1 for the rest (facility layout ASSUMED).
- Temperatures of the neighbours and the ELC deck: ASSUMED, +/-25 K. They dominate the
  spread between (d-warm) and (d-cold).
- The box model: differences good to about +/-30 percent; the per-face split is not resolved.
- The plate finish (section 4) is worth another 5 to 10 K and is not in the table.
- Firm conclusion: the cap is warm-biased by roughly 8 to 20 K in the cold and unpowered
  cases at the default mount conductance. That sign and order do not depend on the assumed
  details.

### 5.3 Sun and Earth: does the mount-side structure shade them?

- **Earth (infrared and albedo): no, for every side face and every beta.** At 410 km the
  Earth's limb (with the 30 km atmosphere of `tcs.env`) is 19.3 deg below the local
  horizontal (DERIVED, `earth_view_factor` notes). The Earth is fixed in LVLH, so beta does
  not move it; everything on the mount side is above the horizontal. Only a tilt of the
  facility or station of more than about 19 deg would bring the cap edge onto the Earth. The
  +XVV torque-equilibrium pitch is -10 to +2 deg (VERIFIED via `facility_boundary.md` 5) and
  MISSE-FF was installed at +8 deg pitch (SNIPPET); together still below 19 deg, but the
  TAMU-SPIRIT installation angle should be asked (question 6).
- **Sun: yes, and the cap gets it wrong.** The Sun elevation in LVLH is
  asin(cos(beta) cos(u)); it is above the horizontal for half of each orbit (DERIVED).
  - beta 0: the Sun is above the horizontal for the whole day side except the terminator
    band. Under the facility the payload is shaded at orbit noon in reality too. The side
    faces get Sun only near sunrise and sunset, at low elevation toward ram and wake. The cap
    removes that too: ram 2.4 W absorbed, wake 0.8 W in the hot set; the real geometry
    removes 0.7 to 1.9 W and 0.2 to 0.6 W (DERIVED).
  - beta +75: the Sun is on the port side, elevation swinging +/-15 deg. The cap removes half
    of it: port face 7.2 of 14.4 W absorbed. The real free end of the facility is 0.15 to
    0.35 m from the port face and removes 0 to 3.5 W (rep 1.3 W). This is the hot case of the
    Jetson face, so the cap is non-conservative there.
  - beta -75: the Sun is on the starboard side, inside the starboard cone and the ELC wall in
    every variant: shaded either way. No difference.
  - Sunlight reflected by the facility underside and neighbours onto the payload: not
    modelled (regions and near surfaces in the design reflect what the Gebhart treatment
    gives; the underside is in its own shadow whenever the Sun is high). Small.

---

## 6. Recommended `on_facility.json` entries

### 6.1 Default, usable before Aegis answers

Replace the `zenith_side` region. Keep `facility` (30 / 0 C GIVEN) and `station`. Add the
finishes, the PC surfaces, the `neighbours` node and one sky patch. The PC box sides are cut
at z = -0.144 m, where the underside rectangle takes over.

```json
"finishes": {
  "pc_plate":     {"absorptance": 0.40, "emittance": 0.10, "tag": "ASSUMED", "src": "research/zenith_view.md 4", "note": "PC integration plate; tan in the QRG Fig. 12 render, read as a chromate conversion coat (INPUTS 8A.1 0.24-0.50 / 0.04-0.14). Sensitivity: 0.85 / 0.85 (black). Ask Aegis"},
  "pc_side":      {"absorptance": 0.80, "emittance": 0.85, "tag": "ASSUMED", "src": "research/zenith_view.md 4", "note": "PC box sides, black in QRG Fig. 11; black anodize values"},
  "facility_mix": {"absorptance": 0.50, "emittance": 0.85, "tag": "ASSUMED", "src": "research/zenith_view.md 4", "note": "neighbour carrier decks, samples and black box sides seen from below"}
},
"nodes": [
  {"id": "facility", "label": "Payload carrier (PC)", "kind": "boundary", "view_xy": [6, 10], "temp_c": {"hot": 30.0, "cold": 0.0, "tag": "GIVEN", "src": "INPUTS 2.2"}, "note": "the PC the payload is bolted to; the 0 to 30 C is taken as the PC temperature",
   "surfaces": [
     {"id": "pc_plate",   "normal": "+z", "x_m": [-0.1205, 0.1205], "y_m": [-0.2225, 0.2225], "z_m": 0.0, "masked_by": ["mount_footprint"], "finish": "pc_plate", "tag": "VERIFIED", "src": "TAMU-SPIRIT QRG Fig. 11 (17.5 x 9.5 in)", "note": "long axis along the facility axis (y) and payload centred on the plate: ASSUMED"},
     {"id": "pc_side_xp", "normal": "+x", "x_m": 0.1205, "y_m": [-0.2225, 0.2225], "z_m": [-0.144, 0.0], "finish": "pc_side", "tag": "VERIFIED", "src": "QRG Fig. 11", "note": "box 0.114 m deep plus fixture; cut where facility_underside begins"},
     {"id": "pc_side_xm", "normal": "-x", "x_m": -0.1205, "y_m": [-0.2225, 0.2225], "z_m": [-0.144, 0.0], "finish": "pc_side", "tag": "VERIFIED", "src": "QRG Fig. 11"},
     {"id": "pc_side_yp", "normal": "+y", "x_m": [-0.1205, 0.1205], "y_m": 0.2225, "z_m": [-0.144, 0.0], "finish": "pc_side", "tag": "VERIFIED", "src": "QRG Fig. 11"},
     {"id": "pc_side_ym", "normal": "-y", "x_m": [-0.1205, 0.1205], "y_m": -0.2225, "z_m": [-0.144, 0.0], "finish": "pc_side", "tag": "VERIFIED", "src": "QRG Fig. 11"}
   ]},
  {"id": "neighbours", "label": "Neighbour carriers and facility underside", "kind": "boundary", "view_xy": [9, 10], "temp_c": {"hot": 35.0, "cold": -10.0, "tag": "ASSUMED", "src": "research/zenith_view.md 4", "note": "range -35 to +50 C; MISSE-16 carriers -34 to +45 C monthly; neighbours powered up to 50-60 W"},
   "surfaces": [
     {"id": "facility_underside", "normal": "+z", "x_m": [-0.56, 0.56], "y_m": [-0.2425, 0.3225], "z_m": -0.144, "finish": "facility_mix", "tag": "ASSUMED", "src": "research/zenith_view.md 2.3", "note": "PC in the middle of three nadir slots; neighbour decks of opened science carriers 0.144 m above the PC plate; facility 0.82 m wide plus 0.15 m carriers on the ram and wake faces; free (port) end 0.02 m beyond the PC, ExPA side 0.10 m beyond it"}
   ]},
  {"id": "station", "label": "Station structure", "kind": "boundary", "view_xy": [13, 5], "temp_c": {"hot": 50.0, "cold": -50.0, "tag": "ASSUMED", "src": "research/facility_boundary.md"}, "surfaces": []}
],
"sky": [
  {"id": "elc_deck_upper", "node": "station", "shape": "patch", "az_deg": [10.0, 170.0], "el_deg": [0.0, 90.0], "tag": "ASSUMED", "src": "research/zenith_view.md 2.2", "note": "ExPA plate and ELC-3 deck on the starboard side above the mount plane (site PFAP5, facility projecting port). Mirror to az [190, 350] for site PFAP3. Replace with the polar plots"},
  {"id": "starboard", "node": "station", "shape": "cap", "toward": "+y", "half_angle_deg": 60.0, "tag": "ASSUMED", "note": "unchanged"}
]
```

Notes on these entries:
- With `zenith_side` gone, a mount-side ray that misses the PC, the underside and the patch
  goes to space. That is intended (section 3: 0.14 to 0.25 of the port, ram and wake views).
- `mount` is unchanged (0.05 W/K to `facility`). The heat flow report stays meaningful.
- Run once with `pc_plate` at 0.85 / 0.85 as the sensitivity until the finish is known.
- If the facility layout is not wanted as geometry at all, the stop-gap is the existing
  `zenith_side` line with `node` set to a new boundary node at +37 / -37 C (section 1). It
  matches the bulk result of the default set but not its per-face Sun.

### 6.2 How the entries change once the facts are known

| Fact from Aegis | Change |
|---|---|
| Slot of our PC (middle, ram end, wake end) | middle: as above. End slot: `facility_underside` x span from the facility edge (0.13 m beyond our PC centre) to 0.97 m on the other side, e.g. ram end x [-0.97, 0.13]; add `pc_side_x*` unchanged |
| What is in the neighbour slots | opened SC: as above (deck level -0.144). Closed SC or PC with nothing below the plate: `z_m` of the underside to the deck level (0 to -0.15). PC with hardware below the plate: add a box per neighbour (5 rectangles, normals facing the payload) on a node `neighbour_pc` at its own temperature; this also blocks the lower half of the ram or wake view (section 2.5). Empty slot: underside at the facility core level (about -0.22) |
| PC orientation and our position on it | shift `pc_plate` y span (payload at the free end: y [-0.095, 0.350]; at the inboard end: y [-0.350, 0.095]); shift the underside with it |
| PC plate finish, PC side finish | the two `finishes` lines |
| PC thermal design (controlled plate, heaters, set points) | if the PC floats on our heat: make `facility` a `diffusion` node with the PC heat capacity and a conductor to a facility-body boundary node; else keep the boundary with Aegis' hot / cold values |
| Telemetry of neighbour carriers or nadir decks | `neighbours.temp_c` |
| Site PFAP3 instead of PFAP5 | patch to az [190, 350]; the starboard cone moves to port (`toward: "-y"`), the free end becomes starboard (mirror the underside y span) |
| Facility core size, free-end overhang, distance to the ExPA plate | the x and y spans of `facility_underside`; if the ExPA plate is closer than about 0.3 m to the payload, make it a near surface on `station` instead of the patch |
| Installation pitch or roll of the facility | `placement.rotate` (and check that the Earth stays outside the mount-side items: limit about 19 deg) |
| Fish-eye or field-of-view plot from the nadir slot | replace the patch and the cone with the plotted regions |

---

## 7. Questions for Aegis Aerospace, in priority order

1. **What will be next to our PC on the nadir face, and where is our PC?** Which slot (middle
   or end), the type of carrier in each neighbour slot (SC open or closed, PC), the height of
   any neighbour hardware below the PC plate plane, its power and finish.
   Why: a neighbour PC experiment can fill 0.3 to 0.74 of our ram or wake face view; the
   slot moves 0.1 to 0.2 of the ram/wake view between neighbours and space.
   Replaces: the `facility_underside` span and level, the `neighbours` node, a possible
   `neighbour_pc` node.
2. **The PC plate itself: material, thickness, finish (alodine, anodize, paint) and the
   finish of the PC box sides.** Is the plate isolated from the PC box and from the facility,
   and what is the PC's own mass?
   Why: plate finish is worth 5 to 10 K (section 4); the plate fills 0.06 to 0.28 of the side
   face views; its mass decides whether it is a boundary or a floating node.
   Replaces: `pc_plate`, `pc_side` finishes; the node kind of `facility`.
3. **The 0 to 30 C: where is that sensor (PC plate, PC box, facility structure, electronics
   box), which carrier position and face, what period and beta range, is it orbit average,
   daily or mission extremes?** Is the PC plate temperature controlled, and does the PC or
   the facility have heaters, with what set points and on which power (facility power
   only, or survival power too)?
   Why: this is the temperature of the only GIVEN item on the mount side and of the mount
   conductance sink.
   Replaces: `facility.temp_c`.
4. **The thermal interface: what does "do not use the facility as a heat sink" mean in
   watts (orbit average and peak), and what contact conductance should we assume between our
   mounting plate and the PC plate (bolt pattern #8-32 on 3 x 2 in, torque, allowed
   isolators)? What is the conductance from the PC plate to the facility?**
   Why: the mount conductance (0.05 to 5 W/K) is the term that decides whether the payload
   follows the sky or the carrier; it also scales every number in section 5 (by about 2.5
   between 0.05 and 1 W/K).
   Replaces: `mount.g_w_per_k`, and the heat-flow pass/fail limit.
5. **Which ELC-3 site (PFAP3 inboard or PFAP5 outboard), and the facility dimensions:
   core cross-section, how far the PC end is from the free end and from the ExPA plate, how
   far the ram- and wake-face carriers project.**
   Why: decides on which side the ELC deck is (0.11 to 0.36 of some face views at station
   temperature) and how much of the port face sees open sky.
   Replaces: the `elc_deck_upper` patch, the `starboard` cone direction, the underside spans.
6. **The installation angle of the facility (pitch and roll on the ExPA, as with MISSE-FF's
   +8 deg pitch) and a field-of-view plot or fish-eye from the nadir slot.**
   Why: tilts every region; a tilt above about 19 deg would put structure in front of the
   Earth; a plot replaces all assumed regions.
   Replaces: `placement.rotate`, `sky` regions.
7. **Temperatures of neighbour carriers and of nadir-face decks on MISSE-FF (monthly min /
   max like the published MISSE-16 plot), powered and unpowered.**
   Why: the neighbour temperature is ASSUMED +/-25 K.
   Replaces: `neighbours.temp_c`.
8. **Power-off conditions: how long can the facility or our PC be unpowered (the QRG says
   power can be removed without warning), what does the PC plate do then, and are facility
   survival heaters kept on?**
   Why: the unpowered case is where the cap error is largest (+9 to +20 K).
   Replaces: `facility.temp_c` for the `unpowered` and `power_on` cases.
9. **The TAMU-SPIRIT-1 addendum** (referenced by the team for first-flight PC constraints;
   not found online).
   Why: may fix the PC orientation, slot and neighbour contents of the first flight.

---

## 8. Sources

Opened:
- [QRG] TAMU-SPIRIT Quick Reference Guide, Fall 2026 (August 2026), text and figures 1, 2,
  11, 12, 13 rendered and read:
  https://engineering.tamu.edu/_files/_documents/_content-documents/TAMU-SPIRIT-Quick-Reference-Guide-2026-A11y1.pdf
- [TAMU] TAMU-SPIRIT web page: https://engineering.tamu.edu/research/tamu-spirit.html
  (ELC-3; no site named; launch August 2027; "unable to use the ISS's camera").
- [ISSNL] ISS National Lab facility page (MSC and MPC sizes, three carriers per face):
  https://issnationallab.org/?p=42232
- [PG] External Payloads Proposer's Guide to the ISS (GSFC 420-01-09), Fig. 3.1.1-2 and
  3.1.1-3 rendered and read:
  https://explorers.larc.nasa.gov/HPSMEX/SMEX/pdf_files/ISS-External-Payload-Proposers-Guide.pdf
- [WIKI] https://en.wikipedia.org/wiki/ExPRESS_Logistics_Carrier (ELC-3 sites and current
  payloads; deck size).
- https://alphaspace.com/about-misse-ff.html (only "up to twelve carriers"; no dimensions).
- In this repository: `research/facility_boundary.md` ([M16] MISSE-16 temperatures, [M7B],
  attitude statistics) and its review; `tcs/env.py`, `tcs/radiation.py`.

Search snippets only:
- [SKY] https://space.skyrocket.de/doc_sdat/misse-ff.htm: MISSE-FF about 435 kg.
- [PCE] NASA PCE 1-4 slides (NTRS 20240009151): MISSE-FF on ELC-2 site 3, "+8 degree pitch".
- TAMU-SPIRIT FAQ: TAMU-SPIRIT-1 experiments on pre-integrated pallet carriers; an addendum.
- Spaceflight101 (page returned 404): MISSE-FF "box-shaped", ELC-2 site 3 views.
- [PG] ExPA height 13.06 in (from a NASA accommodations sheet, text garbled).

Could not be verified (all ASSUMED above):
- Which ELC-3 site, which nadir slot, what is in the neighbour slots.
- The facility core dimensions, the overhang at the free end, the distance to the ExPA plate.
- The orientation of the PC on the facility (read from one MISSE photo only).
- Any finish or thermal property of the PC, its heaters, the location of the 0 to 30 C sensor.
- Any temperature of a nadir-face carrier or of the ELC-3 deck.
- The TAMU-SPIRIT-1 addendum (not found online).

Method files (outside the repository, not kept): Monte Carlo view factors and an isothermal
box balance using `tcs.env.face_fluxes`, `tcs.env` hot and cold sets as in `design/study.json`.
