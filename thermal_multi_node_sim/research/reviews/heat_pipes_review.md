# Review of research/heat_pipes.md (heat pipes and their ISS safety case)

Role: independent checker. The reviewed files were not edited.

Reviewed files:
- `thermal_multi_node_sim/research/heat_pipes.md` ("the notes")
- `thermal_multi_node_sim/research/scoping/heat_pipe_scoping.py` ("the script")

Inputs used: `INPUTS.md`, the two files above, the other notes and reviews under
`thermal_multi_node_sim/research/`, and public sources re-opened by the reviewer (section 9).
Nothing else in the repository was read.

Check script (own method, standard library only, does not import the checked script):
`thermal_multi_node_sim/research/scoping/check_heat_pipes.py`.
Run: `uv run python thermal_multi_node_sim/research/scoping/check_heat_pipes.py`.

Tags as in INPUTS.md section 0. In this review VERIFIED means the reviewer opened the source
and read the passage. Verdict words: CONFIRMED (re-derived or re-read and equal), CORRECTED
(old and new value given), UNRESOLVED (cannot be settled from the allowed inputs).

How the sources were read: the fetch tool returned each PDF as a saved binary file. The page
renderer of the file reader was not available on this machine, so the reviewer read the
embedded text layer of each saved file with a small text extractor kept outside the
repository. Page images, figures and tables that exist only as images were not seen.

---

## 0. Summary

| Item | Verdict |
|---|---|
| 1. Physics and arithmetic | Script re-run CONFIRMED. Pressures, stored energy, off conductance, cycle count CONFIRMED. On conductance and the 3 to 6 times claim: arithmetic CONFIRMED, input assumptions CORRECTED. Row B numbers and fluid inventory CORRECTED |
| 2. Switching behavior | Off below 0 C CONFIRMED. The 0 to 20 C conductance ramp CORRECTED (use a power limit). Latch-off of a cold radiator and dry-out are MISSING from the notes |
| 3. Safety thresholds | CONFIRMED from the opened texts of NASA-STD-5019A, NASA-STD-5003 and the ISS Addendum. Base NSTS 1700.7B factors, AIAA S-080 and SSP 51700: UNRESOLVED |
| 4. Completeness of the safety case | INCOMPLETE. Seven gaps listed. The MDP temperature basis is UNRESOLVED |
| 5. Cold-survival evidence | Sources CONFIRMED. Two readings CORRECTED (powered cycle count, coldest pipe temperature). The physics-only argument for -80 C is incomplete |
| 6. Recommendation ranking | CORRECTED. Row C is a fallback, not "best value". The VCHP is ranked too low |
| 7. Consistency | Nine contradictions listed |

The safety thresholds in the notes are right. The weak part of the notes is the thermal
behavior of the "radiator on a switch": a white radiator on frozen copper-water pipes is a
latch, not a switch. Once it is frozen it stays off, also in the hot case it was added for.

---

## 1. Physics and arithmetic

### 1.1 Script re-run -- CONFIRMED
The script ran without error. Every number that the notes tag "script section N" equals the
script output, except the row B numbers (1.5 below).

### 1.2 Saturation pressure -- CONFIRMED (two small corrections)
Reviewer method: IAPWS auxiliary equation for water; a Wagner-type ancillary form for
ammonia (coefficients ASSUMED from memory, anchored at 405.40 K and 11.339 MPa).

| Fluid, temperature | Notes | Reviewer | Verdict |
|---|---|---|---|
| Water, +55 C | 16 kPa | 15.76 kPa | CONFIRMED |
| Water, +100 C | 100 kPa, "below 1 atm" | 101.42 kPa = 1.001 atm | CORRECTED (wording) |
| Water, +125 C | 220 to 232 kPa | 232.2 kPa = 2.29 atm | CONFIRMED (use 232; the fit is 4 to 5 percent low) |
| Ammonia, +55 C | 2.31 MPa | 2.311 MPa | CONFIRMED |
| Ammonia, +125 C | 9.9 MPa | 9.97 MPa | CONFIRMED (0.6 percent) |

Temperatures at which water reaches the thresholds (DERIVED): 103 kPa at 100.4 C; 152 kPa at
111.7 C; 304 kPa at 134.0 C; 690 kPa at 164.4 C. The notes do not give these. They are the
useful form: "no proof test" holds only up to 111.7 C and the sealed-container class only up
to 134.0 C.

Methanol and acetone values were not recomputed. From memory they are plausible (ASSUMED).

### 1.3 Stored energy -- CONFIRMED with a wider statement
Same formula, k = 1.3, water at 125 C (232.2 kPa).

| Case | To 101.3 kPa (notes) | To vacuum (external ISS) |
|---|---|---|
| 6 mm pipe, 0.1 to 0.3 m, 3.5 mm vapor core | 0.13 to 0.39 J | 0.74 to 2.23 J |
| 8 mm pipe, 0.1 to 0.3 m, 5.0 mm vapor core | 0.26 to 0.79 J | 1.52 to 4.56 J |
| Same pipes, wick volume counted as gas | up to 1.56 J | up to 8.9 J |
| Vapor chamber, 9.45 cm^3 | 1.27 J | 7.3 J |

- "Under 2 J" is CONFIRMED for expansion to 1 atm, which is the usual convention.
- Outside the station the surrounding pressure is zero. Then the values are 0.7 to 9 J. The
  script returns exactly 0 J whenever the pressure is at or below 1 atm (for example water at
  100 C), which is wrong for vacuum (0.98 J for the 6 mm x 0.3 m pipe).
- The liquid also stores energy. A bound for liquid at 125 C that flashes is 3.4 J per gram to
  1 atm and 93 J per gram to vacuum (DERIVED, c_p 4200 J/kg/K). With the inventory of 1.4 below
  this is 40 to 220 J per pipe. The standard counts perfect-gas energy only, so this is a
  reviewer bound, not a requirement.
- All values are 2 to 5 orders of magnitude below 19,307 J. The conclusion stands.

### 1.4 Fluid inventory -- CORRECTED
- Old: "a fraction of a gram" and "below 1 g of water per pipe" (ASSUMED).
- New: 0.4 to 2.3 g per pipe, DERIVED from the script's own wick geometry at 50 percent
  porosity (6 mm: 0.43 / 0.87 / 1.30 g for 0.1 / 0.2 / 0.3 m; 8 mm: 0.78 / 1.56 / 2.34 g). A
  90 x 70 mm vapor chamber with a 0.5 mm wick holds about 1.6 g. A design with 4 pipes and a
  vapor chamber holds about 5 to 10 g. Still small, but the hazard report must quote the
  vendor's measured charge, not "under 1 g".

### 1.5 Frozen (off) conductance -- CONFIRMED
6 mm x 0.2 m: 0.0137 wall + 0.0026 wick = 0.0163 W/K. 8 mm x 0.2 m: 0.0276 W/K. 6 mm x 0.3 m:
0.0109 W/K. The reported 0.01 / 0.016 / 0.03 W/K follows. Sensitivity (DERIVED): 0.3 mm wall
gives 0.009 W/K at 0.3 m; phosphorus-deoxidized copper (340 W/m/K, ASSUMED) lowers all values
by 11 percent; a short 8 mm x 0.1 m pipe is 0.055 W/K. The wick term (60 W/m/K, ASSUMED) is
16 percent of the total. The variable `k_ice` in the script is not used.

Not in the notes: a frozen pipe still moves water as vapor from the warm end to the cold end
by sublimation (section 5.3). This is a one-way transfer of at most the charge mass
(2.8 kJ per gram). It does not change the conductance, but it moves the charge.

### 1.6 On conductance -- arithmetic CONFIRMED, interface assumption CORRECTED
1 / (R_pipe + 2 R_if) gives 5.00 / 1.43 / 0.62 W/K for the three rows. CONFIRMED.

The interface values do not agree with the conduction notes. The notes take 0.05 / 0.25 /
0.60 K/W per end, that is 20 / 4 / 1.7 W/K per end. `conduction_network.md` gives a bolted
strap end fitting (2 bolts, about 4 cm^2) 3.0 / 0.8 / 0.3 W/K, and its review states that
0.8 W/K ends cap any link at 0.40 W/K. A clamped saddle has about the same footprint as a
strap end fitting.

| End interface | Good | Nominal | Poor |
|---|---|---|---|
| Notes (script section 4) | 5.0 W/K | 1.4 W/K | 0.6 W/K |
| Same pipe with strap-type bolted ends (reviewer) | 1.3 W/K | 0.37 W/K | 0.14 W/K |

- Old: 0.6 / 1.4 / 5 W/K "bolted saddles / clamped saddles / soldered blocks".
- New: 0.14 / 0.37 / 1.3 W/K with saddles of strap end-fitting size. The notes' range needs
  pipe ends that are soldered or bonded into the plates over 50 to 100 mm (embedded, HiK
  style). State this as a design condition. UNRESOLVED until the end design is fixed.

Internal inconsistency in the script (CORRECTED): section 5 uses 0.8 / 1.4 / 4.0 W/K, section 4
gives 0.62 / 1.43 / 5.0 W/K.
- Old (row B): 6 to 30 times the strap; port-starboard difference 8.1 / 5.8 / 2.6 K for 12 W.
- New with the notes' own 0.62 / 1.43 / 5.0: 4.7 / 10.7 / 37.6 times; 9.2 / 5.7 / 2.1 K.
- New with strap-type ends: 1.1 / 2.8 / 9.8 times; 14.6 / 11.4 / 6.0 K (baseline 14.8 K).

### 1.7 "Frozen pipes cut the added radiator loss 3 to 6 times" -- arithmetic CONFIRMED, claim CORRECTED
G_rad = 4 sigma eps T^3 A = 0.119 W/K for 0.06 m^2 at -60 C. In series with 1 W/K: 0.106 W/K.
In series with 0.03 W/K: 0.024 W/K. Ratio 4.4. For 0.03 and 0.10 m^2 the ratios are 2.8 and
6.3. CONFIRMED as arithmetic.

What the claim leaves out:
- The 0.03 W/K link is the best case (two 6 mm pipes and nothing else). Row C names 2 to 4
  pipes: 2 x 0.011 = 0.022, 2 x 0.016 = 0.033, 4 x 0.028 = 0.110 W/K. The radiator also needs
  mounts: four titanium M4 standoffs add 0.04 to 0.08 W/K, four G10 standoffs about 0.01 W/K
  (values from `coatings_and_passive_options.md` 3.5). Radiation across the gap adds 0.003 to
  0.007 W/K if both facing surfaces are low-emittance and 0.09 W/K if they are not.
- Old: 3 to 6 times (0.024 against 0.106 W/K).
- New: 4.4 times only for a 0.03 W/K total link; 2.4 times at 0.07 W/K; 1.6 times at
  0.15 W/K (0.06 m^2). Use "1.5 to 4 times, depending on pipe count and mounts".
- A conductance ratio is not a temperature benefit. Off-facility the payload has no power.
  Example (DERIVED): body sink -78 C with 0.207 W/K (orbital review), radiator sink -100 C.
  Hard-bolted the body settles at -85.5 C, on frozen pipes at -80.3 C. The switch is worth
  about 5 K at a temperature 60 K below the lens limit. It does not help close the
  off-facility case.
- With a heated body the leak saved is real: 4.9 to 6.6 W for a body at -20 to 0 C and a
  radiator sink at -80 C. That is the size of the Jetson minimum power (5 to 7 W). The value of
  the switch is on-facility in eclipse, not off-facility. The notes say the opposite.

### 1.8 Freeze-thaw cycle count -- CONFIRMED
180 d x 1440 / 92.8 = 2793. With 6 months = 182.6 d: 2833. It is an upper bound: orbits above
beta about 70 deg have no eclipse, and a latched-off radiator (section 2) does not cycle.

### 1.9 Other values checked
- Jetson flux 25 W / 4 cm^2 = 6.3 W/cm^2. CONFIRMED.
- Vapor chamber saving 2.9 to 4.1 K. CONFIRMED ("3 to 4 K").
- Pipe mass 6 mm x 0.25 m: 15.8 g wall + 9.7 g wick + about 1 g water = 27 g. CONFIRMED.
- On to off ratio 38 to 312. CONFIRMED ("40 to 300") for the notes' own G_on.

---

## 2. Switching behavior

### 2.1 What is right
- A frozen condenser stops two-phase transport. Using the lower of the two end temperatures
  as the switch temperature is the right rule. CONFIRMED (VERIFIED wording in NTRS 20180004476:
  the pipes "only transfer heat by conduction" when frozen and carry "only low powers" below
  about 20 C).

### 2.2 The 0 to 20 C ramp -- CORRECTED
Between 0 and 20 C the pipe is thawed and its conductance is near the full value. What is low
is the power it can carry. Reviewer estimate for a 6 mm pipe, 3.5 mm vapor core, 0.15 m
effective length (DERIVED, handbook limit formulas, ASSUMED geometry):

| Temperature | Vapor pressure | Sonic limit | Viscous limit | Liquid merit number, relative to 50 C |
|---|---|---|---|---|
| 0.5 C | 634 Pa | 20 W | 11 W | 0.37 |
| 5 C | 873 Pa | 28 W | 20 W | 0.42 |
| 10 C | 1228 Pa | 38 W | 38 W | 0.48 |
| 20 C | 2339 Pa | 71 W | 126 W | 0.60 |

- Old: G ramps linearly from G_off at 0 C to G_on at 20 C; Q_max 10 W at 20 C.
- New: G = G_on from about +2 C upward, with the heat flow clipped at Q_max(T). Q_max is
  about 0 at 0 C, about 10 W at 5 C and about 15 to 20 W at 20 C per 6 mm pipe (vapor limits
  and capillary limit scaled by the merit number from the notes' 30 W at 50 C). ASSUMED until
  a vendor curve is available. One vendor sheet states "+1 to +200 C operation" (VERIFIED,
  section 5.1).
- Why it matters: the linear ramp is conservative for the hot case but not for the cold case.
  At +5 C and a 5 W load the real pipe is fully on, so the leak to a radiator is 4 times the
  ramp value. The ramp also changes the count of orbits that cross 0 C. Keep T_on as a sweep
  (2 to 20 C), not as a nominal of 20 C.
- Add hysteresis: thaw needs the whole condenser above 0 C; freezing can start a few K below
  0 C (supercooling, ASSUMED).

### 2.3 Warm powered evaporator with a frozen condenser -- MISSING in the model description
The vendor white paper (VERIFIED) says that in this state the evaporator dries out and the
excess fluid collects in the condenser, where a pool that spans the bore can damage the wall
when it freezes. The notes quote this in section 2.2 but section 8 does not carry the
consequence: the pipe is not just "off", it is empty at the hot end, and it stays off until
the condenser itself is above 0 C.

Consequence for row C (kickplates to an added radiator), DERIVED, white radiator 0.06 m^2,
emittance 0.91, body at +40 C:

| Radiator sink | Off state (fed by 0.03 W/K) | On state with 20 W | Power needed to hold 0 C | to hold +20 C |
|---|---|---|---|---|
| -90 C | -59 C | +22 C | 13.8 W | 19.4 W |
| -60 C | -42 C | +31 C | 10.8 W | 16.5 W |
| -20 C | -13 C | +48 C | 4.5 W | 10.1 W |

- The link has two stable states. In the off state the frozen pipes deliver about 1 to 3 W
  and the radiator stays 13 to 59 K below freezing. The link cannot turn itself on.
- A frozen start by vapor does not rescue it. Warming a 290 J/K radiator (2 mm aluminum) from
  -40 to 0 C needs 11.6 kJ plus the radiated loss. The whole charge of two pipes delivers at
  most 2 x 0.87 g x 2.83 kJ/g = 4.9 kJ before all the water is ice at the cold end.
- The white-radiator sink temperatures in `orbital_heating.md` are all below 0 C (best case
  -1 C). So the environment does not thaw the radiator either.
- The payload reaches the facility frozen (up to 2 weeks unpowered). Row C therefore starts
  in the off state and stays there. In eclipse, the radiator needs 4.5 to 13.8 W to stay above
  0 C; at Jetson minimum power it freezes and latches again.
- Qualification "cold start" tests ramp the condenser sink back up (TFAWS 2023: heat applied
  "only during the up-ramp and hot dwell", VERIFIED). They do not cover a sink that stays
  below 0 C.

### 2.4 Is this a hazard to the Jetson on every eclipse exit
- Not an immediate one for rows B, C and D. The die sits on the port kickplate (GIVEN), so
  the pipes are parallel paths. A dried-out pipe returns the Jetson to the baseline aluminum
  path, and at that moment the plates are cold.
- A delayed one, if the hot case depends on the pipes. With the link latched off the body
  warms at (excess power) / 4.83 kJ/K, about 15 K per hour for 20 W of excess. The 45 C camera
  and 80 C Jetson surface limits are reached within one to three orbits unless power is
  reduced. The Jetson throttle point (about 99 C, SNIPPET in the conduction notes) is above
  the GIVEN 90 C limit and is not a control.
- A direct one for the vapor chamber (row A). There the die sits on the device. If the port
  plate is below 0 C while the Jetson is powered, the water leaves the die zone. A dry chamber
  is a thin hollow shell and is worse than the solid plate it replaced. Re-wetting a dry, hot
  evaporator at 6.3 W/cm^2 is the cold-start failure mode ("overtemperature of the
  electronics", vendor white paper, VERIFIED). Carry row A only if the model shows the port
  footprint above about +5 C in every powered case.
- The damage hazard is to the pipe, each cycle, not to the Jetson.

---

## 3. Safety thresholds

### 3.1 CONFIRMED by re-reading the source text

NASA-STD-5019A with Change 4 (text layer of the NASA standards PDF):
- Pressure vessel: a container "designed primarily for pressurized storage of gases or
  liquids" that also (a) contains stored energy of 19,307 J (14,240 ft-lb) or greater based on
  adiabatic expansion of a perfect gas, or (b) stores a gas with MDP greater than 690 kPa
  (100 psia), or (c) contains a gas or liquid in excess of 103 kPa (15 psia) that will create
  a catastrophic hazard if released. CONFIRMED.
- Sealed container definition. CONFIRMED.
- Section 6.1.4, NFC sealed containers: no hazardous material; loss of fluid not a
  catastrophic hazard; supports meet fracture control; typical alloys not susceptible to
  environmentally assisted or sustained-load cracking; leak before burst at MDP; no impervious
  coating; leak inspection; stored energy below 19,307 J; MDP of 152 kPa (1.5 atm) or less
  needs nothing more; above 152 kPa and up to 304 kPa (3 atm) needs a positive burst margin
  at 2.5 x MDP by analysis or a proof test at 1.5 x MDP minimum; above 304 kPa the class is
  not allowed. CONFIRMED. Small label error in the notes: these are items g, h and i, not g
  and i.
- Section 6.2.4, NFC NHLBB pressurized components, and section 7.2.4 naming "heat pipes"
  among pressurized components. CONFIRMED.
- MDP definition (not quoted in the notes): the highest pressure "considering maximum
  temperature"; for human-rated hardware it is a two-failure tolerant pressure. VERIFIED.
  This matters in section 4.2.

NASA-STD-5003 (1996, cancelled): pressure vessel at 14,240 ft-lb (19,310 J), 15 psia
(103.4 kPa) with a hazard, or MDP above 100 psia (689.5 kPa); sealed container below
14,240 ft-lb and below 100 psia; 1.5 atm or less acceptable, above 1.5 atm a safety factor of
2.5 by analysis or a proof test at 1.5 x MDP; heat pipes listed in 4.2.3.2.2. CONFIRMED.

NSTS 1700.7B ISS Addendum, Change 12, 2008-10-08: 208.4b (pressure vessels 2.0 x MDP), 208.4d
(lines and fittings of 1.5 inch outside diameter or more: 1.5 changed to 2.0), 208.4f
(meteoroid and debris protection, probability of no penetration 0.9999 or 0.99999^(A Y)),
208.5, 209.1 (hazardous materials shall not be released or ejected in or near the ISS unless
negotiated). CONFIRMED.

Added by the reviewer (VERIFIED): NASA-STD-5001B with Change 3 defines "special pressurized
equipment" as including batteries, heat pipes, cryostats and sealed containers, and sends
metallic pressurized components to ANSI/AIAA S-080. This upgrades the notes' SNIPPET.

### 3.2 UNRESOLVED
- Base NSTS 1700.7B paragraph 208.4 factors. Not opened. Reviewer memory (ASSUMED, not
  source-verified): lines and fittings below 1.5 inch diameter need an ultimate factor of 4.0
  and other components 2.5. A 6 to 8 mm heat pipe could be read as a small line. This does
  not threaten the design: an annealed copper tube of 6 mm x 0.4 mm bursts near 30 MPa
  (DERIVED, ASSUMED 210 MPa ultimate), about 130 times the 232 kPa MDP.
- ANSI/AIAA S-080 proof and burst factors for heat pipes. Not opened.
- SSP 51700 and the Aegis flow-down. Not opened. NASA-STD-5019A is an agency standard; the
  document that binds this payload is whatever Aegis flows down. The notes say this.
- Which class a stand-alone heat pipe takes (sealed container 6.1.4 or NHLBB 6.2.4). The
  standard names heat pipes under pressurized components. The fracture control board of the
  integrator decides. The notes offer both, which is correct.

---

## 4. Completeness of the safety case

The classification argument (not a pressure vessel, non-hazardous fluid, small stored
energy) is sound. The case is incomplete in these places.

### 4.1 Freezing expansion rupture -- treated as a qualification topic only
- MDP, leak before burst, proof and burst factors all address vapor pressure. They do not
  address ice. Water that freezes in a bridged bore can develop pressures far above the tube
  yield pressure of about 8 MPa (DERIVED, ASSUMED 60 MPa yield). A proof test at 1.5 x MDP
  (0.35 MPa) says nothing about this.
- The hazard report needs "freezing of contained fluid" as its own cause, with controls:
  charge mass limit and its verification per unit, qualification that covers the real cycle
  count and the real dwell (section 5), and a statement of the failure effect (a split in a
  frozen pipe releases 0.4 to 2.3 g of water after thaw; no fragments expected from annealed
  copper, ASSUMED).
- Ground phases are missing. In 1 g the water pools at the low end. Freezing in shipment or
  storage in an unqualified orientation is the pooled case the vendor warns about. Add a
  ground temperature limit (above 0 C) or a qualified freeze orientation.

### 4.2 Maximum design pressure at the true maximum temperature -- UNRESOLVED
- The notes test +55, +100 and +125 C and suggest that an MDP at +100 C or below avoids the
  proof test. MDP must be two-failure tolerant (5019A definition). A software throttle or a
  thermostat is not such a control. The +100 C option needs a passive worst-case hot
  prediction with failures, which no note contains.
- Hottest unpowered equilibrium found in the other notes (`orbital_heating.md` 6.2, single
  node, hot attitude): AZ-93 -21 C, clear anodize +17 C, black anodize +70 C, low-emittance
  finish with absorptance 0.10 +102 to +124 C, with absorptance 0.30 +212 to +242 C.
- Water pressure at those temperatures (DERIVED): 31 kPa at 70 C; 109 kPa at 102 C; 225 kPa
  at 124 C; 476 kPa at 150 C; 1.99 MPa at 212 C; 3.47 MPa at 242 C.
- So the +125 C basis bounds the three candidate kickplate coatings and black anodize. It does
  not bound a design that uses low-emittance exterior finishes, which
  `coatings_and_passive_options.md` carries for the cold case. Above 134 C the sealed-container
  class is lost. Above 164 C the vapor exceeds 690 kPa and the pressure-vessel question
  reopens. Soft solder at the pipe ends is also at risk above about 150 C (ASSUMED).
- Action: the model must report the hottest pipe temperature for unpowered full sun and for
  powered failure cases (Jetson stuck at 25 W with the link dried out). Set MDP from that
  number. Do the 1.5 x MDP proof test in any case; it is cheap for a tube.

### 4.3 Vapor chamber pressure load -- MISSING
On the ground a vapor chamber is loaded by outside pressure. In vacuum the inside pressure
always exceeds the outside. The plates of a 90 x 70 mm chamber are pushed apart by 99 N at
55 C, 639 N at 100 C and 1463 N at 125 C (DERIVED). The internal posts must be bonded and
rated in tension. The notes say the chamber qualifies "the same as for pipes". It does not;
a flat plate is not a tube. Ask the vendor for the maximum temperature in vacuum.

### 4.4 Release of water vapor or ice near optics -- partly covered
- The notes cover neighbor samples and paragraph 209.1. CONFIRMED as far as it goes.
- Missing: the payload's own lenses are a few centimetres from any pipe in the cavity
  (rows B and D). A release in the cavity can frost the optics until it sublimes, and a split
  pipe can shed ice, copper oxide or sinter particles into the cavity and the gimbal. This
  is a mission risk, not a safety hazard.
- Missing: the station external contamination requirement (SSP 30426, not opened, OPEN) is
  the document a review would cite, together with the corrected inventory of 1.4.

### 4.5 Fracture control classification of the pipe itself -- incomplete
- The notes classify the fluid boundary only. Section 6.1.4 item a(3) also requires that the
  container supports meet fracture control. Saddles, clamps, solder joints and the unsupported
  spans of a soft copper tube "bent round the motor" need their own classification (low
  released mass, contained, or fail-safe) and a launch vibration check.
- The cavity is open (INPUTS 3.3). A pipe or saddle that comes loose is not contained and is
  next to the rotating assembly.
- Copper against aluminum 6061 is a dissimilar-metal couple (ASSUMED outside normal limits
  without plating). The baseline already has copper end fittings, so this is not new, but the
  materials list must show it.

### 4.6 Meteoroid and debris -- adequately covered
A punctured water pipe is not a hazard under 208.4f. CONFIRMED. The exposed area of a pipe is
about 0.002 to 0.006 m^2. The effect is loss of a heat path only.

### 4.7 What a payload safety review would ask for (not listed as deliverables in the notes)
1. A hazard report for rupture or leakage of a sealed container or pressurized component,
   with causes: over-temperature, freezing, design margin, material or joint defect, impact.
2. MDP derivation with the maximum temperature and the two-failure argument.
3. Fluid identity and measured charge per unit; toxicity rating of the fluid for the cabin
   phases (water: none expected, ASSUMED).
4. Fracture control classification and rationale for the pipe and for its supports.
5. Burst-factor analysis or proof-test record, and a leak test record for each flight unit.
6. Freeze-thaw qualification report that envelopes the predicted minimum temperature, dwell
   and cycle count, plus acceptance cycling of the flight units.
7. Materials and processes list (copper alloy, solder or epoxy, plating), outgassing data.
8. Structural verification of the mounts for launch and for robotic handling loads.
9. A statement of the released mass and species for the contamination assessment.
10. The same items for any commercial heat pipe left inside a bought module.

The notes' question list for Aegis is good. Add: "Does a sealed two-phase device remove the
payload from a pre-approved or series safety envelope for this facility?" That cost, not the
physics, may be the real concern.

---

## 5. Cold-survival evidence

### 5.1 Sources -- CONFIRMED
- TFAWS 2023 (Thayer and Gehrig): "Over 1,500 passive freeze/thaw cycles"; acceptance over
  30 passive, over 10 powered, over 10 cold-start cycles; qualification over 120 passive, over
  450 powered, over 30 cold-start cycles; "over 650 combined cycles"; temperatures only
  "above and below 0C"; more than 1000 and 3000 pipes and more than 20 vapor chambers in
  space; 3 to 8 mm, 10 to 30 cm, 5 to 25 W, 10 to 25 W/cm^2. VERIFIED.
- NTRS 20180004476: 9 pipes per plate, 65 W each at 70 C; 15 ground cycles between -30 and
  70 C; 14 cycles on the ISS; -10 to about 38 to 40 C over 10 days; plate "inside" the ISS;
  start from frozen; 25 cm adverse elevation; "thousands of freeze/thaw cycles" in
  terrestrial tests. VERIFIED. Year 2017: VERIFIED from the vendor space datasheet.
- Vendor white paper: three modes; pool that bridges the bore; cumulative damage that ends in
  rupture; lean charge; flattening is worse. VERIFIED.
- "-60 to +200 C Survival", "+1 to +200 C Operation": VERIFIED on the vendor's general
  copper-water sheet (upgrade from SNIPPET). It is a catalog line for the general product,
  not a test report and not the space-grade sheet.

### 5.2 Two readings CORRECTED
- Old: 2800 powered cycles is "more than the 650 to 1500 published".
- New: the published POWERED count is about 460 (over 10 acceptance plus over 450
  qualification). The 650 is the sum of all three modes and the 1500 is passive only. The
  on-facility case is about 6 times the published powered count, not 2 to 4 times.
- Old: the pipes must survive "-80 C or the analysed minimum"; "any case where the pipes reach
  -80 C is already a lens failure".
- New: in row C the cold end of the pipe sits on a radiator that is decoupled from the body.
  It goes to the radiator's own sink. The orbital notes and reviews give about -77 to -93 C
  for a shaded white kickplate face and -137 to -140 C for a white zenith face at beta 75;
  the free-space reference for the body is -78 to -103 C. The qualification minimum for row C is about -90 to -140 C,
  and the pipe reaches it while the lenses can still be warm. The second sentence is wrong for
  row C.

### 5.3 Judgment of "survival at -80 C is argued from physics only"
The notes tag it OPEN and ask for vendor qualification. That is the right status. The
argument itself is reasonable but incomplete:
- Sound: the volume change happens at 0 C; ice contracts more than copper below 0 C (ASSUMED
  40 to 50e-6 against 15 to 17e-6 per K); copper has no ductile-to-brittle transition.
- Missing, dwell with a gradient. Qualification cycles have short dwells. Here the pipe is
  frozen for up to 2 weeks with one end colder than the other. Ice moves to the cold end by
  sublimation. Free-molecular lower bound for a 3.5 mm core, 0.2 m, 10 K difference (DERIVED):
  about 49 g per 14 days between -10 and -20 C (the whole charge moves in hours), about 1 g
  per 14 days between -50 and -60 C, 0.07 g between -70 and -80 C. So the charge collects at
  the cold end while the payload cools through -10 to -50 C. Depth of soak is not the driver;
  time with a gradient is. After the soak the evaporator is dry and all the water is one mass
  at the condenser. That is the powered freeze-thaw starting state, reached without power.
- Missing, attach materials. Tin-rich solders can transform or turn brittle in long cold
  soaks (ASSUMED); the notes mention joint stress only in general terms.
- Missing, ground freezing in 1 g (section 4.1).
- Verdict: UNRESOLVED. Ask the vendor for a long frozen dwell with an end-to-end gradient,
  followed by a start, at the row C minimum, not only for "-80 C survival".

---

## 6. Recommendation ranking -- CORRECTED

### 6.1 Row C is not "best value"
1. It needs exposed mounting-plate area. INPUTS 3.2: the goal is to MINIMIZE that area; using
   carrier space for cooling is the stated fallback. A 0.06 m^2 radiator is twice the payload
   footprint (0.030 m^2) and more than half of a 0.45 x 0.24 m carrier plate (SNIPPET size).
   Row C is the fallback with a switch added. It should be ranked as such.
2. Its off-facility value is small (about 5 K at -80 C, section 1.7).
3. Its on-facility behavior is a latch (section 2.3). As described, the radiator does not
   connect in the hot case after a cold transfer. This removes the reason for the row.
4. Every eclipse at reduced power is a powered freeze-thaw cycle, about 6 times beyond
   published powered qualification (section 5.2).
5. The radiator faces along the mounting-plate normal. `facility_boundary.md` and its review
   put structure in 30 to 90 percent of that view (ASSUMED). The sink there is OPEN, so the
   radiator capacity is OPEN. The rule against rejecting heat to neighbor payloads and the
   0.1 view-factor limit to station radiators both apply to it.
6. "Isolated from the pallet" answers the Aegis instruction not to sink heat into the
   facility. The ELC clause itself is about the facility-level payload (facility review).

### 6.2 The VCHP is dropped too early
The notes keep the VCHP "only as a sensitivity" and say it matters "only if the switch must
act above freezing". It must, on-facility:
- A plain copper-water pipe shuts off only when its condenser is below 0 C. By then the
  radiator is on its way to a latch, and the pipe is in the damaging mode.
- The lenses crack at -20 C, the visible camera needs -5 C to turn on, and the structure may
  sit between -20 and 0 C in eclipse. In that band a plain pipe is frozen or cycling through
  0 C on every orbit.
- A gas-loaded pipe with a set point of +5 to +15 C closes before the condenser freezes. The
  gas keeps vapor out of the cold condenser, so little water is lost to it (VERIFIED in the
  notes from the SPESIF 2009 paper), and it reopens by itself when the evaporator warms. It is
  the only device in the notes that shuts off above 0 C and does not latch.
- Costs the notes should state: a gas reservoir, gas pressure added to the MDP, a custom
  build at 6 to 8 mm scale, and less heritage in this size. The paraffin switch in
  `coatings_and_passive_options.md` is the other passive option that acts above 0 C.
- New rank: for row C, VCHP first, plain pipe only with a starter path (a parallel conductor
  or absorber sized to keep the radiator above 0 C at minimum power, which reduces the
  off-state ratio).

### 6.3 Rows B and D
- The benefit is real only with embedded or soldered ends (section 1.6).
- A fluid-free alternative is not compared. The port-starboard path is joint dominated
  (0.31 W/K through the backstop, conduction review). More bolts and a filler at the two
  backstop joints could reach the same order as a saddle-mounted pipe with no safety item.
  Do that comparison before a pipe is carried for row B or D.
- Carry B and D only if the model shows both pipe ends above 0 C whenever the Jetson is
  powered, or the vendor qualifies the powered cycle count.

### 6.4 Suggested order
1. Fluid-free measures (joints, coatings, utilization).
2. Rows B and D with embedded copper-water pipes, under the 6.3 condition.
3. Row C only as the owner's stated fallback, as a VCHP.
4. Row A (vapor chamber) low priority, under the section 2.4 condition and after 4.3.
Ammonia and the other fluids stay dropped. CONFIRMED.

---

## 7. Consistency with INPUTS.md and the other notes

Contradictions:
1. INPUTS 3.2 (minimize exposed mounting-plate area) against "Carry; best value" for a
   radiator on the mounting plate.
2. INPUTS 6 (the safety case must be researched before heat pipes are carried) against
   "Carry" while the governing document (SSP 51700 or the Aegis flow-down) is unread. The
   carry status is conditional on the Aegis answers.
3. Conduction notes (bolted end 0.3 / 0.8 / 3.0 W/K) against pipe end interfaces of 1.7 / 4 /
   20 W/K (section 1.6).
4. Script section 5 (0.8 / 1.4 / 4.0 W/K) against script section 4 and notes section 8
   (0.6 / 1.4 / 5 W/K).
5. Notes section 0 and 2.3 (-80 C as the cold requirement; pipes at -80 C imply a lens
   failure) against `orbital_heating.md` (decoupled white radiator at -77 to -140 C).
   Related: the orbital review calls -78 to -103 C a free-space reference that is "not a
   bound in either direction", so -80 C is not an analysed minimum.
6. Notes section 4.2 (+125 C as the highest case) against `orbital_heating.md` 6.2 (+102 to
   +242 C for low-emittance exteriors) and the coatings notes that carry such finishes.
7. Notes 4.4 item 4 and section 6 (inventory below 1 g per pipe) against the script geometry
   (0.4 to 2.3 g per pipe).
8. Notes section 0 item 5 (the switch helps most when the payload is cold off-facility)
   against INPUTS 2.1 (unpowered) and the orbital review (unpowered equilibrium is set by the
   surface mix): the benefit is about 5 K there.
9. INPUTS 3.1 and 4 (Jetson on the OUTER face of the port kickplate; strap 2 runs from the
   die area to the starboard kickplate) against row B, which does not say how a 6 to 8 mm
   pipe with a bend radius of 3 diameters gets from the outer face into the cavity and past
   the swept volume of the rotating assembly. Routing is OPEN, not shown.

Consistent with INPUTS: passive devices on stationary parts only; nothing on the rotating
assembly; no multilayer insulation; Jetson 25 W and 5 to 7 W levels; -20 C lens limit;
0.2 W/K strap replaced by the review value 0.133 W/K; transfer through the JEM airlock;
the 0.1 view-factor clause as quoted in `facility_boundary.md`.

---

## 8. Corrected values

| Where | Old | New |
|---|---|---|
| Water at +100 C | 100 kPa, below 1 atm | 101.4 kPa, equal to 1 atm |
| Water at +125 C | 220 to 232 kPa | 232 kPa |
| Stored energy, pipe | under 2 J | 0.1 to 1.6 J to 1 atm; 0.7 to 9 J to vacuum; 7 J vapor chamber |
| Stored energy at or below 1 atm inside | 0 J (script) | about 1 J to vacuum at 100 C |
| Fluid inventory per pipe | below 1 g | 0.4 to 2.3 g; vapor chamber about 1.6 g |
| On conductance per pipe | 0.6 / 1.4 / 5 W/K | same only with embedded ends; 0.14 / 0.37 / 1.3 W/K with strap-type bolted ends |
| Row B ratio to strap | 6 to 30 | 4.7 to 38 (notes' G); 1.1 to 9.8 (bolted ends) |
| Row B difference for 12 W | 8.1 / 5.8 / 2.6 K | 9.2 / 5.7 / 2.1 K (notes' G); 14.6 / 11.4 / 6.0 K (bolted ends) |
| Radiator loss reduction | 3 to 6 times | 4.4 times at a 0.03 W/K link; 1.6 to 2.4 times at 0.07 to 0.15 W/K |
| Off-facility benefit of the switch | "largest benefit" | about 5 K on an unpowered body at -80 C |
| Model form between 0 and 20 C | linear ramp of G, T_on 20 C | G_on above about 2 C with a power limit; T_on sweep 2 to 20 C; hysteresis; latch |
| Published powered freeze-thaw cycles | 650 to 1500 | about 460 powered (650 is all modes, 1500 is passive) |
| Cold qualification temperature | -80 C | -90 to -140 C at the radiator end (row C) |
| Temperature limit for no proof test | "+100 C or below" | up to 111.7 C (152 kPa), two-failure tolerant |
| Temperature limit of the sealed-container class | not given | 134.0 C (304 kPa); 164.4 C for 690 kPa |
| NFC sealed container item labels | g and i | g, h and i |
| Row C verdict | Carry; best value | Fallback only; VCHP or starter path needed |
| VCHP | sensitivity only | first choice for row C |

---

## 9. Sources opened by the reviewer (VERIFIED, text layer)

- NASA-STD-5019A with Change 4, revalidated 2025-09-05 (standards.nasa.gov, URL as in the
  notes).
- NASA-STD-5003, 1996, cancelled (standards.nasa.gov, URL as in the notes).
- NSTS 1700.7B ISS Addendum, Change 12, 2008-10-08 (EverySpec file
  NSTS_1700x7B_ISS_ADDENDUM.029652.pdf).
- NASA-STD-5001B with Change 3, 2022 (standards.nasa.gov).
- Thayer and Gehrig, TFAWS 2023 presentation PT-30 (tfaws.nasa.gov, URL as in the notes).
- NTRS 20180004476 (ntrs.nasa.gov, URL as in the notes).
- Vendor white paper on testing space copper-water heat pipes, 2020 (URL as in the notes).
- Vendor datasheet "Space Copper-Water Heat Pipes", 2023 (URL as in the notes).
- Vendor sheet "Copper Water Heat Pipes", 2023
  (1-act.com/wp-content/uploads/2023/05/Copper-Water-Heat-Pipes-WEB.pdf).

Not opened (claims that rest on them stay at the notes' tag): base NSTS 1700.7B, NSTS/ISS
18798B, SSP 51700, SSP 52005, SSP 57003, SSP 30426, ANSI/AIAA S-080, the SPESIF 2009 paper,
the news reports, the Wikipedia page.
