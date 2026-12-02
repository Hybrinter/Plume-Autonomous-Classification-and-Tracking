# Heat pipes and two-phase devices -- options, cold behavior, safety case

Topic: heat pipes, vapor chambers and related devices for the stationary parts of the payload,
and the safety case for flying them on an ISS external facility (TAMU-SPIRIT, ELC-3). Scoping
level only. This is research for strategy; it is not the thermal model.

Inputs: `INPUTS.md`, `research/conduction_network.md` and its review
`research/reviews/conduction_network_review.md`, `research/facility_boundary.md`,
`research/orbital_heating.md`. Numbers from those notes are unchecked scoping values; where the
review corrected a value, the corrected value is used here.

Tags (INPUTS.md section 0): GIVEN, DERIVED, VERIFIED (source opened and read), SNIPPET (search
result only), ASSUMED (engineering placeholder, often from general handbook knowledge), OPEN.

Numbers tagged DERIVED in sections 3, 4 and 8 come from
`research/scoping/heat_pipe_scoping.py` (numpy only). Run from the repository root with
`uv run python thermal_multi_node_sim/research/scoping/heat_pipe_scoping.py`.

---

## 0. Summary

1. Carry copper-water heat pipes and one copper-water vapor chamber as design options. Drop
   ammonia, other fluids, loop and oscillating heat pipes, and diodes. Variable-conductance
   heat pipes (VCHPs) are a second option only.
2. Copper-water is the right fluid for this payload. It is non-toxic and non-flammable. Its
   internal pressure is below 1 atm at +100 C and about 2.3 atm at +125 C. It accepts the
   Jetson heat flux. It works against gravity in ground tests, and it freezes below 0 C. A
   frozen pipe conducts only through its wall (about 0.01 to 0.03 W/K per pipe against 1 to
   5 W/K when it operates), so it acts as a free thermal switch. It has flight heritage inside
   the ISS (APTx, 2017) and more than 1000 pipes on satellites.
3. Safety: a copper-water pipe is very unlikely to be a pressure vessel under
   NASA-STD-5019A. Its stored energy is under 2 J against 19,307 J, and its MDP is under the
   690 kPa gas limit. It can meet the NFC sealed-container class (MDP not over 304 kPa,
   non-hazardous fluid, leak before burst). Above 152 kPa MDP it needs a 2.5 burst-factor
   analysis or a 1.5 x MDP proof test. If MDP is set at +100 C or below, it needs no proof test
   for that clause. Ammonia gives a 2.3 to 9.9 MPa MDP and is a toxic fluid that passes
   through the JEM cabin and airlock. Avoid it.
4. Cold: no test or flight evidence was found for copper-water pipes soaked at -80 C or
   colder. Published qualification is from about -55 to -30 C to +70 to +125 C, with 650 to
   1500 freeze-thaw cycles. The physics say the damage happens at the 0 C phase change and
   depends on the fluid charge, not on how cold the soak is. -80 C survival is therefore
   credible but OPEN, and it must be in the vendor qualification. The lenses fail at -20 C
   first in any case.
5. The largest benefit is a "radiator on a switch". Pipes couple the kickplates to an added
   radiator with 1 to 5 W/K. When the payload is cold the pipes freeze and the added radiator
   decouples: in the cold case its heat loss falls 3 to 6 times. Second: a pipe replaces the
   0.2 W/K Jetson strap (6 to 30 times its conductance). The vapor chamber under the Jetson
   saves only about 3 to 4 K.
6. Powered freeze-thaw each orbit (about 2800 cycles in 180 days) is more than any published
   qualification. If the pipes are kept, keep their condenser ends above 0 C on-facility, or
   qualify for that cycle count.

---

## 1. Device options

Typical values for lengths of 0.1 to 0.3 m and powers of 10 to 50 W. Most performance
numbers are ASSUMED from general heat-pipe knowledge unless tagged otherwise.

### 1.1 Constant-conductance heat pipe (CCHP), copper-water, sintered wick
- Size: 3 to 8 mm OD, 10 to 30 cm long, 5 to 25 W per pipe, 10 to 25 W/cm^2 heat flux
  (VERIFIED, TFAWS 2023 slide on design characteristics). Pipes can be bent and flattened;
  annealed copper is very soft (VERIFIED, same).
- Capacity: embedded pipes for the ISS APTx HiK plate carried up to 65 W each at 70 C,
  1 inch against gravity (VERIFIED, NTRS 20180004476). Capacity is low below about 20 C
  (VERIFIED, same: "carry only low powers at temperatures below ~20 C"). Operating range
  +1 to +200 C, survival -60 to +200 C (SNIPPET, ACT web PDF, not read).
- Heat flux: up to 50 W/cm^2; delta T 2 to 5 K; bend radius 3 x OD (VERIFIED, ACT space
  copper-water datasheet). Jetson: 25 W over an ASSUMED 20 x 20 mm source is 6.3 W/cm^2
  (DERIVED). This is well inside the copper-water limit.
- Pipe resistance: 0.1 to 0.4 K/W (ASSUMED). End-to-end conductance with two interfaces
  (DERIVED, script section 4): 5.0 W/K (soldered blocks), 1.4 W/K (clamped saddles),
  0.6 W/K (bolted saddles with bends). Interfaces dominate, as they do for the strap.
- Mass: about 25 to 35 g for a 6 mm x 0.25 m pipe, plus 20 to 50 g of saddles or blocks
  (ASSUMED/DERIVED from copper section).
- Gravity: works against up to about 25 cm adverse elevation (VERIFIED, NTRS 20180004476).
- TRL and heritage: TRL 8 after APTx (VERIFIED, ACT datasheet and NTRS 20180004476). More
  than 1000 pipes in space with more than 8 years heritage (Boyd US), and more than 3000
  (Boyd UK). More than 20 vapor chambers in space (VERIFIED, TFAWS 2023 slide 18, vendor
  claims). No ISS exterior flight of a copper-water pipe was found (OPEN).

### 1.2 CCHP, aluminum-ammonia, axial groove
- The standard spacecraft heat pipe, more than 40 years of heritage (VERIFIED, NTRS
  20180004476). Heat flux limit about 10 to 15 W/cm^2 (VERIFIED, same), which is marginal at
  the Jetson die. Capacity at 0.3 m: tens of W at 12.7 mm OD (ASSUMED). Mass about 0.1 to
  0.2 kg/m (ASSUMED).
- Ground test: it must be tested level, at about 2.5 mm adverse elevation. Capacity falls to
  zero at about 1 cm (VERIFIED, NTRS 20180004476). Bend radius is large and bends are
  difficult in small extrusions (ASSUMED).
- Ammonia heat pipes are used on the ISS exterior; they are kept external because they
  contain ammonia (VERIFIED, secondary: Wikipedia ARTE page). The Russian segment uses
  heat-pipe radiators (SNIPPET, NESC course).
- Verdict: technically good for transport, but unsuitable here because of safety (section 4).

### 1.3 Other fluids
| Fluid | Envelope | Useful range (ASSUMED) | Freezes (C) | Notes |
|---|---|---|---|---|
| Water | Cu, Monel, Ti | +20 to +200 | 0 | Expands about 9 percent on freezing (VERIFIED, ACT white paper "nearly 10%") |
| Ammonia | Al, SS | -60 to +60 (VERIFIED: about 60 C max for CCHP/LHP, NTRS 20180004476) | -77.7 (ASSUMED handbook) | Toxic; MDP 2.3 MPa at +55 C |
| Methanol | Cu, SS (not Al, ASSUMED) | -40 to +100 | -97.6 (ASSUMED) | Toxic, flammable; 353 kPa at +100 C |
| Acetone | Cu, Al, SS | -40 to +100 | -94.7 (ASSUMED) | Flammable; weak transport; 374 kPa at +100 C |
| Propylene | Al, SS | -100 to +60 | -185 (ASSUMED) | Supercritical above +91.6 C (ASSUMED): high MDP |
| Ethane | Al, SS | -150 to +20 | -183 (ASSUMED) | Supercritical above +32 C: drop |

Methanol and acetone do not freeze in the payload range, so they never act as a switch. Their
MDP at +100 C is above the 304 kPa sealed-container ceiling (section 4). They are flammable or
toxic, which matters inside the JEM and the cargo vehicle. Propylene and ethane are low-
temperature fluids with high MDP at room temperature. Drop all four.

### 1.4 Variable-conductance heat pipe (VCHP) with non-condensable gas (NCG)
- The NCG (for example argon) fills the condenser as the temperature falls. Below the set
  point the condenser is blanked, which gives passive shut-off. A VCHP also limits evaporator
  dry-out during a freeze, because the gas confines vapor flow to the active zone (VERIFIED,
  SPESIF 2009 ACT paper).
- Evidence: a titanium-water VCHP with argon NCG restarted after 15 days with the condenser
  frozen and again after 15 days fully frozen. Envelope diameter did not change (VERIFIED,
  SPESIF 2009, Ti CP-2, 12.7 mm OD). The freeze temperature is not stated in the text
  extracted (OPEN). A VCHP with a HiK plate flew inside the ISS as APTx payload 1 (VERIFIED
  existence, NTRS 20180004476; fluid and details OPEN).
- On to off ratio: G_on about the same as the CCHP; G_off about 0.02 to 0.05 W/K, from wall,
  wick and diffusion (ASSUMED). Set point width about 5 to 15 K (ASSUMED).
- Cost: a reservoir and more design and test, custom at this scale (ASSUMED). It adds gas at
  pressure; the stored energy is still small (DERIVED order of magnitude, like section 4.3).
- Benefit over copper-water CCHP: the set point can be well above 0 C (for example +10 C). This
  matters only if the switch must act above freezing. For the cold cases here, the 0 C freeze
  switch of a plain copper-water CCHP gives most of the benefit at lower cost and risk.

### 1.5 Diode heat pipe
- It blocks reverse heat flow (liquid or vapor trap). Here the only reverse-flow case is a
  sun-heated radiator feeding the body, and a frozen water pipe already blocks that when
  cold. Drop.

### 1.6 Vapor chamber (copper-water, flat)
- A 2D version of the same technology; welded copper plates with a sintered wick on one plate
  (VERIFIED, TFAWS 2023). More than 20 in space (VERIFIED, vendor claim).
- Use: spreader between the Jetson thermal plate and the port kickplate. The plain aluminum
  spreading resistance is 0.164 K/W average and 0.196 K/W maximum (review-corrected
  values). An ASSUMED 0.03 to 0.05 K/W vapor chamber saves about 3 to 4 K at 25 W (DERIVED,
  script section 5). The TIM (0.05 to 0.5 K/W) stays in series and can dominate.
- Mass: about 0.1 to 0.15 kg for 90 x 70 x 3 mm (ASSUMED). Freeze behavior and
  qualification are the same as for pipes. A flat geometry has a small vapor gap, which favors
  ice bridging (VERIFIED in principle: flattening worsens powered freeze-thaw damage, ACT
  white paper).

### 1.7 Loop heat pipe (LHP)
- Ammonia or propylene, metres of transport, 10 to 1000 W (ASSUMED). Miniature LHPs exist.
  More complex: it needs a compensation chamber and start-up heaters, and it uses ammonia.
  "Considerably more complex and expensive" (VERIFIED, NTRS 20180004476). The distances here
  are 0.1 to 0.3 m. Drop.

### 1.8 Oscillating (pulsating) heat pipe (OHP)
- Flown on small satellites (SDS-4, Japan, since 2012) and in ISS experiments since 2011
  (SNIPPET). TRL is mid. Performance depends on fluid fill and orientation, and the ground
  test does not represent flight (ASSUMED). Drop for flight. It is not mature enough to carry
  in a safety case.

---

## 2. Cold behavior

### 2.1 What happens below the freezing point
- Frozen copper-water pipe: no two-phase transport; heat goes only through the copper wall and
  the ice-filled wick (VERIFIED in words, NTRS 20180004476 "only transfer heat by conduction
  when the water is frozen").
- Off conductance per pipe (DERIVED, script section 3; wall and wick thickness ASSUMED):
  6 mm OD x 0.2 m: 0.016 W/K; 8 mm x 0.2 m: 0.028 W/K; 6 mm x 0.3 m: 0.011 W/K. On
  conductance is 0.6 to 5 W/K, so the ratio is about 40 to 300.
- Between 0 and about 20 C the pipe thaws but carries little power (vapor-pressure and
  viscous limits, VERIFIED qualitatively). Treat 0 to 20 C as a ramp from off to on.

### 2.2 Freeze modes and damage
From the ACT white paper and TFAWS 2023 (VERIFIED, both read):
- Static (unpowered, isothermal) freeze-thaw: the ice forms as granules inside the compliant
  sintered wick (about 50 percent porosity), and the wick flexes to take the volume change.
  More than 1500 passive cycles were performed (TFAWS 2023).
- Frozen start-up (cold start): power is applied from the cold dwell. Vapor can refreeze in
  the cold condenser, and the evaporator can dry out. Results depend on geometry, power,
  lengths and attached thermal mass. This is exactly the first power-on after transfer.
- Powered freeze-thaw: power stays on while the condenser cycles below 0 C. Liquid collects
  as a pool in the condenser and can bridge the bore; it is the most damaging mode. Damage is
  cumulative and can end in wall rupture. A low ratio of evaporator length to diameter helps;
  flattening makes it worse.
- Design rule: charge only enough water to saturate the wick, with no free puddle (ACT).
- A qualification protocol has been published (TFAWS 2023, Thermacore with SEAKR):
  acceptance is more than 30 passive, 10 powered and 10 cold-start cycles. Qualification is
  more than 120 passive, 450 powered and 30 cold-start cycles, in several orientations.
  Result: restart demonstrated, more than 650 combined cycles, no wick damage. The test
  temperatures are "above and below 0 C" and are not given in the slides (VERIFIED absence).
- APTx (VERIFIED, NTRS 20180004476): ground tests had 15 cycles from -30 to +70 C. On the ISS
  there were 14 more cycles from -10 to about +40 C over 10 days, inside the station. The
  pipes started up from frozen.
- Other vendor test ranges are -20 to +20 C and -45 to +125 C, with up to 1200 cycles and no
  deformation (SNIPPET, ACT pages).

### 2.3 Repeated soaks to -80 C or colder: assessment
- No published test or flight record was found for a copper-water heat pipe soaked at -80 C or
  colder (OPEN). The coldest published copper-water number found is a -60 C survival rating
  (SNIPPET). Qualification data found go to about -45 to -30 C.
- Physical argument (ASSUMED, not test evidence): the expansion happens once, at 0 C. Below
  0 C ice contracts faster than copper (linear CTE about 50e-6/K against 17e-6/K, ASSUMED),
  so a deeper soak adds little envelope strain. The risks that grow with depth are
  (a) CTE stress in the solder or epoxy joints to copper or aluminum blocks, (b) embrittlement
  of attach materials (not of the copper), and (c) a longer and harder cold start: more
  sensible heat must be supplied before the evaporator thaws.
- Number of cycles: off-facility gives few deep cycles (1 or 2 transfers). On-facility can
  give one freeze per orbit if a condenser end freezes in eclipse. That is about 2800 cycles in
  180 days (DERIVED, script section 7), more than the 650 to 1500 published.
- Ammonia freezes at -77.7 C (ASSUMED). Solid ammonia is denser than the liquid, so freezing
  is not an envelope risk (ASSUMED). Restart from frozen is still a design case.
- Bottom line: -80 C survival must be a vendor qualification requirement (non-operating
  soak, then a cold start). Do not assume it from the published data. Note that the lenses
  crack at -20 C (GIVEN). Any case where the pipes reach -80 C is already a lens failure,
  unless the lenses are protected by other means.

---

## 3. Where heat pipes could be used on this payload

Baseline values from `conduction_network.md` (review-corrected): strap end to end 0.133 W/K
nominal (0.082 to 0.176); port-starboard via backstop 0.31 W/K plus via mounting plate
0.37 W/K; kickplate to mounting plate 0.4 / 1 / 3 W/K each; Jetson spreading 0.164 K/W
average. Heat pipe link (DERIVED, section 1.1): 0.6 / 1.4 / 5 W/K (poor / nominal / good).

| Place | Device | Baseline | With pipe | Estimated benefit (DERIVED unless tagged) | Verdict |
|---|---|---|---|---|---|
| A. Jetson die to plate | Cu-water vapor chamber, 90 x 70 mm | 0.164 to 0.196 K/W spreading, 4.1 to 4.9 K | 0.03 to 0.05 K/W (ASSUMED) | 3 to 4 K lower die at 25 W; does not fix the TIM, and the die flux is out of scope (GIVEN) | Option, low priority |
| B. Jetson to starboard kickplate (replace strap 2) | 1 or 2 Cu-water pipes, 0.2 to 0.3 m, bent round the motor | 0.133 W/K | 0.6 to 5 W/K (6 to 30 x strap) | Port-starboard dT for 12 W: 14.8 K now, 8.1 / 5.8 / 2.6 K with pipe. The port side is about 3 to 6 K cooler and the starboard side (motor) about 3 to 6 K warmer (half of the 6.7 to 12.2 K reduction each, ASSUMED equal plate sinks) | Carry |
| C. Kickplates to an added radiator on the mounting plate | 2 to 4 Cu-water pipes | bolted 0.4 / 1 / 3 W/K | 1.4 to 5 W/K per pipe | 20 W through 1 W/K is a 20 K drop; with 2 nominal pipes, 7 K. In the cold the frozen pipes give 0.02 to 0.03 W/K and the radiator's added heat loss falls 3 to 6 x (script section 6) | Carry; best value |
| D. Isothermalize port, starboard, backstop | U-shaped pipe or pipes embedded in grooves across the joints | joint-dominated 0.3 to 0.8 W/K per joint | 1.4 W/K per crossing | Sun on the port plate at +beta and the Jetson are shared with the starboard plate and backstop; same dT reduction as row B. Plate bulk is already near-isothermal (in-plane 3.1 W/K) | Combine with B |
| E. Structure to backstop end fitting of strap 1 | short pipe | backstop spreading 0.25 to 0.5 K/W, 1.2 to 2.5 K at 5 W | about 0.1 K/W | 1 to 2 K. Strap 1 (rotating side) stays the bottleneck: pipes cannot cross the joint (GIVEN) | Drop |

Notes:
- Rows B and D together form a "thermal bus" across the cavity that ties the Jetson, the
  port plate (sun at +beta), the backstop and the starboard plate. This uses the whole
  radiating area for the hot case. The hot case is limited by radiating area (INPUTS
  section 7), so the bus helps only up to the radiating limit of the whole box. A larger area
  needs row C.
- Row C is the only place where the freeze switch has real value. Off-facility, a large white
  radiator that is needed for 50 W would make the cold case worse. Coupled by frozen pipes,
  with thermal isolators at its mounts, it nearly disappears from the cold balance
  (G_eff 0.024 W/K against 0.106 W/K hard-bolted for 0.06 m^2 at -60 C, DERIVED). On-facility
  in eclipse with the Jetson as a heater, the same switch keeps the Jetson heat in the body.
  Caveat: a condenser that freezes every eclipse is powered freeze-thaw (section 2.3).
- The switch does not heat anything. Off-facility the payload is unpowered (GIVEN). The switch
  only removes a heat leak; the body still settles at its own alpha/eps equilibrium.
- Row C must not put the radiator in view of ISS radiators or neighbor payloads (view factor
  0.1 maximum, SSP 57003 as quoted in facility_boundary.md). It must also not sink heat into
  the facility (GIVEN): isolate the radiator from the pallet.
- Camera hot case (strap 1, rotating side): heat pipes cannot help directly. The stationary
  end of strap 1 is already near the structure temperature. Only the backstop end-fitting
  interface and spreading (row E) are on the stationary side.

---

## 4. Safety requirements and hazards

### 4.1 What the documents say (as far as verified)

NASA-STD-5019A with Change 4 (fracture control, revalidated 2025; VERIFIED, full text
extracted and read):
- Pressure vessel: a container "designed primarily for pressurized storage of gases or
  liquids" that also (a) has stored energy of 19,307 J (14,240 ft-lb) or more, based on
  adiabatic expansion of a perfect gas, or (b) stores a gas with MDP over 690 kPa (100 psia),
  or (c) contains gas or liquid above 103 kPa (15 psia) whose release would be a catastrophic
  hazard. "Pressure vessels as defined by NASA are always fracture critical."
- Sealed container: a single, independent container, not part of a pressurized system,
  "sealed to maintain an internal non-hazardous environment" that is not a pressure vessel.
- NFC (non-fracture-critical) sealed container, section 6.1.4. All of these must be met:
  (a) no hazardous material, loss of fluid not a catastrophic hazard, supports meet fracture
  control; (b) a common aerospace alloy not susceptible to environmentally assisted cracking
  or sustained-load cracking; (c) leak before burst (LBB) at MDP; (d) no impervious coating
  that hides leakage; (e) leak inspection; (f) stored energy below 19,307 J;
  (g) if MDP is over 152 kPa (1.5 atm) and up to 304 kPa (3 atm), positive burst margin at
  2.5 x MDP by analysis, or a proof test at 1.5 x MDP or more; (i) above 304 kPa the part
  cannot be in this class. The container itself needs no NDE.
- NFC NHLBB pressurized components, section 6.2.4 (non-hazardous leak before burst): metallic
  pressure walls of containers and lines with non-hazardous fluid that leak rather than burst.
  The leak must not be catastrophic or release hazardous fluid, there must be no
  repressurization cycles that grow cracks, the alloy and processes must be controlled, and
  re-flight hardware must be leak checked.
- Section 7.2.4 names heat pipes among pressurized components ("valves, filters, regulators,
  heat pipes, and heat exchangers"). They are fracture critical only if they carry hazardous
  fluids or if loss of pressure is a catastrophic hazard. Then: 100 percent NDE of fusion
  joints after proof, proof at 1.5 x MDP or more, and process approval by the fracture board.
- Hazardous fluid: one whose release is a catastrophic hazard (fire, explosion, toxic
  atmosphere, and similar).

NASA-STD-5003 (1996, cancelled, predecessor; VERIFIED, read): sealed container definition
with stored energy below 14,240 ft-lb (19,310 J) and internal pressure below 100 psia. The same
1.5 atm rule applies: above 1.5 atm, a 2.5 safety factor or a proof test. Heat pipes are listed
among "lines, fittings and components" (section 4.2.3.2.2), with the same fracture-critical
trigger as in 5019A.

NSTS 1700.7B ISS Addendum, Change 12, 2008 (VERIFIED, read):
- 208.4b: the minimum factor of safety for ISS payload pressure vessels is 2.0 x MDP.
- 208.4d: pressurized lines, fittings and components; the ISS changes the factor for lines of
  1.5 inch OD or greater from 1.5 to 2.0. The base NSTS 1700.7B table was not read (OPEN).
- 208.4f: an external payload with pressure vessels or other hardware that would create a
  hazard if impacted must have meteoroid and debris protection (via SSP 52005 section 5.1.5).
- 208.5: sealed compartments must withstand ascent, descent and emergency
  depressurization differentials.
- 209.1: "Hazardous materials shall not be released or ejected in or near the ISS," unless
  this is negotiated with the ISS Program.
- 209.2: flammable materials control, including the airlock environment.

NSTS/ISS 18798B (interpretation letters, 1997; VERIFIED, read in full text): it has no letter
on heat pipes. The fracture-control letter on sealed containers (TA-94-057) was folded into
NASA-STD-5003.

Not verified (OPEN):
- SSP 51700 (current ISS payload safety policy). No public copy was found. SSP 51700 has
  replaced the NSTS 1700.7B ISS Addendum for new payloads (ASSUMED, from a JSC change-log
  snippet). The owner must get the current revision from Aegis.
- SSP 57003 (external payload IRD) heat-pipe clauses: only the thermal clauses quoted in the
  Proposers Guide are known (facility_boundary.md).
- SSP 52005 Rev C: a copy was fetched, but it is a scanned image and could not be read.
- AIAA S-080A covers heat pipes as special pressurized equipment (SNIPPET, ANSI preview).
  Its proof and burst factors were not read (OPEN).
- JSC toxicology hazard levels (JSC 26895-type ratings, SMACs) for ammonia and methanol in the
  cabin (OPEN).

### 4.2 Internal pressure at survival temperatures (DERIVED from ASSUMED Antoine fits)
| Fluid | +55 C | +100 C | +125 C | Sealed-container class (MDP not over 304 kPa)? |
|---|---|---|---|---|
| Water | 16 kPa | 100 kPa | 220 to 232 kPa | Yes. No proof needed if MDP is set at +100 C or below; 1.5 x MDP proof or 2.5 burst analysis if MDP is at +125 C |
| Methanol | 69 kPa | 353 kPa (extrap.) | about 740 kPa (extrap.) | Yes only if MDP is set below about +95 C; otherwise NHLBB |
| Acetone | 97 kPa | 374 kPa | 686 kPa | Same as methanol |
| Ammonia | 2.31 MPa | 6.3 MPa (extrap.) | 9.9 MPa (extrap.; Tc 132.4 C, ASSUMED) | No. Above 690 kPa; toxic; at best a fracture-controlled pressurized component |
| Propylene | about 2.3 MPa (ASSUMED) | supercritical | supercritical | No |

The water values at 100 C (99.8 kPa from the fit against 101.3 kPa exact) check the fit.
Water at 125 C is 232 kPa from steam tables (ASSUMED), and the fit gives 220 to 223 kPa.

### 4.3 Stored energy (DERIVED, script section 2)
E = P V / (k - 1) (1 - (Pa / P)^((k - 1) / k)), k = 1.3, expansion to 1 atm:
- 6 mm x 0.3 m pipe (2.9 cm^3 vapor): water at 125 C 0.4 J; ammonia at 125 C 62 J.
- Vapor chamber, 9.5 cm^3: water at 125 C 1.3 J; ammonia at 125 C 204 J.
- All are 2 to 5 orders of magnitude below 19,307 J. Stored energy is not the issue. Fluid
  hazard and MDP decide the classification.

### 4.4 Hazards a safety review considers
1. Rupture or burst (structural): copper-water is low risk with MDP under 2.3 atm at +125 C.
   Ammonia is high: MDP 2.3 to 9.9 MPa, fracture control and a proof test apply.
2. Toxic release: ammonia is corrosive and an eye and lung irritant. EVA crews take
   precautions, and a 2021 spacewalk treated possible ammonia flakes on a suit as a
   contamination case. Sunlight bake-out was the remedy and the airlock was checked
   (VERIFIED, news reports of the March 2021 EVA). The payload is built into the transfer tray
   inside the JEM and goes through the JEM airlock (VERIFIED, facility_boundary.md section 4).
   Any fluid therefore has a habitable-volume exposure path. Ammonia devices on the ISS are
   kept external for this reason (VERIFIED, secondary).
3. Flammable release: methanol and acetone (inside the cargo vehicle and the JEM).
4. Contamination of station surfaces and neighbors: TAMU-SPIRIT is a materials-exposure type
   facility. A water or organic vapor release could deposit on neighbor samples and optics.
   209.1 forbids release near the ISS unless it is negotiated. The water inventory of a pipe is
   a fraction of a gram (ASSUMED, wick saturation only). It is non-toxic and sublimes.
5. Freezing damage: rupture from an ice bridge (powered freeze-thaw), then fluid release.
   Answered by charge control and qualification (section 2.2).
6. Over-temperature: launch and transfer worst case (cargo vehicle, sun on the tray). Choose
   the MDP temperature to bound all of them.
7. Meteoroid and debris impact (208.4f): a pipe that is punctured must not create a hazard.
   With water it does not; with ammonia it might.
8. Materials compatibility and NCG generation: copper-water is compatible. Aluminum-water is
   not; it generates hydrogen (ASSUMED handbook). Methanol-aluminum is poor (ASSUMED). Ti-water
   generates gas until it is passivated (VERIFIED, SPESIF 2009). NCG growth causes loss of
   performance, not a safety issue.
9. Outgassing of attach materials (solder flux, epoxy, thermal pads) on an optical payload:
   the normal ASTM E595 screen (ASSUMED).
10. Commercial parts: commercial Jetson heatsinks often contain copper-water heat pipes made
    for terrestrial use (ASSUMED). They may be overcharged and not freeze-tolerant (VERIFIED
    in principle: ACT says space pipes need different charge and processes). A fan heatsink or
    COTS pipe left on the module would be an unqualified pressurized item. Remove it or
    declare it.

---

## 5. Precedent

| Item | Builder | Where | Fluid | Qualification | Tag |
|---|---|---|---|---|---|
| APTx payload 2: HiK plate with 9 embedded Cu-water pipes, 65 W each | ACT with NASA MSFC and JSC (ISS Technology Demonstration Office) | Inside the ISS, 2017, 10 days | Water | 15 ground freeze-thaw cycles -30 to +70 C; 14 on orbit -10 to +40 C; restart from frozen | VERIFIED |
| APTx payload 1: VCHP with HiK plate | ACT with NASA | Inside the ISS | OPEN | OPEN | VERIFIED existence |
| ARTE heat pipe demonstrator | Argotec with ASI | Inside the ISS (MSG), 2016 | Low-toxicity fluid | OPEN | VERIFIED (secondary) |
| Cu-water pipes and vapor chambers on satellites | Boyd US, Boyd UK (Thermacore), ACT | > 1000 and > 3000 pipes; > 20 VCs; TESS and SWOT named with "?" on the slide | Water | Customer protocols, e.g. TFAWS 2023 | VERIFIED (vendor claims) |
| Ammonia heat pipes on the ISS exterior; Russian segment heat-pipe radiators | various | External | Ammonia | OPEN | VERIFIED secondary / SNIPPET |
| Ti-water VCHP for a lunar radiator | ACT | Ground | Water + argon | 15-day freezes, restart | VERIFIED |
| OHP on SDS-4 small satellite | JAXA | Orbit, 2012 on | OPEN | OPEN | SNIPPET |
| Loop heat pipe experiment for the JEM | Japanese team | Planned 2018 | OPEN | Ground thermal vacuum | SNIPPET |

No copper-water heat pipe on an ISS external payload, MISSE-type carrier or TAMU-SPIRIT was
found (OPEN). This is the main gap in precedent. Ask Aegis whether any MISSE-FF or TAMU-SPIRIT
carrier has flown one.

---

## 6. Why the facility provider would be worried, and answers

| Likely concern | Answer (design choice or evidence) |
|---|---|
| "A heat pipe is a pressure vessel; it brings fracture control, proof tests and a heavy safety data package for our facility." | Use copper-water. Stored energy is under 2 J against 19,307 J; MDP is about 1 atm at +100 C. It is not "designed primarily for storage", and its MDP is far below 690 kPa. Classify it as an NFC sealed container (NASA-STD-5019A 6.1.4) or as NFC NHLBB (6.2.4). Give the MDP basis and the LBB rationale. |
| "Ammonia: toxic in the JEM, airlock and cargo vehicle, and on EVA suits." | Do not use ammonia or any toxic or flammable fluid. State it in the hazard report. Water is not a hazardous material. |
| "A freeze can burst the pipe during the unpowered weeks." | Vendor qualification to the payload's predicted minimum (ask for -80 C or the analysed minimum, non-operating), static, cold-start and powered freeze-thaw cycles per the published protocol. Charge limited to wick saturation. 100 percent acceptance freeze-thaw and leak check of flight units. |
| "Fluid release will contaminate neighbor experiments." | Inventory below 1 g of water per pipe (ASSUMED). It is non-toxic and sublimes; LBB means a leak, not a burst. Quote the total mass. 209.1 negotiation if needed. |
| "Over-temperature during transport or in the sun." | Set MDP at the maximum predicted temperature plus margin (for example +125 C gives 232 kPa). Proof test to 1.5 x MDP or show a 2.5 burst factor, even if not required. |
| "Commercial parts of unknown pedigree." | Buy space-grade pipes from a vendor with heritage (ACT, Boyd). Remove the commercial Jetson heatsink. Get material certificates, process controls and a leak check (TFAWS QA list). |
| "Debris impact or puncture." | Water release is not a hazard (208.4f trigger not met). Route pipes inside the structure where possible. |
| "Verification cost to us." | The payload owner provides the vendor's acceptance and qualification data and the classification rationale in the Aegis format. |

### Questions for the owner to put to Aegis
1. Which safety document set and revision applies to TAMU-SPIRIT payloads: SSP 51700, NSTS
   1700.7B ISS Addendum, or an Aegis facility safety requirement? May we have the relevant
   pressure-system and sealed-container clauses?
2. What specifically was the safety concern about heat pipes: pressure classification, the
   fluid (ammonia), freezing, contamination, or verification effort?
3. Would a copper-water heat pipe with MDP under 1.5 atm (or under 3 atm with a proof test)
   be accepted as an NFC sealed container under NASA-STD-5019A 6.1.4, with no pressure-vessel
   treatment?
4. Is water accepted as a non-hazardous fluid for the JEM cabin, airlock and cargo-vehicle
   phases? What total fluid mass limit applies, if any?
5. What maximum temperature must we use for MDP (launch, cargo vehicle, transfer tray, on-
   facility)?
6. What freeze-thaw and cold-start qualification would you accept? Is vendor heritage data
   enough, or do we need unit-level testing at our minimum temperature?
7. Has any MISSE-FF or TAMU-SPIRIT carrier flown heat pipes or vapor chambers before?
8. Is a separate radiator on the mounting plate, coupled by heat pipes and isolated from the
   pallet, acceptable for view-factor, specular and "no heat into the facility" rules?
9. Is a commercial module with a factory heat pipe (for example a Jetson heatsink) a safety
   item for you?

---

## 7. Vendors, cost, lead time, ground test

- Vendors: Advanced Cooling Technologies (ACT, Lancaster PA; space copper-water, HiK plates,
  VCHPs, CCHPs, LHPs; AS9100; VERIFIED datasheet). Boyd, US and UK, formerly Aavid Thermacore
  (VERIFIED TFAWS slide). Others with space ammonia CCHP lines (ASSUMED, not needed).
- Cost and lead time: no published figures were found (OPEN). ACT says advanced manufacturing
  has shortened lead times, with no numbers (SNIPPET). Order of magnitude for planning only:
  custom space-grade pipes with acceptance tests cost thousands of USD per unit plus NRE for
  qualification, with lead times of a few months (ASSUMED; ask for a quote).
- Ground test: copper-water pipes work against up to about 25 cm adverse elevation (VERIFIED),
  and the acceptance protocol tests them in adverse-gravity and gravity-neutral orientations
  (VERIFIED, TFAWS). The thermal-vacuum test can use any orientation, but the worst orientation
  (evaporator above condenser) must be either tested or shown not to matter. Ammonia grooved
  pipes need a level test within about 2.5 mm (VERIFIED). This is a further reason to prefer
  copper-water in a small payload that is tested as a unit.
- Thermal-vacuum: the test must include a cold soak below 0 C, a cold start from that soak
  (simulating the first power-on after transfer), and an eclipse-like condenser freeze if
  the design allows one.

---

## 8. Recommendation for the thermal model

Carry (as switchable design options):
1. Copper-water CCHP links for rows B, C and D of section 3. Represent each as a
   temperature-dependent conductor between the evaporator node and the condenser node:
   - G(T) = G_off + (G_on - G_off) * s(T), with s = 0 for T_sw < 0 C,
     s = ((T_sw - 0) / (T_on - 0)) for 0 <= T_sw <= T_on, s = 1 above T_on.
   - T_sw = the lower of the two end temperatures (a frozen condenser blocks the pipe).
   - G_off = 0.01 / 0.016 / 0.03 W/K per pipe (low / nom / high), DERIVED.
   - G_on = 0.6 / 1.4 / 5 W/K per pipe, end to end, including the interfaces, DERIVED.
   - T_on = 20 C nominal (sweep 10 to 30 C), ASSUMED.
   - Transport limit: Q <= Q_max(T), ASSUMED 10 W at 20 C rising to 30 W at 50 C per 6 mm pipe;
     clip Q and report when it is reached.
   - Add the copper mass to the end nodes (about 0.03 kg per pipe).
   - Flag in the output every orbit in which T_sw crosses 0 C with power on (powered freeze-
     thaw count).
2. Copper-water vapor chamber under the Jetson (row A): replace the 0.164 K/W spreading
   conductor with 0.03 / 0.05 / 0.08 K/W (ASSUMED). It is a fixed conductor in the hot case;
   use the frozen value (about the copper plate value) below 0 C. Low priority; include only
   if die margin is short.
3. VCHP variant of item 1, only as a sensitivity: the same form with T_on replaced by a set
   point T_s (sweep 0 to 20 C), width 10 K, and G_off 0.02 to 0.05 W/K. Run it only if the
   CCHP freeze switch acts too late (that is, if the cold case needs shut-off above 0 C).

Drop: aluminum-ammonia CCHPs, methanol, acetone, propylene and ethane pipes, diode heat pipes,
loop heat pipes, oscillating heat pipes, and any pipe on the imaging assembly (GIVEN: pipes
cannot cross the rotating joint). Drop row E.

Model studies to run with these options:
- Hot case: radiator area needed with and without rows B, C and D (does the bus let the
  existing kickplates and backstop reject 50 W, and how much radiator does row C need?).
- Off-facility cold case: body equilibrium with an added radiator bolted, against the same
  radiator on frozen pipes.
- On-facility eclipse: does the condenser end freeze each orbit (powered freeze-thaw count),
  and does the Jetson keep the body warm when the radiator switches off?
- First power-on after transfer: cold start from the off-facility minimum.

---

## 9. Open items

1. Any test or flight evidence for copper-water pipes at -80 C or colder (vendor question).
2. Current SSP 51700 text and the Aegis facility safety requirements (Aegis question).
3. AIAA S-080A proof and burst factors for heat pipes; SSP 52005 clauses (document access).
4. Base NSTS 1700.7B 208.4d factors table (not read).
5. Vendor cost, lead time, and Q_max(T) curves for 6 to 8 mm pipes (quote).
6. Any precedent of heat pipes on MISSE-FF or TAMU-SPIRIT (Aegis question).
7. Freeze temperature in the SPESIF VCHP tests (not in the text extracted).
8. Whether the Jetson module as procured has a heat pipe heatsink (owner question).

---

## Sources opened (VERIFIED)

- NASA-STD-5019A w/ Change 4, revalidated 2025-09-05:
  https://standards.nasa.gov/sites/default/files/standards/NASA/w/CHANGE-4/4/NASA-STD-5019A-w-Change-4-Revalidated-2025-09-05.pdf
- NASA-STD-5003 (1996, cancelled):
  https://standards.nasa.gov/sites/default/files/standards/NASA/Baseline/0/NASA-STD-5003-10-7-96-Cancelled.pdf
- NSTS 1700.7B ISS Addendum, Change 12 (2008), EverySpec copy:
  https://everyspec.com/NASA/NASA-NSTS-ISS-PUBS/NSTS_1700x7B_ISS_ADDENDUM_4064/
- NSTS/ISS 18798B Interpretations (1997), Abbott Aerospace copy:
  https://www.abbottaerospace.com/downloads/nasa-nsts_18798_revb-interpretation-of-nsts-iss-payload-safety-requirements
- Thayer and Gehrig, "Copper/Water Heat Pipe Qualification Testing for Spaceflight Hardware",
  TFAWS 2023: https://tfaws.nasa.gov/wp-content/uploads/TFAWS23-PT-30-Presentation.pdf
- ACT white paper, "Testing Considerations for Space Copper-Water Heat Pipes" (2020):
  https://www.1-act.com/wp-content/uploads/2020/11/Testing-considerations_-Space-Copper-Water-white-paper.pdf
- ACT datasheet "Space Copper-Water Heat Pipes" (2023):
  https://www.1-act.com/wp-content/uploads/2023/05/ACT-Space-Copper-Water-Heat-Pipes.pdf
- ACT/NASA, "Copper-Water and Hybrid Aluminum-Ammonia Heat Pipes ...", NTRS 20180004476:
  https://ntrs.nasa.gov/api/citations/20180004476/downloads/20180004476.pdf
- ACT, "VCHP Heat Pipe Performance after Extended Periods of Freezing", SPESIF 2009:
  https://www.1-act.com/wp-content/uploads/2013/01/SPESIF-2009-VCHP-Heat-Pipe-Performance-after-Extended-Periods-of-Freezing.pdf
- Wikipedia, "Advanced Research Thermal Passive Exchange" (secondary).
- News reports of the March 2021 ammonia EVA precautions (phys.org, Digital Trends;
  search-level summaries, secondary).

Search results only (SNIPPET): ACT "Copper Water Heat Pipes WEB" PDF (-60 to +200 C
survival); ANSI preview of AIAA S-080A (heat pipes in scope); NESC heat pipe course
(Russian segment radiators); SDS-4 OHP; JEM LHP experiment; NLR water CubeSat heat pipes;
SSP 52005C (fetched, scanned image, unreadable).
