# Review of `research/conduction_network.md` (internal conduction network)

Scope: independent check of the scoping notes and of `research/scoping/conduction_scoping.py`.
Inputs used: `INPUTS.md` and the two checked files only. No web source was opened. Handbook
values quoted below are from the reviewer's memory and are tagged ASSUMED. The checked files
were not edited. Re-derivations are in `research/scoping/check_conduction_network.py`
(standard library only; it does not import the checked script).

Verdict words: CONFIRMED (reproduced independently), CORRECTED (old and new value given),
UNRESOLVED (depends on an OPEN input or cannot be settled at scoping level).

## 0. Summary

- The script runs and reproduces every number in the notes. The arithmetic is sound.
- No GIVEN value is used wrongly in a way that changes a conclusion. Four small misreadings
  or tag errors are listed in section 1.
- Three numerical statements need correction (section 2): the Jetson spreading value is the
  maximum, not the average; the "about 7 W through strap 1" row does not follow from the
  notes' own nominal network (4.9 W); the motor-path nominal and high values are not
  supported by the listed elements when shaft and bearings are taken in series.
- The largest weakness is not an arithmetic error. The radiative path from the imaging
  assembly to the cavity is carried as an ASSUMED lump (0.05 / 0.10 / 0.20 W/K), is the same
  size as the strap, takes 37 percent of the camera heat in the notes' own nominal case,
  and is absent from the conductor table. Finding (a) depends on it.

## 1. Consistency with INPUTS.md

Checked and correct: pad areas (1.50e-3 and 7.50e-4 m^2), strap length and rating, kickplate
dimensions, Jetson on port, motor on starboard, both straps' end points, EPS on the mounting
plate, component masses, all powers, all limits used (45 C visible camera, 70 C motor, 90 C
die, -20 C lens), conductivities and specific heats. The mass budget sums to 6.097 kg and
the imaging assembly to 1.000 kg.

Misreadings and tag errors:

1. Strap 2 rating is written as GIVEN. INPUTS tags it ASSUMED ("the same rating applies to
   each strap"), and its length is not given. Its end-to-end 0.13 W/K is ASSUMED, not DERIVED.
2. Lens cover is listed as a node "off-facility only". INPUTS says the cover is attached to
   the mounting plate. It is hardware in both phases; only the lens view of it changes.
   Keep its mass and its surfaces on-facility.
3. Backstop orientation. The script uses 0.110 m as the span between the kickplates and
   0.150 m as the conducting width. INPUTS does not say which dimension spans. With the
   other reading (span 0.125 m clear, width 0.110 m) the 6 mm backstop is 0.88 W/K instead
   of 1.37 W/K and the kickplate-backstop-kickplate chain is 0.275 instead of 0.309 W/K.
   Effect is small because the joints dominate. Owner question, not an error.
4. Mounting plate. The mass budget gives it the 0.876 kg remainder (about 10.8 mm at
   0.20 x 0.15 m) but the conduction estimate uses a 6 mm web. Both are ASSUMED and they
   are not the same plate. INPUTS does not say that the mounting plate is inside the 6.1 kg
   or that the kickplates bolt to it; both are assumptions the notes do not flag.

Not flagged in the notes but relevant: the starboard kickplate has a motor cut-out. If it is
a through cut-out the plate loses 0.165 kg (150 J/K) and part of its in-plane section.

## 2. Arithmetic and physics

| Item | Notes | Reviewer | Verdict |
|---|---|---|---|
| Strap copper section | 64 mm^2 | 64.1 mm^2 | CONFIRMED |
| Strap end-to-end, low / nom / high | 0.082 / 0.133 / 0.176 W/K | same | CONFIRMED |
| 10 W rise, strap only | 122 / 75 / 57 K | same | CONFIRMED |
| Required G table (sec. 3) | 0.23 to 3.3 W/K | same | CONFIRMED |
| Gap pads vis | 2.2 / 9.0 / 36 W/K | 2.25 / 9.0 / 36 | CONFIRMED |
| Gap pads SWIR | 1.1 / 4.5 / 18 W/K | 1.12 / 4.5 / 18 | CONFIRMED |
| Jetson spreading, 20 x 20 mm source | 0.20 K/W, 4.9 K, called "average" | average 0.164 K/W, 4.1 K; maximum 0.196 K/W, 4.9 K | CORRECTED (label) |
| Fin efficiency kickplate | mL 0.23, 0.98 | mL 0.230, 0.983 | CONFIRMED |
| Fin efficiency backstop 3 / 6 mm | 0.98 / 0.99 | 0.978 / 0.989 | CONFIRMED |
| Port-starboard coupling | about 0.8 W/K | 0.81 W/K | CONFIRMED |
| Capacitance imaging / structure / total | 763 / 4069 / 4832 J/K | same | CONFIRMED |
| INPUTS 5.5 kJ/K is 14 percent high | 14 percent | 13.6 percent | CONFIRMED |
| Imaging time constant | 42 to 85 min | 42.4 and 84.8 min at 0.30 and 0.15 W/K; 24 to 90 min over the notes' own G range | CORRECTED (range) |
| Structure time constants | 151 / 45 / 14 min | same | CONFIRMED |
| Motor shaft | 0.023 W/K | 0.0226 (k 16); 0.0204 with the INPUTS value 14.4 | CONFIRMED |
| Rotor-stator radiation | 0.004 W/K | 0.0040; 0.0024 with two-surface emittance | CONFIRMED (minor) |
| Motor path total | 0.01 / 0.04 / 0.15 W/K | 0.011 / 0.019 / 0.024 from the listed elements in series | UNRESOLVED, see below |
| Imaging rise against motor path | 41 / 37 / 26 K | same arithmetic | CONFIRMED |
| Motor rise above kickplate | 3 / 10 / 33 K | 3.3 / 10 / 33.3 K | CONFIRMED |
| Front element loss, drop | 0.25 W; 2.5 to 25 K | 0.249 W; 2.5 / 8.3 / 24.9 K | CONFIRMED (arithmetic) |
| Strap 1 row in sec. 9 | about 7 W, 37 to 50 K | 4.9 W, 36.6 K at nominal | CORRECTED |
| Strap 2 share of Jetson heat | 5 to 11 percent | 7 to 10 percent nominal; up to 19 percent with low joints and a high strap | CONFIRMED with wider range |

Notes on the corrected and unresolved rows:

- Jetson spreading. The script formula `eps*tau/sqrt(pi) + (1 - eps)*phi/sqrt(pi)` is the
  Lee maximum (source centre) expression. The average expression is
  `eps*tau/sqrt(pi) + 0.5*(1 - eps)**1.5*phi`. For the die limit the maximum is the right
  one to use, so the 4.9 K stands for that purpose; only the label is wrong. Half-space
  checks (0.133 isothermal, 0.143 K/W isoflux) bracket it from below as expected. If a
  63 x 40 mm transfer plate is used the value falls to about 0.065 K/W. Source size is
  ASSUMED and the result scales about as 1 / (source radius).
- Imaging time constant. 42 and 85 min are correct for 0.30 and 0.15 W/K. The notes' own
  ranges (strap 0.082 to 0.176, motor 0.01 to 0.15, radiation 0.05 to 0.20) give 0.14 to
  0.53 W/K, so 24 to 90 min, nominal 47 min. Section 3 says "40 to 85", section 8 says
  "42 to 85". The single-lump value also hides the lens lag behind the camera
  (182 J/K over 0.1 to 0.6 W/K = 5 to 30 min). The motor rotor mass is not in the imaging
  lump.
- Strap 1 heat. With the notes' nominal 0.133 + 0.04 + 0.10 = 0.273 W/K the split of 10 W is
  strap 4.9 W, motor 1.5 W, radiation 3.7 W, rise 36.6 K. "About 7 W" would need a 53 K
  rise. The quoted "37 to 50 K" mixes this case with the INPUTS ideal case (10 W / 0.2 W/K).
- Motor path. The notes describe the chain as shaft -> bearings -> housing, which is a
  series chain. A 6 mm x 20 mm stainless shaft (0.02 W/K) in series with 0.005 to 0.1 W/K
  bearings, plus harness and gap radiation in parallel, gives 0.011 to 0.024 W/K. The
  nominal 0.04 and the high 0.15 W/K need a large-diameter or hollow rotor, or a gearbox.
  Until the motor is known, use 0.01 / 0.02 / 0.15 and treat 0.15 as a design variant.
  With 0.02 W/K the nominal imaging rise is 39.5 K, not 36.6 K.
- The sink of the motor path is the stator, which is 3 to 33 K above the starboard
  kickplate when the motor is powered. The notes say this in words but the sensitivity
  numbers (41 / 37 / 26 K) treat the motor path as a path to "structure". At the low joint
  value the stator can be warmer than the imaging assembly and the path reverses.
- Section 4 quotes radiative coupling "0.01 to 0.13 W/K" inside the unpowered discussion.
  Those values belong to about 280 to 300 K. At -60 C the same eps*A gives 0.003 to
  0.056 W/K. The script solves the nonlinear balance, so its temperatures are not affected.

## 3. Plausibility of the ASSUMED ranges

Reference values from memory (ASSUMED; the TRW per-bolt table as reproduced in Gilmore, bare
aluminum, standard torque): 2-56 0.21, 4-40 0.26, 6-32 0.42, 8-32 0.80, 10-32 1.32 W/K per
bolt for small stiff parts; 0.105, 0.13, 0.18, 0.26, 0.53 W/K for large thin parts.

- M3 (between 4-40 and 6-32): notes 0.10 / 0.25 / 0.5 W/K. Reasonable. Nominal sits at the
  stiff-part handbook value; low is a fair allowance for production hardware.
- M4 (about 8-32): notes 0.2 / 0.4 / 0.8 W/K. Somewhat pessimistic for 12.5 mm plates.
  Handbook stiff-part value is about 0.8 W/K, which the notes use as the high. A range of
  0.25 / 0.6 / 1.0 W/K would be more balanced. The pessimism raises predicted gradients
  (conservative for the Jetson and motor, not conservative for decoupling arguments).
- Two effects are missing and push the other way:
  (1) Surface finish. If "regular anodize" is chosen and the faying surfaces are not
  masked, bare-joint values do not apply; anodized-to-anodized contact is commonly a factor
  2 to 5 lower. Paint and tape must also be kept off faying surfaces. The coating choice
  and the joint table are therefore not independent.
  (2) Temperature. Steel bolts in aluminum lose preload when cold (aluminum contracts more
  than steel). Order of magnitude 20 to 40 percent preload loss at -60 C for a 10 mm grip.
  Cold-case joint conductances should be taken from the lower half of each range, and all
  joints move together (correlated, not independent).
- Ball bearings in vacuum: 0.005 to 0.1 W/K per pair is a fair range for small bearings.
  Near-static, lightly preloaded, dry or lightly greased bearings sit at the low end
  (0.005 to 0.03 W/K). The high end needs grease or oil and real preload. Plausible.
- C-mount thread: notes 0.1 / 0.3 / 0.6 W/K from 2 to 4 cm^2 at 500 to 2000 W/m^2/K. The
  low end is too optimistic. The joint is hand tight and lens mounts are normally black
  anodized or plated; 100 to 500 W/m^2/K is more likely there. Suggested 0.03 / 0.15 /
  0.5 W/K. This matters if the pad sits on the lens barrels, because the camera heat then
  crosses this joint (5 W over 0.03 to 0.3 W/K is 17 to 170 K, in parallel with the camera
  bolts).
- Camera to mount, 2 to 4 x M2/M3: 0.1 / 0.4 / 1.0 W/K is plausible; anodized camera bodies
  favour the lower half.
- Strap end fittings: the assumption that vendor ratings cover terminal to terminal and
  exclude the two mounting interfaces is the normal practice (ASSUMED). 0.3 / 0.8 / 3.0 W/K
  per bolted end is plausible; 3.0 needs an interface filler. One consequence the notes do
  not draw: with 0.8 W/K ends, even an infinitely conductive strap gives at most 0.40 W/K
  end to end (1.5 W/K with filled 3 W/K ends). "A stronger strap" cannot meet the section 3
  table above about 20 C backstop unless the end interfaces are improved first.
- Gap pads: the range is reasonable and conservative for a 16 W/m/K class pad. If the pad
  bears on a cylindrical lens barrel the wetted area is less than the pad area unless a
  saddle is used.
- Lens element to barrel: 0.01 W/K is pessimistic. Glass radial conduction (about 0.14 W/K
  mean to edge for a 40 mm x 5 mm element) in series with seat and retainer contact
  (0.05 to 0.25 W/K) gives 0.04 to 0.09 W/K. Suggested range 0.03 to 0.1 W/K.

## 4. Findings for strategy

(a) "With a 0.2 W/K strap the visible camera stays below 45 C only if the backstop is below
about 5 to 15 C." HOLDS WITH CAVEATS, and the caveats make it worse, not better.
- The 5 to 15 C band exists only with the 0.15 W/K parallel path. Reviewer values: ideal
  strap alone -7 C; nominal end-to-end alone -32 C; ideal strap plus 0.15 W/K 14.4 C;
  nominal end-to-end plus 0.15 W/K 7.7 C. Over the notes' own ranges the limit runs from
  -27 C (all low) to +24 C (all high).
- The 2 K local drop is the best case (pad directly on the camera body). If the camera heat
  must cross the camera bolts or the C-mount, the local drop is about 7 to 15 K and the
  limit falls to about -2 C at nominal.
- The parallel path does not end at the backstop. Its radiative part ends on the cavity
  walls (the port wall carries the Jetson and is warmer) and its motor part ends on the
  heated stator.
- A 6 mm backstop adds 1.2 K (2.5 K if 3 mm) of spreading under the strap footprint.
- Transient relief is real but modest: imaging over the whole sunlit arc every orbit
  reaches 73 to 83 percent of the steady rise; 50 percent utilization reaches 63 to 75
  percent; 25 percent reaches 36 to 48 percent. "Duty cycle is an effective lever" holds
  only below about 30 min of imaging per orbit.

(b) "Unpowered, the lenses track the structure whatever the conduction." HOLDS WITH
CAVEATS. The conclusion is right; the supporting calculation is not representative.
- The script lets the whole imaging surface radiate to 3 K. Stowed, the assembly sits in
  the cavity and the lenses face the cover, so most of its view is structure. With 70 to
  90 percent structure view the high-emittance cases move from -73.5 C to -64 / -61 C at
  0.17 W/K and from -110.5 C to -73 / -64 C at 0.02 W/K. Radiation ties the assembly to
  the structure as well, which is why conduction hardly matters. "Whatever the conduction"
  is literally true only because of that; with an open view to space, low conduction makes
  things worse, as the script itself shows.
- No environmental heat input on the imaging assembly is included. Direct sun or albedo on
  the assembly could put it above the structure; that needs the orbital model.
- "Track" means the orbit mean. With about 0.2 W/K and 763 J/K the lag is about 60 min, so
  orbital swings of the structure are attenuated about 4 times at the lenses.
- The 4 Wh heater (12 mW) raises the assembly 0.06 K through 0.2 W/K. Confirms the owner's
  expectation.

(c) "The second strap carries only 5 to 11 percent of the Jetson heat." HOLDS. A two-plate
network with radiation gives a 13 to 14 K port-starboard difference and 7 to 10 percent at
nominal. With low joints and a high strap it reaches 14 to 19 percent. It stays a minor
path. It does nothing for the die heat flux (0.13 W/K against 5 W/K spreading).

(d) "One node per plate is enough." HOLDS WITH CAVEATS. Fin efficiency (0.98) only tests a
uniformly loaded radiating plate. The plates here mostly pass heat to joints.
- Kickplate in-plane conductance over 0.10 m is 3.1 W/K: 3 K at 10 W. Fold this into the
  joint conductors or accept a 3 to 6 K error. The port plate needs the footprint node, as
  the notes propose.
- Backstop: add the strap-footprint spreading resistance (0.25 K/W at 6 mm, 0.50 K/W at
  3 mm). It sits directly in the camera heat path.
- Mounting plate: size OPEN. If it is the larger carrier-type plate it needs more than one
  node and is a T-junction to the pallet, not a plate-to-plate link.

Other findings: "pad is not a limiting link" holds. "Strap 1 is the dominant drop" holds,
but radiation is co-dominant. "Motor path is second order" holds. "Joints dominate, not
plate bulk" holds.

Front element 2.5 to 25 K below the barrel: arithmetic confirmed, but it is a bounding case
that neither phase reaches as described. It needs an uncovered lens with a full view of
deep space. Stowed, the lens sees the cover. On-facility at nadir, Earth infrared nearly
balances a -20 C element (net loss 0.02 W, under 1 K). With the more likely 0.03 to
0.1 W/K element coupling the bound is 2.5 to 8 K. The two-node visible lens is still a
reasonable precaution because the -20 C limit is a glass cracking limit.

## 5. Missing items for a 20 to 30 node model

1. Radiation between the imaging assembly and the cavity walls, cover and aperture. With
   0.03 to 0.06 m^2 of surface it is 0.02 to 0.04 W/K at emittance 0.1 and 0.16 to
   0.33 W/K at emittance 0.85 (305 K). This brackets the strap. Coatings are the only
   lever allowed on the rotating parts, so this is the main design variable for the camera
   hot case and it must be a set of surfaces with view factors, not a lumped constant.
2. Coupling between coating choice and joint conductance (anodized or painted faying
   surfaces), section 3.
3. Temperature dependence: radiative couplings at -60 C are 36 percent of their 300 K
   values (structure radiation-only time constant about 9 h at 213 K, against 2.5 h in the
   notes); bolted joints weaken when cold.
4. Harness conduction. Camera cables run to the Jetson on the port plate, not through the
   motor: about 0.005 to 0.01 W/K to the warmest structural node. Power and data harness
   to the facility: about 0.003 to 0.02 W/K including connectors. Both are negligible
   against bolted joints but not against an isolated pallet link of 0.05 W/K.
5. Backstop spreading under the strap end fitting and the cap that the two end interfaces
   put on any strap upgrade (section 3).
6. Motor: stator as the sink of the motor path, where the 10 W is dissipated, and whether
   it is on when imaging is off.
7. Environmental loads on the imaging assembly through the open aperture (Earth infrared
   and albedo while imaging in sunlight). This offsets part of the radiative relief.
8. Jetson face (inner or outer) changes both the radiating area and which cavity surfaces
   the module heats. The notes ask the question but the node list does not carry a variant.

## 6. Corrected numbers

| Quantity | Old | New |
|---|---|---|
| Jetson spreading, average | 0.20 K/W, 4.9 K | 0.164 K/W, 4.1 K (0.196 K/W, 4.9 K is the maximum) |
| Heat through strap 1, nominal | about 7 W | 4.9 W (motor 1.5 W, radiation 3.7 W) |
| Strap 1 drop, nominal | 37 to 50 K | 36.6 K (39.5 K with motor path 0.02 W/K) |
| Motor path, low / nom / high | 0.01 / 0.04 / 0.15 W/K | 0.01 / 0.02 / 0.15 W/K (0.15 only with a large rotor or gearbox) |
| Imaging time constant range | 42 to 85 min | 24 to 90 min, nominal 47 min |
| Backstop limit for 45 C camera | 5 to 15 C | 8 to 14 C nominal with the parallel path; -27 to +24 C over the ranges; -32 to -7 C strap only |
| Strap 2 share of Jetson heat | 5 to 11 percent | 7 to 10 percent nominal, up to 19 percent |
| C-mount conductance | 0.1 / 0.3 / 0.6 W/K | 0.03 / 0.15 / 0.5 W/K (ASSUMED) |
| M4 per bolt | 0.2 / 0.4 / 0.8 W/K | 0.25 / 0.6 / 1.0 W/K (ASSUMED) |
| Lens element to barrel | 0.01 / 0.03 / 0.10 W/K | 0.03 / 0.05 / 0.10 W/K (ASSUMED) |
| Front element below barrel, deep-space view | 2.5 to 25 K | 2.5 to 8 K; under 1 K at -20 C with nadir Earth view |
| Radiative coupling quoted for the cold case | 0.01 to 0.13 W/K | 0.003 to 0.056 W/K at -60 C |
| Unpowered T_img, high emittance, 0.17 W/K | -74 C | -61 to -64 C with 70 to 90 percent structure view |
