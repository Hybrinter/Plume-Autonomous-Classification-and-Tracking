# Internal conduction network -- scoping notes

Topic: every conductance and capacitance the lumped model needs, with low / nominal / high
ranges. Scoping level only. Inputs: `INPUTS.md` only. Numbers are reproduced by
`research/scoping/conduction_scoping.py` (numpy only).

Tags: GIVEN, DERIVED, VERIFIED, SNIPPET, ASSUMED, OPEN (as defined in INPUTS.md section 0).

Source access in this pass: most vendor and NASA PDFs timed out or returned 403. No value in
this file is VERIFIED from a newly opened source. Handbook ranges written from general
engineering knowledge are tagged ASSUMED, not VERIFIED, and must be checked against Gilmore
(Spacecraft Thermal Control Handbook, Vol. 1, bolted-joint chapter) before final use.

---

## 1. Gap pad TIM-GAP-HTC-16

Identification: OPEN. Web searches for "TIM-GAP-HTC-16" and "TIM-GAP-HTC" return no product.
It is probably a supplier SKU or an internal CAD name. Candidates with "16" in the name or
about 16 W/m/K (SNIPPET, search results only): Laird Tflex SF16 (non-silicone, 16 W/m/K
listed), T-Global TG-A1660 (silicone, 16.6 W/m/K, 65 Shore 00, 2.0 mm). Bergquist Gap Pad
grades go up to about 12 W/m/K (SNIPPET, Henkel page). The "16" may also mean a thickness
or an internal revision.

Properties to obtain from the owner (all OPEN): manufacturer, bulk k, impedance against
pressure, rated compression (typ. 10 to 30 percent for gap pads, ASSUMED), thickness options
(typ. 0.25 to 5 mm, ASSUMED), operating range (silicone pads typ. -40 to +200 C, some
non-silicone -40 to +125 C, ASSUMED), outgassing (TML < 1.0 percent, CVCM < 0.1 percent
per ASTM E595 is the usual screen; silicone pads need a low-volatility grade; OPEN).

Note: datasheet "thermal conductivity" for gap pads is often bulk k from ASTM D5470 at
modest pressure. Effective in-situ k including both contact resistances is typically 30 to
70 percent of the listed value (ASSUMED). Vacuum has little effect on a soft pad that wets
both faces.

Conductance G = k_eff A / t (DERIVED, script section 1):

| Pad | Area (m^2) GIVEN | low (k=3, t=2 mm) | nom (k=6, t=1 mm) | high (k=12, t=0.5 mm) |
|---|---|---|---|---|
| Visible | 1.50e-3 | 2.2 W/K | 9.0 W/K | 36 W/K |
| SWIR | 7.50e-4 | 1.1 W/K | 4.5 W/K | 18 W/K |

(k and t ASSUMED; G DERIVED.)

Finding: even the low case is more than 5 times the strap conductance. The pad is not a
limiting link. The pad node merges with the imaging end fitting. What is OPEN and matters
more: what the pad touches. INPUTS says "on top of the optics". If it touches the lens
barrels, lens and camera heat reaches the strap without crossing the camera-to-mount joint;
if it touches the camera bodies, the lens heat path is lens -> C-mount -> camera -> pad.

## 2. Bolted joints (steel bolts, 6061-T6, vacuum)

Per-bolt values (ASSUMED, from typical handbook ranges for bare, clean, torqued aluminum
joints in vacuum, plate thickness 3 to 12 mm; check against Gilmore):

| Bolt | low | nom | high |
|---|---|---|---|
| M3 (about #4) | 0.10 W/K | 0.25 W/K | 0.5 W/K |
| M4 (about #8) | 0.2 W/K | 0.4 W/K | 0.8 W/K |

Area-based bare Al-Al contact in vacuum: h = 200 / 1000 / 3000 W/m^2/K (ASSUMED). This is
the right form when the joint is a long flange; the per-bolt form is better for a few bolts
on stiff parts, because contact concentrates within about 2 to 3 bolt diameters of each
bolt. SNIPPET (secondary web page): aluminum bolted joints in vacuum 5e-5 to 5e-4 m^2 K/W,
with production hardware 2 to 10 times worse than handbook values.

Thread-locking compound: it sits in the threads, not on the faying surface. Its direct
thermal effect is small (the thread path is a minor parallel path; the compound may fill
thread voids and raise it slightly). Its main effect is on preload: thread-lockers change
the torque-to-preload ratio (often about +/- 25 percent, ASSUMED), and contact conductance
scales roughly with preload to the power 0.7 to 1 (ASSUMED). Treat it as part of the
low / high spread, not as a separate term. Outgassing grade: OPEN (ask the owner which
Loctite).

Interface filler (graphite foil, indium foil, thin silicone pad, RTV): raises h to about
2000 to 10000 W/m^2/K over the full faying area and removes most of the preload
sensitivity. Factor 3 to 10 on small joints (ASSUMED). Use only on stationary joints that
need it (motor flange, strap end fittings, Jetson).

Applied (ASSUMED counts; DERIVED G):

| Joint | Basis | low | nom | high |
|---|---|---|---|---|
| Backstop to each kickplate | 2 to 4 x M3/M4, bare | 0.3 | 0.8 | 2.0 W/K |
| Kickplate to mounting plate (each) | 2 to 4 x M4, bare | 0.4 | 1.0 | 3.0 W/K |
| Camera to camera mount (each camera) | 2 to 4 x M2/M3, small face | 0.1 | 0.4 | 1.0 W/K |
| Strap end fitting to its surface (each end) | 2 x M3/M4 over about 4 cm^2 | 0.3 | 0.8 | 3.0 W/K (high = with filler) |
| Motor housing to starboard kickplate | 4 x M3 flange | 0.3 | 1.0 | 3.0 W/K |
| EPS to mounting plate | 4 x M3 | 0.3 | 1.0 | 3.0 W/K |
| Mounting plate to pallet carrier | bolt count OPEN | 0.05 (isolated) | 1.0 | 10 W/K |

The mounting-plate-to-pallet value is a DESIGN choice, not only an uncertainty. Bare bolted
gives 1 to 10 W/K; titanium or G10 isolating washers give about 0.05 to 0.3 W/K (ASSUMED).
Since the owner was told not to sink heat into the facility, this link must be bounded at
both ends in the model.

## 3. Flexible copper straps

Rated 0.2 W/K at 300 K over 0.125 m (GIVEN). Implied copper section 64 mm^2 (DERIVED).

Do ratings include end fittings? Vendor ratings for flexible straps are normally quoted end
block to end block: they include the braid or foil and the end-block bulk, and EXCLUDE the
two bolted interfaces to the mounting surfaces (ASSUMED, typical vendor practice; not
verified this pass). This is an owner question.

End-fitting interface losses: each bare bolted end about 0.3 to 3 W/K (section 2). Two in
series with 0.2 W/K give (DERIVED, script section 3):

| | low | nom | high |
|---|---|---|---|
| Strap end-to-end (incl. both interfaces) | 0.082 | 0.133 | 0.176 W/K |
| 10 W rise, strap only | 122 K | 75 K | 57 K |

INPUTS section 7 gives 50 K for the ideal 0.2 W/K; the realistic value is worse.

Required end-to-end conductance to hold the visible camera below 45 C with 10 W through the
assembly and an assumed 2 K local drop camera -> pad -> fitting (DERIVED):

| Backstop T (C) | strap alone | with 0.15 W/K parallel (motor + radiation) |
|---|---|---|
| 0 | 0.23 W/K | 0.08 W/K |
| 10 | 0.30 | 0.15 |
| 20 | 0.43 | 0.28 |
| 30 | 0.77 | 0.62 |
| 35 | 1.25 | 1.10 |
| 40 | 3.3 | 3.2 |

Finding: with a 0.2 W/K strap, the visible camera holds 45 C only if the backstop runs
below about 5 to 15 C at full imaging power. Above 25 C backstop the strap must be 3 to 10
times stronger, or utilization must limit camera on-time (the imaging assembly time constant
is 40 to 85 min, so duty cycle is an effective lever). Note that the 10 W total is split
5 W visible / 5 W SWIR; if the visible camera has its own path, the visible rise is roughly
half, but the shared strap still carries both.

## 4. Motor path

Mechanical chain: imaging assembly -> motor rotor/shaft -> bearings -> stator/housing ->
flange -> starboard kickplate. Motor type (gimbal BLDC, stepper with gearbox, hollow shaft)
is OPEN.

| Element | Estimate | Tag |
|---|---|---|
| Shaft (6 mm stainless, 20 mm) | 0.023 W/K | ASSUMED geometry, DERIVED |
| Ball bearings, pair, vacuum, light preload | 0.005 to 0.1 W/K | ASSUMED; strongly load and lubricant dependent |
| Rotor-stator radiation across air gap | 0.004 W/K | DERIVED (eps 0.3) |
| Housing to kickplate | 0.3 to 3 W/K | section 2 |
| Cable harness or flex across the rotation | about 0.005 W/K | ASSUMED (2 cables, about 2.6 mm^2 Cu, 0.2 m) |
| Rotating assembly to kickplate, total | 0.01 / 0.04 / 0.15 W/K | ASSUMED |

Ball-bearing conductance in vacuum is small because contact is at Hertzian points; dry or
grease-lubricated small bearings are typically a few hundredths of a W/K (ASSUMED). A
gearbox adds parallel gear-mesh contacts and raises the high end.

Motor dissipation 10 W (GIVEN) is mostly in the stator windings; it flows housing ->
kickplate. Motor rise above kickplate (DERIVED): 3 / 10 / 33 K (high / nom / low joint G).
With a 70 C limit, the motor flange joint needs filler if the starboard kickplate runs warm.
The warm stator also heats the imaging assembly side through the bearings: model the motor
as its own node between imaging and kickplate, not as part of the kickplate.

Sensitivity, powered: imaging rise above structure at 10 W with strap 0.133 and radiation
0.10 W/K: 41 / 37 / 26 K for motor 0.01 / 0.04 / 0.15 W/K (DERIVED). Motor path is worth
about +/- 8 K on lens and camera: second order behind the strap, but not negligible.

Sensitivity, unpowered: the imaging assembly sits between the structure (conduction) and
its radiative sink. Total conduction 0.05 to 0.2 W/K versus radiative coupling eps*A*4sigmaT^3
of about 0.01 W/K (low-e coating) to 0.13 W/K (high-e, open view). Script section 4b: with
structure at -60 C, T_img = -61 to -74 C at G = 0.17 W/K; lowering conduction to 0.02 W/K
only helps if the imaging assembly also has a low-emittance finish (then -68 C, still close
to structure because almost nothing heats it). Conclusion: in the unpowered case the motor
and strap paths make the lenses track the structure. Decoupling alone does not save the
lenses; the structure itself must be held warmer, or the imaging assembly must have a high
solar-absorptance / low-emittance finish that sees sunlight (rotating parts: coatings only).

## 5. Lens, camera, mount

- Lens to camera (C-mount 1-32 UN thread plus flange shoulder): thread and shoulder contact
  about 2 to 4 cm^2 at h = 500 to 2000 W/m^2/K, giving 0.1 / 0.3 / 0.6 W/K (ASSUMED). Lens
  heat input is small, so this link is not a temperature drop under power; it matters for
  the cold transient (it defines how fast the lens follows the camera).
- Camera to mount: 0.1 / 0.4 / 1.0 W/K per camera (section 2). With 5 W through it this is a
  5 to 50 K drop, so it must stay a separate conductor unless the pad bypasses it.
- Within the lens: glass k about 1 W/m/K; elements are held by retaining rings and spacers,
  so element-to-barrel coupling is small (0.01 to 0.1 W/K, ASSUMED). A front element with a
  40 mm aperture (ASSUMED) viewing deep space at -20 C loses about 0.25 W, giving 2.5 to 25 K
  between front element and barrel (DERIVED). On-facility it views Earth (smaller loss);
  off-facility it views the cover (smaller loss, cover temperature OPEN).
- Node recommendation: each lens is its own node (the visible lens, 0.26 kg, is the largest
  imaging mass and is cold-critical). The visible lens should get two nodes (front element
  + barrel/rear group) until the front-element drop is shown to be under about 3 K. SWIR lens:
  one node plus an optional front element node.

## 6. Jetson Orin Nano

TDG-11127-001: found (third-party Mouser copy of v1.1, Jan 2023; newer v1.5 referenced on
NVIDIA forums). The PDF fetch timed out three times. Not opened. All values below are
SNIPPET or ASSUMED.

| Item | Value | Tag |
|---|---|---|
| Module outline | 69.6 x 45 mm (260-pin SO-DIMM) | SNIPPET (NVIDIA / Seeed listings) |
| Production module thermal plate | none integrated; aftermarket TTP e.g. 63 x 40 x 5 mm | SNIPPET |
| SoC throttle / shutdown | about 99 C / 105 C | SNIPPET (forum, unverified) |
| TTP max (AGX Orin Industrial, other module) | 85 C | SNIPPET, not this module |
| Effective heat source footprint | 20 x 20 mm | ASSUMED |

Die-to-kickplate interface: thin TIM or pad over about 4 cm^2: R = 0.05 / 0.2 / 0.5 K/W,
giving 1.2 / 5 / 12.5 K at 25 W (ASSUMED R, DERIVED dT). Spreading into the 12.5 mm 6061
plate (Song/Lee/Yovanovich, radiating back face): 0.20 K/W, 4.9 K at 25 W (DERIVED). Die
limit 90 C (GIVEN) minus about 10 K TIM + spreading means the port kickplate under the
Jetson must stay below about 75 to 80 C, consistent with the GIVEN "about 80 at the cooled
surface". The heat-flux problem at the die (GIVEN out of scope) can add more.

Strap from the die area to the starboard kickplate: end-to-end 0.133 W/K (nominal). Port
and starboard kickplates are also coupled through backstop and mounting plate (section 7)
at about 0.7 W/K. With a 10 to 20 K port-to-starboard difference the strap moves 1.3 to
2.7 W, 5 to 11 percent of 25 W (DERIVED). The strap is a minor path; the structural paths
carry about 5 times more. A 0.2 W/K strap is too small to matter for the Jetson.

## 7. In-plane conduction and fin efficiency

Radiation coefficient both faces at eps 0.9, 300 K: about 11 W/m^2/K (DERIVED).

| Plate | mL | Fin efficiency | Tag |
|---|---|---|---|
| Kickplate 12.5 mm, half-length 0.10 m | 0.23 | 0.98 | DERIVED |
| Backstop 3 mm (thickness OPEN) | 0.26 | 0.98 | DERIVED |
| Backstop 6 mm | 0.18 | 0.99 | DERIVED |

The plates are near-isothermal for distributed loads. Concentrated loads add local
gradients: Jetson 25 W gives about 5 K between the footprint and the plate mean; motor 10 W
gives about 2 K. Nodes: port kickplate 2 nodes (Jetson footprint + rest) or 1 node plus the
spreading resistance as a conductor; starboard kickplate 1 node (motor is its own node);
backstop 1 node; mounting plate 1 to 2 nodes (size OPEN).

Kickplate-to-kickplate coupling (DERIVED, 6 mm backstop and 6 mm mounting-plate web
ASSUMED): via backstop 1/(1/0.8 + 1/1.37 + 1/0.8) = 0.31 W/K; via mounting plate
0.37 W/K; plus strap 0.13 W/K; total about 0.8 W/K. Joints dominate, not plate bulk.
Radiation across the cavity adds about 0.04 W/K (ASSUMED view and emittance).

## 8. Capacitances

Masses GIVEN; specific heats: Al 896, Cu 385 (VERIFIED in INPUTS); camera/electronics 800,
lenses 700 (glass + aluminum barrel), motor 500 (steel/copper/magnets) -- ASSUMED.
Kickplate mass from geometry with rho = 2700 kg/m^3 (ASSUMED): 1.01 kg each.

Remaining mass distribution (ASSUMED, totals 6.1 kg): imaging remainder (hood, brackets,
fasteners) 0.231 kg Al; backstop 6 mm 0.27 kg; straps + backstop/kickplate end fittings
0.29 kg Cu; EPS 0.30 kg; lens cover 0.15 kg; fasteners and harness 0.30 kg; mounting plate
gets the remainder 0.88 kg (about 11 mm if 0.20 x 0.15 m).

| Node | C (J/K) |
|---|---|
| Visible camera | 52 |
| SWIR camera | 28 |
| Visible lens | 182 (split 30 front / 152 barrel if two nodes) |
| SWIR lens | 76 |
| Camera mount | 179 |
| Imaging end fitting + pad | 39 |
| Imaging remainder (hood) | 207 |
| Kickplate port / starboard | 907 each |
| Backstop | 240 |
| Jetson | 320 |
| Motor | 245 |
| EPS | 240 |
| Lens cover | 134 |
| Straps + other fittings | 112 |
| Fasteners, harness (lump into plates) | 180 |
| Mounting plate | 785 |
| Imaging total / structure / payload | 763 / 4069 / 4832 |

INPUTS section 7 estimate 5.5 kJ/K is about 14 percent high because glass, electronics and
steel have lower specific heat than aluminum (DERIVED).

Time constants (DERIVED): imaging assembly 42 min (G 0.3 W/K incl. radiation) to 85 min
(0.15 W/K) -- same order as the 93 min orbit, so orbital transients and duty cycle matter.
Structure: 151 min radiation-only (about 0.45 W/K), 45 min with 1.5 W/K to the pallet,
14 min with 5 W/K. The pallet link decides whether the structure tracks the facility plate.

## 9. Proposed node list (22 nodes) and conductor table

Nodes: 1 visible lens front element, 2 visible lens barrel, 3 SWIR lens, 4 visible camera,
5 SWIR camera, 6 camera mount, 7 imaging end fitting + pad, 8 hood / imaging remainder,
9 strap 1 midpoint (optional; mass small, can be dropped), 10 motor rotor, 11 motor stator /
housing, 12 starboard kickplate, 13 port kickplate under Jetson, 14 port kickplate rest,
15 Jetson module, 16 backstop, 17 mounting plate, 18 EPS, 19 lens cover (off-facility only),
20 pallet surface (boundary), 21 deep space (boundary), 22 Earth / ISS environment
(boundary, or per-face sink temperatures).

Conductors (W/K; low / nom / high):

| Link | low | nom | high | Basis |
|---|---|---|---|---|
| Vis lens front - barrel | 0.01 | 0.03 | 0.10 | ASSUMED |
| Vis lens - vis camera (C-mount) | 0.1 | 0.3 | 0.6 | ASSUMED |
| SWIR lens - SWIR camera | 0.1 | 0.3 | 0.6 | ASSUMED |
| Each camera - mount | 0.1 | 0.4 | 1.0 | ASSUMED bolts |
| Pad vis (optics - end fitting) | 2.2 | 9 | 36 | DERIVED |
| Pad SWIR | 1.1 | 4.5 | 18 | DERIVED |
| Camera mount - end fitting (bolted) | 0.3 | 0.8 | 2 | ASSUMED |
| Hood - camera mount | 0.3 | 0.8 | 2 | ASSUMED |
| Strap 1 end-to-end, imaging - backstop | 0.08 | 0.13 | 0.18 | DERIVED |
| Mount - motor rotor (shaft hub) | 0.3 | 1 | 3 | ASSUMED |
| Rotor - stator (bearings + gap) | 0.01 | 0.04 | 0.15 | ASSUMED |
| Stator - starboard kickplate | 0.3 | 1 | 3 | ASSUMED |
| Jetson - port kickplate (TIM) | 2 | 5 | 20 | ASSUMED (1/R) |
| Port under Jetson - port rest (spreading) | 3 | 5 | 8 | DERIVED |
| Strap 2 end-to-end, port - starboard | 0.08 | 0.13 | 0.18 | DERIVED |
| Backstop - each kickplate | 0.3 | 0.8 | 2 | ASSUMED |
| Backstop in-plane (6 mm) | 0.7 | 1.4 | 2.7 | DERIVED, thickness OPEN |
| Each kickplate - mounting plate | 0.4 | 1 | 3 | ASSUMED |
| EPS - mounting plate | 0.3 | 1 | 3 | ASSUMED |
| Mounting plate - pallet | 0.05 | 1 | 10 | ASSUMED, design choice |
| Lens cover - mounting plate (off-facility) | 0.1 | 0.5 | 2 | ASSUMED |

Steady temperature drops along each path at full power (DERIVED, nominal):

| Path | Heat | Drop | Verdict |
|---|---|---|---|
| Strap 1 end-to-end | about 7 W (rest via motor and radiation) | about 37 to 50 K | DOMINANT |
| Camera - mount (if heat goes this way) | 5 W | 12 K | significant; keep separate |
| Motor stator - kickplate | 10 W | 10 K (3 to 33) | significant vs 70 C limit |
| Jetson TIM + spreading | 25 W | 10 K (6 to 17) | significant vs die limit |
| Port - starboard kickplate | 10 to 15 W | 12 to 19 K | moderate; joints dominate |
| EPS - mounting plate | 5 W | 5 K | minor |
| Gap pads | 5 W each | 0.6 to 1.1 K | negligible; merge pad + end fitting |
| Lens - camera (powered) | < 0.3 W | < 1 K | negligible powered; matters in cold transient |
| Kickplate in-plane (distributed) | -- | < 1 K | merge to 1 node (2 for port) |

Mergeable: pad with imaging end fitting; strap midpoint (drop node 9); kickplate in-plane
nodes; fasteners into plates; SWIR lens front element into SWIR lens unless shown otherwise.
Keep separate: every lens, each camera, motor stator and rotor, Jetson, port footprint.

## 10. Questions for the payload owner (most uncertainty reduction first)

1. Strap: vendor, part number, and whether 0.2 W/K includes the end fittings and their
   bolted interfaces. Any interface filler at the end fittings? Is a larger strap possible?
2. What does the gap pad touch (camera bodies or lens barrels)? Manufacturer and datasheet
   of TIM-GAP-HTC-16, design compressed thickness.
3. Motor: make and model, bearing type and preload, gearbox or direct drive, where the
   10 W is dissipated, and whether 10 W is continuous holding power or peak.
4. Mounting plate to pallet: bolt count, size, washers, any isolation requirement from
   Aegis; mounting plate size and thickness.
5. Backstop thickness and how it is joined (bolt count and size per joint, filler or not).
6. Jetson: inner or outer face, module type (Orin Nano 4 GB / 8 GB or NX), carrier board,
   TTP used or bare SoC, TIM type and thickness, contact area.
7. Lens make and model, aperture, barrel material, internal construction.
8. Camera mounting: bolt size and count, contact face size.
9. Which Loctite grade (outgassing, preload effect).
10. Cable harness across the rotation: count, gauge, length.

## Sources consulted (search results only; none opened)

- Mouser copy of NVIDIA TDG-11127-001 v1.1 (fetch timed out):
  https://www.mouser.lt/pdfDocs/Jetson_Orin_NX_Series_Orin_Nano_Series_Thermal_Design_Guide_TDG-11127-001_v11.pdf
- Laird Tflex SF16 datasheet (fetch timed out): https://www.mouser.lt/datasheet/3/94/1/THR_DS_Tflex_SF16.pdf
- T-Global TG-A1660 listing: https://www.datasheets.com/t-global/tg-a1660-100-100-2-0
- Henkel Bergquist gap pad pages (k up to about 12 W/m/K): https://www.henkel-adhesives.com/
- Gilmore bolted-joint chapter excerpt (403): https://www.globalspec.com/reference/26428/203279/bolted-joint-conductance-without-interface-filler
- Secondary web page on vacuum contact resistance: https://industrialmonitordirect.com/blogs/knowledgebase/cubesat-contact-heat-resistance-estimation-for-vacuum-conditions
- Orin Nano module size and aftermarket TTP: NVIDIA autonomous-machines page, connecttech.com, ATS NVP series listing.
