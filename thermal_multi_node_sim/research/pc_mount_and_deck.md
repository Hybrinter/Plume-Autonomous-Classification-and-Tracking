# Mount joint to the payload carrier and the carrier deck finish

Topic: the deck finish of the payload carrier (PC) and the conductance of the bolted joint
between the payload mounting plate and the PC, after the Aegis answers of 2026-12-01 (the
`pc_plate` finish and the `mount` entry of `environments/on_facility.json`).

Tags: GIVEN (owner statement; an Aegis statement relayed by the owner is "GIVEN 2026-12-01,
Aegis"), VERIFIED (source opened), SNIPPET (search summary only), DERIVED (computed here),
ASSUMED (placeholder), OPEN. Notation: a = solar absorptance, eN = normal emittance, eH =
total hemispherical emittance, G = conductance, h = contact conductance per unit area.

---

## 1. Statements of Aegis and specification check

Answer 2 (GIVEN 2026-12-01, Aegis): "The Bolts are A286 steel into 18-8 helicoils. The
threaded holes have been alodined. No insulation is installed."

Answer 3 (GIVEN 2026-12-01, Aegis): "Deck is 6061-T651 Aluminum. It is Alodined with chemical
conversion coating per MIS-DTL-5541, Class 3. After Alodine, holes are plugged and remaining
surfaces are anodized per MIS-A-8625, Type II, Class1 (clear)."

- "MIS-" is read as "MIL-" (a typing slip, ASSUMED): MIL-DTL-5541 and MIL-A-8625. Aegis did
  not give the film thickness or the seal.
- Sequence: the whole deck gets the conversion coat, the holes are plugged, the rest is
  anodized. The exposed deck and the faying face under the payload are anodized; the
  conversion coat stays only inside the threaded holes, under the helicoils.
- MIL-DTL-5541 Class 3 (VERIFIED, MIL-C-5541E 1.2.1, 6.1.1 to 6.1.2.1): Class 3 gives
  "protection against corrosion where lower electrical resistance is required"; Class 1A
  gives "maximum protection against corrosion". "The primary difference ... is thickness":
  Class 3 is the thinner film, qualified at 5000 micro-ohm per square inch or less as supplied
  (10000 after 168 h of salt spray) at 1.38 MPa (200 psi). The F revision keeps both classes
  (SNIPPET). The film is below 1 um (ASSUMED) and does not change the contact conductance
  measurably. Its optics (a 0.44 / eN 0.14 on 6061, repo [S1]) do not apply to the deck.
- MIL-A-8625 Type II Class 1 (VERIFIED, MIL-A-8625F 1.2.1, 1.2.2, 3.4.2, 3.5, 3.8.1.1,
  Table I): Type II is "sulfuric acid anodizing, conventional coatings produced from sulfuric
  acid bath"; Class 1 is non-dyed (the colour of the seal counts as non-dyed). Class 1 seals:
  dichromate, boiling deionized water, cobalt or nickel acetate, or other. Current designation
  MIL-PRF-8625F (SNIPPET).
- Film thickness: Type II is fixed by coating weight, Table I, 1000 mg/ft^2 (10.8 g/m^2)
  minimum. With the Type III conversion of the same specification (4320 mg/ft^2 per 0.001 in,
  3.7.2.1.1): 1000 / 4320 x 25.4 um = 5.9 um minimum (DERIVED). Type II oxide is more porous,
  so the true minimum is somewhat thicker (ASSUMED). Shop practice 5 to 25 um, commonly 10 to
  25 um for Class 1 (SNIPPET). The thickness stays OPEN.

## 2. Deck optics

Clear sulfuric anodize. All rows are VERIFIED rows of the repository (coatings note table 1,
row "Clear sulfuric anodize (Type II)", [S1] [S2] [S5]); nothing new was fetched for them.

| Item | Value | Kind | Source |
|---|---|---|---|
| a, beginning of life | 0.27 to 0.50, nominal 0.40 | - | [S2] Henninger 0.27, 0.35, 0.42; [S1] Kauder 0.32 to 0.44, "Type 2 Class 1" 0.43 |
| e, beginning of life | 0.67 to 0.88, nominal 0.84 (thin film 0.67) | eN | [S1] [S2] |
| a after low Earth orbit | +0.01 to +0.06 in 1 year (MISSE, 0.40 to 0.47 at start); nickel-acetate seal +0.08 to +0.11 in 4 years; hot-water seal no change in 1.45 years | - | [S5] |
| e after low Earth orbit | 0.84 to 0.90, stable | eN | [S5] |
| eH / eN, anodize | 0.91 (green, eH 0.80 / eN 0.88) to about 0.96 (black, eH 0.83) | - | Kauder figs 6.7, 6.8 via `uncoated_surface_optics.md` |

Hemispherical conversion (DERIVED): eH = 0.84 x (0.91 to 0.96) = 0.76 to 0.81; with the
middle ratio 0.94, eH = 0.79. The thin film gives 0.67 x 0.93 = 0.62.

The deck faces nadir: Earth albedo and infrared, little direct Sun, less ultraviolet than a
ram or zenith face. Its darkening is at the low end (ASSUMED). Time on orbit and seal: OPEN.

Model pair (`finishes.pc_plate`, DERIVED): a = 0.45 (bracket 0.35 to 0.55), eH = 0.79
(bracket 0.62 to 0.85). The eH bracket spans the film thickness; the a bracket spans the seal
and the time on orbit.

Comparison:
- The earlier pair 0.40 / 0.10 read the tan render of the guide as a chromate conversion coat
  (`zenith_view.md` 4). Aegis states anodize. The emittance rises from 0.10 to 0.79: the deck
  now radiates almost as a black plate at the carrier temperature, close to the earlier
  sensitivity 0.85 / 0.85.
- `tray_anodize` (`environments/transfer.json`, 0.435 / 0.84) is the same finish. Its a sits
  mid-range of aged clear anodize; its 0.84 is a normal value, about 0.05 above the
  hemispherical one. The tray entry is not changed.

## 3. Bare joint

The joint as Aegis supplies it, without insulation. It stays a documented bracket. Bolt
#8-32: major diameter 4.17 mm (0.164 in), stress area 9.03e-6 m^2 (ASSUMED, UNC tables).

Per-bolt data opened:
- TFAWS 2023, NASA GSFC (VERIFIED): "Bolted dry joints typically have 2.5 bolt diameters of
  contact -- for a #8 bolt, this means 0.41 in diameter of contact." Test: 0.203 x 0.203 m
  plate (8 x 8 in), 3.2 mm thick (6.4 mm at the bolts), 8 bolts #8 at 4.5 N m, high vacuum:
  bare joint 5.63 W/K. Per bolt 5.63 / 8 = 0.70 W/K; per area 5.63 / 0.0413 = 136 W/m^2/K
  (DERIVED). Plate material not stated (ASSUMED aluminium).
- Chalmers 2012 (VERIFIED): M3 bolts, nickel-plated aluminium, below 1e-5 Pa: one bolt
  0.52 / 0.79 / 0.89 W/K at 0.8 / 1.1 / 1.4 N m (Table 4.1); 0.98 to 1.06 W/K at 1.1 N m in
  other runs. The Gilmore per-bolt table was not read.

Contact zone, bare aluminium, per bolt (DERIVED): zone 2.5 x 4.17 = 10.4 mm, hole 4.4 mm,
A = pi/4 x (10.4^2 - 4.4^2) = 69.7 mm^2 = 7.0e-5 m^2. Torque 2.3 N m (20 in-lb, ASSUMED),
nut factor 0.2: F = 2.3 / (0.2 x 4.17e-3) = 2.76 kN, mean pressure 39 MPa. h = 3000 / 7000 /
20000 W/m^2/K gives 0.21 / 0.49 / 1.4 W/K. Bare per bolt 0.2 / 0.5 / 1.0 W/K; this agrees
with 0.70 W/K (TFAWS) and about 1 W/K (Chalmers).

Anodize film term (deck face anodized; payload face bare or Alodined, ASSUMED):
- Oxide conductivity about 0.7 W/m/K for hard anodic coatings (US 4822458, VERIFIED);
  ASSUMED the same for Type II. Measured h for thick and Type III films: 300 to 13000
  W/m^2/K (SNIPPET).
- Real contact area A_r = F / H, oxide hardness 3 GPa (ASSUMED): 2.8e3 / 3e9 = 0.93e-6 m^2.
  Film G = k A_r / t = 0.7 x 0.93e-6 / 12.7e-6 = 0.051 W/K; 0.13 W/K at 5 um, 0.026 W/K at
  25 um. Spreading in the film raises this 2 to 5 times (ASSUMED): 0.05 to 0.5 W/K, in series
  with the bare term. Contact per bolt: 0.05 / 0.2 / 0.5 W/K, 2 to 4 times below bare.

Shank path, in parallel (head, shank, helicoil, Alodined hole; the anodize is not in it):
A286 13 W/m/K at 20 C (voestalpine, VERIFIED; 14.0 at 100 C and 12.7, SNIPPET); the 304
helicoil (14.4 W/m/K, INPUTS 8.4) is short (ASSUMED negligible). L = plate thickness (6.35 to
12.7 mm, OPEN) + half the 1.5 D engagement (3.1 mm) = 9.5 to 15.8 mm. G = 13 x 9.03e-6 / L =
0.0124 / 0.0092 / 0.0074 W/K. Head contact (annulus 6.9 / 4.4 mm, 22 mm^2, h 3000 to 10000)
is 0.067 to 0.22 W/K in series. Path 0.007 / 0.009 / 0.012 W/K (DERIVED; high value
1 / (1/0.0124 + 1/0.22) = 0.0117 W/K).

Holes under the footprint (`graphs/baseline.json` `mount.footprint`, x +/-0.100 m, y
+/-0.075 m, 0.030 m^2, GIVEN); grid 76.2 x 50.8 mm (3 x 2 in, [QRG]); edge distance 8 mm or
more (ASSUMED):
- Case A, 76.2 mm along x: x = 0, +/-0.0762 m (margin 23.8 mm); y = 0, +/-0.0508 m (margin
  24.2 mm): 9 holes.
- Case B, 76.2 mm along y: y = +/-0.0381 m (margin 36.9 mm); x = +/-0.0254, +/-0.0762 m: 8.
- The row at x = -0.0762 m is 11 mm from the backstop (cavity floor from x = -0.0875 m);
  interior holes need head access from the cavity. Which case applies: OPEN.

Totals on the anodized deck (per bolt contact + shank 0.057 / 0.21 / 0.51 W/K; zones of
10 mm on a 51 to 76 mm grid act independently, ASSUMED):

| Pattern | Low | Nominal | High |
|---|---|---|---|
| 4 bolts (corners) | 0.23 W/K | 0.84 W/K | 2.0 W/K |
| 8 bolts (case B) | 0.46 W/K | 1.7 W/K | 4.1 W/K |
| 9 bolts (case A) | 0.51 W/K | 1.9 W/K | 4.6 W/K |

9 x 0.057 = 0.513 W/K; an earlier rounding gave 0.52 W/K for this cell.

## 4. Joint with payload isolators

Isolation is a decision of the owner of 2026-12-01 (GIVEN): the payload design supplies its
own insulating washers and bushings at the PC interface. Aegis installs none (answer 2).

Washer (ASSUMED): outer diameter 9.525 mm (0.375 in), inner 4.5 mm, thickness 1.6 mm (0.062
in) nominal, 3.2 mm low, 1.0 mm high; A = pi/4 x (9.525^2 - 4.5^2) = 5.54e-5 m^2. One washer
under the plate, one under the bolt head, a bushing with clearance (contact ignored). Contact
per face: polymer h = 300 / 1000 / 3000, titanium 2000 / 5000 / 15000 W/m^2/K (ASSUMED).
Bulk G = k A / t at t = 3.2 / 1.6 / 1.0 mm: G10 (0.56 W/m/K) 0.0097 / 0.019 / 0.031 W/K;
Ultem (0.22) 0.0038 / 0.0076 / 0.012 W/K; Ti-6Al-4V (7.6) 0.13 / 0.26 / 0.42 W/K.

Per bolt = lower washer (bulk in series with two contacts) + bolt path (upper washer in series
with the shank). DERIVED:

| Isolator | Per bolt low / nom / high | 4 bolts | 6 bolts |
|---|---|---|---|
| G10 / FR4 | 0.0073 / 0.017 / 0.031 W/K | 0.029 / 0.066 / 0.12 W/K | 0.044 / 0.099 / 0.18 W/K |
| Ultem 1000 | 0.0045 / 0.0096 / 0.016 W/K | 0.018 / 0.038 / 0.065 W/K | 0.027 / 0.058 / 0.098 W/K |
| Ti-6Al-4V | 0.045 / 0.099 / 0.22 W/K | 0.18 / 0.40 / 0.88 W/K | 0.27 / 0.59 / 1.3 W/K |

G10 nominal: lower 1 / (1/0.0194 + 2/0.0554) = 0.0114 W/K; bolt path 1 / (1/0.0114 +
1/0.0092) = 0.0051 W/K; sum 0.0165 W/K. Titanium washers do not isolate.

Radiation across the joint (DERIVED): the footprint is masked out of the deck in the model,
so this exchange belongs in the mount G. Area 0.030 m^2, 4 sigma T^3 = 5.70 W/m^2/K at 293 K
(3.67 at 253 K, 7.29 at 318 K), deck eH 0.79, e_eff = 1 / (1/e1 + 1/e2 - 1). Plate bottom
bare (e 0.04): 0.040 x 5.70 x 0.030 = 0.007 W/K; conversion-coated (0.14): 0.023 W/K;
anodized (0.84): 0.687 x 5.70 x 0.030 = 0.12 W/K.

Model value (`mount`, ASSUMED): 0.10 W/K, bracket 0.03 to 0.20 W/K. Nominal: G10 on 4 to 6
bolts (0.066 to 0.099 W/K) + radiation from a conversion-coated bottom (0.023 W/K). Low:
Ultem on 4 bolts (0.018) + bare bottom (0.007) = 0.025 W/K. High: G10 on 6 bolts (0.18) +
0.023 = 0.20 W/K.

The earlier 0.05 W/K is a low bound, not a nominal. It rested on "isolating washers on the
carrier", which Aegis contradicts. G10 on 4 to 6 bolts with radiation gives about 0.1 W/K;
only Ultem, or thick G10 at low contact pressure, comes down to 0.05 W/K.

The isolator design must still fix: washer material and thickness, bushing fit, bolt count
(4 to 9), torque and its loss by polymer creep over thermal cycles, and the plate-bottom
finish. An anodized bottom adds 0.12 W/K and moves the nominal to the top of the bracket.

## 5. Heat into the carrier

Answer 1 (GIVEN 2026-12-01, Aegis), to the question of a maximum wattage: "No, it's a generic
rule we have to protect the PC electronics under deck. The DRRM mechanism does not allow that
much heat conductance to the Facility, so all the PC electronics have to be bonded to the
chassis for their own heat rejection. For payloads only generating a few Watts it has not been
a problem. But for larger heat rejection, it is not a resource we can guarantee at any time,
and thus we levy the requirement for experiments to have their own thermal management."

- There is no limit in watts. "A few Watts" caused no problem. The PC has a weak path to the
  facility through the DRRM.
- "DRRM" is not in the Quick Reference Guide. Its Fig. 11 and 12 show one compact fixture
  under one end of the PC (VERIFIED, render only). Its conductance is OPEN.

The model reports `q_mount_mean_w` and `q_mount_max_w` in the case tables and in
`summary.csv`, positive from the payload to the carrier. The PC is a fixed-temperature
boundary node (`facility`, +45 C hot / -35 C cold, ASSUMED), so the model does not show how
much the heat warms the carrier. Read `q_mount` against "a few Watts".

Scoping (DERIVED): at 0.10 W/K a 30 K difference is 3 W. A bare 4-bolt joint (0.84 W/K)
carries 25 W at the same difference.

## 6. Sources

Opened:
- MIL-C-5541E (ibiblio): https://ibiblio.org/apollo/Documents/assist.dla.mil/MIL_C_5541E.pdf
- MIL-A-8625F (ibiblio):
  https://www.ibiblio.org/apollo/Documents/assist.dla.mil/MIL_A_8625F.pdf
- Steinfeld and Robinson, "Interface Conductance Under a Real Electronics Box", TFAWS 2023:
  https://tfaws.nasa.gov/wp-content/uploads/TFAWS23-PT-5-Presentation.pdf
- Hasselstrom and Nilsson, "Thermal Contact Conductance in Bolted Joints", Chalmers 2012:
  https://publications.lib.chalmers.se/records/fulltext/159027.pdf
- US 4822458 (Google Patents): https://patents.google.com/patent/US4822458A/en
- voestalpine Alloy 286 datasheet:
  https://www.voestalpine.com/specialtymetals/eu/app/uploads/sites/251/2025/12/Alloy-286_en.pdf
- [QRG] TAMU-SPIRIT Quick Reference Guide, Fall 2026, Fig. 11 to 13:
  https://engineering.tamu.edu/_files/_documents/_content-documents/TAMU-SPIRIT-Quick-Reference-Guide-2026-A11y1.pdf
- In this repository (not re-fetched): `coatings_and_passive_options.md` table 1 and 3.5
  ([S1] Kauder NASA/TP-2005-212792, [S2] Henninger NASA RP-1121, [S5] Finckenor et al.
  NASA/TP-2013-217498, [S9] NIST fits); `uncoated_surface_optics.md`;
  `conduction_network.md` 2 and 9; INPUTS 8.4.

Search snippets only:
- MIL-DTL-5541F keeps Classes 1A and 3; MIL-A-8625F is now MIL-PRF-8625F; Type II shop
  thickness 5 to 25 um (10 to 25 um for Class 1).
- Peterson and Fletcher (Texas A&M), anodized 6061-T6, 61 to 164 um films; Lambert, Marotta
  and Fletcher, Type III anodize h = 300 to 13000 W/m^2/K.
- A286 14.0 W/m/K at 100 C (Fagersta), 12.7 W/m/K; Ultem 0.22 W/m/K.

Could not be verified: the Gilmore bolted-joint excerpt (globalspec, HTTP 403); the USPTO
copy of US 4822458 (403); the anodize contact papers (403); MatWeb (503) and makeitfrom (403)
for 6061-T651; the #8-32 thread data (tables not opened).

## 7. What stays unknown

- Anodize thickness and seal, deck time on orbit; anodize or masking around the holes.
- Measured contact conductance of thin Type II anodize in vacuum (2 to 4 times is ASSUMED).
- Deck thickness and flatness; thickness, flatness and bottom finish of the payload plate.
- Torque and preload; bolt count and grid direction (8 or 9 holes); the isolator design.
- A286 near 250 K (about 11 to 12 W/m/K, ASSUMED); 6061-T651 taken equal to T6, 167 W/m/K.
- What "DRRM" stands for, its conductance, and how far the payload heat warms the PC.
