# Coatings and Passive Thermal-Control Options

Topic file for INPUTS.md section 9, open item 2. Scope: surface finishes, passive measures,
and passive variable heat rejection. This file does not build the thermal model.

Status tags follow INPUTS.md section 0: GIVEN, DERIVED, VERIFIED, SNIPPET, ASSUMED, OPEN.
VERIFIED here means the number was read from the opened primary source listed in section 7.
Notation: a = solar absorptance (air mass zero), e = infrared emittance. "eN" = normal,
"eH" = hemispherical. Fluence in O atoms/cm^2 (the unit used by every source; 1 atom/cm^2 =
1e4 atoms/m^2). 1 mil = 25.4 um.

## 0. Summary for strategy

1. The three kickplate candidates are all space-stable over 6 months if they are kept clean.
   MISSE flight data (1 to 4 years, ram and wake, ISS) show delta a <= 0.01 for AZ-93/Z-93P
   and for silver Teflon 5 and 10 mil. Sulfuric anodize rises 0.01 to 0.06 in 1 year, and up to
   0.11 in 4 years with a nickel-acetate seal (VERIFIED, section 1).
2. Anodize is not one coating. Clear sulfuric anodize spans a = 0.27 to 0.50 and e = 0.67 to
   0.88 with thickness, seal, and alloy. Chromic anodize spans e = 0.15 to 0.67. The model must
   carry the anodize as a range or the spec must fix thickness and seal (VERIFIED).
3. 2 mil silver Teflon has e = 0.60 to 0.68. That is too low for a radiator. Use 5 or 10 mil.
4. Second-surface aluminized Kapton is not suitable for any face that can see ram: 6 months at
   ram fluence erodes 21 to 42 um of Kapton, more than 1 mil (DERIVED).
5. The off-facility soak is long compared to every passive time constant. The lumped payload
   time constant to space is about 3.4 h at e = 0.9 and about 100 h with e = 0.03 on all faces
   (DERIVED). Over 1 to 2 weeks every node settles to its orbit-average equilibrium. Stored heat
   (thermal mass, PCM, the 4 Wh battery) cannot carry the payload through the soak. Only
   absorbed environment heat versus emitted heat sets the cold-case result.
6. For that equilibrium, the area-weighted ratio sum(A a)/sum(A e) of the exposed surfaces is
   the lever. A rough sphere-average estimate gives about -57 C for an all-AZ-93 body and about
   -19 C for a ratio of 0.62 (DERIVED, crude). Low-e finishes on the non-radiator faces raise the
   ratio without much loss of on-facility rejection. They are the main passive cold-case lever.
7. The copper strap couples the lenses to the radiators at 0.2 W/K (GIVEN). A passive thermal
   switch in series with the strap at the backstop end fitting is the variable-conductance
   device that suits this payload: the backstop end fitting is stationary. Flight heritage
   exists (paraffin switch, Mars Exploration Rover: closed > 1.2 W/K, open < 0.018 W/K,
   SNIPPET). Louvers, variable-emittance coatings, and PCM do not suit this payload.
8. The 4 Wh battery is useful only if the lens node is isolated. At 0.02 W/K total coupling it
   holds the lens 10 K above its surroundings for about 20 h. At the 0.2 W/K strap it holds 10 K
   for about 2 h (DERIVED).
9. For robotically handled ISS hardware, NASA practice is that removable covers and MLI are
   generally not used for robotic transfers. Protection is passive (finishes, thermal mass,
   scheduling) plus heaters on robot power feeds where available (VERIFIED, section 4.5).

## 1. Property table

### 1.1 Exposure basis for "6 months on ISS"

| Quantity | Value | Status |
|---|---|---|
| MISSE-6 (Columbus) ram, 1.45 yr | 2e21 O/cm^2, 2600 ESH | VERIFIED [S5] |
| MISSE-7B (ELC-2) ram, 1.49 yr | 4.2e21 O/cm^2, 2400 ESH | VERIFIED [S5] |
| MISSE-7B wake | 2.9e20 O/cm^2, 2000 ESH | VERIFIED [S5] |
| MISSE-3 ram, 1.04 yr | 1.2e21 to 1.3e21 O/cm^2, 1750 ESH | VERIFIED [S5] |
| MISSE-2 ram, 3.95 yr | 8e21 to 9e21 O/cm^2, 5000 to 6700 ESH | VERIFIED [S5] |
| Ram fluence per 6 months | 0.7e21 to 1.4e21 O/cm^2 | DERIVED (scaled from above) |
| UV per 6 months, ram | about 800 to 900 ESH | DERIVED |
| Wake fluence per 6 months | about 0.04e21 to 0.1e21 O/cm^2 | DERIVED |
| Solar-cycle effect | MISSE-7 got 2x MISSE-6 AO in similar time | VERIFIED [S5] |
| 6-month ram fluence in the 2026-2027 flight epoch | OPEN; use 1.4e21, upper margin 3e21 | ASSUMED |
| MISSE contamination level | "500 A of silicate or less" | VERIFIED [S5] |

Which faces see ram (GIVEN orientation, INPUTS section 3.1): in +XVV the kickplates face port
and starboard and see only grazing AO. The stowed-lens face sees ram. In YVV (flown at high
beta, VERIFIED in INPUTS 8.1) one kickplate faces ram. Off-facility attitude is OPEN, so any
face can see ram for up to 2 weeks. Recommendation: rate every external finish for ram
fluence (ASSUMED bounding choice).

### 1.2 Table

BOL = start of life. EOL = after about 6 months on ISS. Values are low / nominal / high.
"Nominal" is my pick from the sources and is ASSUMED unless the row says otherwise; the source
values it is drawn from are VERIFIED.

| Finish | a BOL | e BOL | a EOL 6 mo | e EOL 6 mo | Basis |
|---|---|---|---|---|---|
| AZ-93 (ZnO/K-silicate) | 0.13 / 0.15 / 0.17 | 0.89 / 0.91 / 0.93 | 0.14 / 0.16 / 0.23 | 0.90 / 0.91 / 0.92 | Vendor 0.15+/-0.02, 0.91+/-0.02 at >= 5 mil [S6]; MISSE 1-4 yr: 0.15-0.17 BOL, delta 0 to +0.01, e unchanged [S5]; high EOL a = contaminated case (Z-93P on POSA-I, 0.16 to 0.23 with about 5000 A silicone) [S4][S5] |
| Z-93 / Z-93P | 0.14 / 0.14 / 0.17 | 0.91 / 0.92 / 0.92 | 0.13 / 0.15 / 0.23 | 0.90 / 0.91 / 0.92 | Henninger Z-93 0.17/0.92 [S2]; Kauder 0.16/0.92 [S1]; MISSE Z-93P 0.14 to 0.13-0.15 [S5]; LDEF 0.14 to 0.15 after 5.8 yr [S4] |
| Silver Teflon 2 mil | 0.07 / 0.08 / 0.09 | 0.60 / 0.65 / 0.68 | 0.07 / 0.08 / 0.10 | 0.59 / 0.64 / 0.65 | Henninger 0.08/0.68 [S2]; Sheldahl spec a <= 0.09, e >= 0.60 [S3]; MISSE-2 ram 4 yr 0.07, e 0.64 to 0.59 [S5] |
| Silver Teflon 5 mil | 0.07 / 0.08 / 0.09 | 0.75 / 0.78 / 0.81 | 0.07 / 0.08 / 0.10 | 0.75 / 0.78 / 0.80 | Henninger 0.08/0.81 [S2]; Sheldahl a <= 0.09, e >= 0.75 [S3]; MISSE-2 ram/wake 4 yr 0.08 to 0.07, e 0.78 to 0.77-0.79 [S5] |
| Silver Teflon 10 mil | 0.07 / 0.09 / 0.10 | 0.80 / 0.85 / 0.88 | 0.08 / 0.10 / 0.12 | 0.80 / 0.85 / 0.88 | Henninger 0.09/0.88 [S2]; Sheldahl a <= 0.10, e >= 0.80 (N) / 0.85 (H) as printed [S3]; MISSE-6/7B ram 0.07-0.09 to 0.09-0.10, e 0.85 to 0.85-0.86 [S5]; high EOL a = 0.12 is ASSUMED contamination margin |
| Clear sulfuric anodize (Type II) | 0.27 / 0.40 / 0.50 | 0.67 / 0.84 / 0.88 | 0.28 / 0.43 / 0.56 | 0.67 / 0.84 / 0.88 | Henninger clear 0.27/0.76, 0.35/0.84, sulphuric 0.42/0.87 [S2]; Kauder thickness series 0.32-0.44 / 0.75-0.85, Type 2 Class 1 0.43/0.67, sealed 0.50-0.70 / 0.84-0.87 [S1]; MISSE SAA 0.40-0.47 BOL, +0.01 to +0.06 in 1 yr, e 0.84-0.90 stable; NiAc-sealed frames +0.08 to +0.11 in 4 yr; hot-DI-sealed tray no change in 1.45 yr [S5] |
| Chromic acid anodize (Type I) | 0.28 / 0.33 / 0.44 | 0.15 / 0.50 / 0.67 | 0.30 / 0.35 / 0.46 | 0.15 / 0.47 / 0.67 | Henninger chromic 0.44/0.56 [S2]; MISSE-6 6061-T6 0.32 to 0.34, e 0.49 to 0.46; older trays 0.28-0.31 / 0.66-0.67 [S5]; LDEF thin variable-anodic clamps 0.33-0.35 / 0.15-0.17, stable 5.8 yr [S4]. e is set by thickness |
| Black anodize (dyed) | 0.65 / 0.88 / 0.94 | 0.82 / 0.86 / 0.89 | 0.65 / 0.88 / 0.94 | 0.82 / 0.86 / 0.89 | Henninger 0.65/0.82, 0.86/0.86 [S2]; Kauder 0.88/0.88, AnoBlack 0.94/0.89 [S1]; MISSE-2 4 yr 0.90 to 0.90, e 0.85; MISSE-7B 6061 0.71 to 0.70, e 0.86 to 0.87 [S5] |
| Hard anodize (Type III) on 6061-T6 | 0.76 / 0.90 / 0.90 | 0.86 / 0.86 / 0.90 | OPEN (ASSUMED as BOL to +0.05) | OPEN (ASSUMED as BOL) | Kauder 6061-T6 0.90/0.86, 7075 0.83/0.87, 2024 0.76/0.90 [S1]. No flight data found |
| Polished 6061 / buffed Al | 0.14 / 0.16 / 0.20 | 0.03 / 0.03 / 0.05 | 0.14 / 0.18 / 0.25 | 0.03 / 0.04 / 0.06 | Kauder polished 0.14/0.03, buffed 0.16/0.03 [S1]; EOL ASSUMED (contamination raises a and e on low-e metals) |
| Bare as-machined 6061 | 0.20 / 0.30 / 0.40 | 0.04 / 0.07 / 0.10 | 0.20 / 0.32 / 0.45 | 0.04 / 0.08 / 0.12 | OPEN: no opened source gives as-machined 6061. ASSUMED range; measure the real parts |
| Chromate conversion (Alodine, Iridite) | 0.24 / 0.42 / 0.50 | 0.04 / 0.08 / 0.14 | 0.25 / 0.45 / 0.57 | 0.04 / 0.08 / 0.14 | Kauder Alodyne 6061 0.44/0.14, 2024 0.42/0.10, Iridite 0.24/0.04 [S1]; MISSE-3 chromate on 2219 0.35-0.50 BOL, +0.01 to +0.07 in 1 yr, e 0.05-0.07 [S5]; LDEF 6061 trailing edge 0.55-0.57 / 0.09-0.11 after 5.8 yr (contamination) [S4] |
| VDA tape (first-surface Al on film, Al foil tape) | 0.08 / 0.12 / 0.20 | 0.02 / 0.03 / 0.035 | 0.08 / 0.14 / 0.23 | 0.02 / 0.04 / 0.05 | Sheldahl first-surface Al polyimide tape a <= 0.14, e <= 0.035 [S3]; Henninger VD Al 0.08/0.02, Mystic aluminized Kapton tape 0.09/0.03, 3M 425 foil 0.20/0.03 [S2]; EOL ASSUMED |
| Aluminized Kapton, Kapton side out (second surface) | 0.36 / 0.41 / 0.49 | 0.50 / 0.75 / 0.86 | OPEN, not usable in ram | OPEN | Henninger 1/2/5 mil: 0.38/0.67, 0.41/0.75, 0.46/0.86 [S2]; Sheldahl 0.5-5 mil a <= 0.36-0.49, e >= 0.50-0.81 [S3]. Erodes 21-42 um per 6 months in ram (DERIVED, section 2.4) |
| Goldized Kapton tape (gold side out) | 0.19 / 0.25 / 0.30 | 0.02 / 0.03 / 0.04 | 0.19 / 0.26 / 0.33 | 0.02 / 0.03 / 0.05 | Sheldahl first-surface gold polyimide tape a <= 0.30, e <= 0.03 [S3]; 3M gold tape 0.23-0.26 / 0.02-0.04 [S1] (row alignment in that table is uncertain); EOL ASSUMED |
| Gold plating | 0.19 / 0.22 / 0.30 | 0.02 / 0.03 / 0.04 | 0.19 / 0.23 / 0.33 | 0.02 / 0.03 / 0.05 | Henninger electroplated 0.23/0.03, VD gold 0.19/0.02 [S2]; Kauder electrolytic 0.20/0.02 [S1]; Sheldahl gold coating typical 0.28/0.02 [S3]; gold is inert to AO; EOL ASSUMED |
| Electroless nickel | 0.39 / 0.40 / 0.45 | 0.07 / 0.08 / 0.09 | 0.39 / 0.41 / 0.45 | 0.07 / 0.09 / 0.09 | Henninger 0.39/0.07 [S2]; Kanigen 0.45/0.08 [S1]; MISSE-6 ram 0.42 to 0.41, wake 0.39 to 0.39, e 0.09 unchanged [S5] |
| Aeroglaze Z306 black | 0.93 / 0.95 / 0.96 | 0.88 / 0.90 / 0.91 | 0.93 / 0.95 / 0.96 | 0.88 / 0.91 / 0.94 | Kauder Chemglaze Z306 0.96/0.91 [S1]; vendor > 0.95 / 0.90 (INPUTS 8.3, VERIFIED); LDEF 8.7e21 O/cm^2: a 0.95 to 0.93, e 0.90 to 0.94, coating almost fully eroded [S7] |
| Bare copper (fittings, straps) | 0.26 / 0.32 / 0.55 | 0.02 / 0.03 / 0.04 | OPEN | OPEN | Henninger buffed Cu 0.30/0.03; Cu foil tape plain 0.32/0.02, sanded 0.26/0.04, tarnished 0.55/0.04 [S2]. AO oxidizes copper; EOL ASSUMED toward the tarnished value |

Measurement notes (VERIFIED [S2]): Henninger and Kauder emittance is normal emittance from a
room-temperature emissometer, accuracy about +/-0.02 (+/-0.04 for selective materials); a is
+/-0.015. Henninger states "Coating thickness is critical" for anodize and that confirmation
measurements on the real material are recommended before flight. Kauder table 4.9 (films and
tapes) prints its values one row offset from the labels; the Henninger original confirms the
silver Teflon values above.

### 1.3 High a/e finishes (for selected faces in the cold case)

| Finish | a/e nominal | Status |
|---|---|---|
| Gold (plate, tape) | about 7 to 10 | DERIVED from table |
| Polished or buffed aluminum, VDA | about 4 to 5 | DERIVED; Sheldahl "typical a/e 4-5" VERIFIED [S3] |
| Chromate conversion | about 3 to 6 | DERIVED |
| Electroless nickel | about 5 | DERIVED |
| Thin chromic anodize (LDEF clamps) | about 2.1 to 2.3 | VERIFIED [S4] |
| Black anodize, Z306 | about 1.0 to 1.1 | DERIVED |
| Clear sulfuric anodize | about 0.4 to 0.6 | DERIVED |
| AZ-93, silver Teflon | about 0.1 to 0.2 | DERIVED |

## 2. Practical constraints for the three kickplate candidates

Plates: 6061-T6, 0.200 m x 0.150 m x 0.0125 m (GIVEN).

### 2.1 AZ-93 white paint

- Process: sprayed inorganic paint (silicate binder). "Nominal dry thickness 5.0 +/- 1.5 mils
  (over 85% of coated area)", full cure 7 days, adhesion ASTM D3359 not less than 3A, use range
  -180 C to 1400 C, "Nonspecular white" (VERIFIED [S6]). Primer and surface preparation: not on
  the vendor page; OPEN.
- Thickness: 127 +/- 38 um (VERIFIED). a is quoted only at >= 5 mil; thinner paint has higher
  a. AZ-93 sprayed about 2 mil thick on flexible substrates measured a = 0.17 to 0.21 BOL
  (VERIFIED [S4]).
- Mass: about 6 to 10 g per plate face (ASSUMED paint density 1500 to 2500 kg/m^3).
- Edges and holes: mask threads, faying surfaces, and grounding pads (ASSUMED standard practice).
  A brittle ceramic film on sharp edges chips; break edges to a small radius (ASSUMED).
- Handling and contamination: the coating is porous (SNIPPET, patent citing AZ-93 drawbacks of
  porosity, thermochromic behavior, and modest electrostatic dissipation). It is the ISS
  "bellwether for effects of contamination": 5000 A of silicone took Z-93P from 0.15 to 0.23
  (VERIFIED [S5]). Keep silicones away; gloves; bag after cure.
- AO and UV for 6 months: no measurable change on MISSE in ram or wake for 1 to 4 years
  (VERIFIED [S5]). Vendor: under 4% change in a after 5.6e22 O/cm^2 and 701 ESH VUV (VERIFIED
  [S6]).
- Grounding and charging: AZ-93 lists no surface resistivity (non-conductive, VERIFIED [S6]).
  Conductive alternatives: AZ-2100-IECW a = 0.15+/-0.02, e = 0.90+/-0.02, 1e8 to 1e9 ohm/sq;
  AZ-2000-IECW a = 0.28, 1e4 to 1e6 ohm/sq (VERIFIED, vendor product list [S6]). Whether ISS
  requires dissipative paint on this payload: OPEN (ask Aegis/NASA).
- Specular versus diffuse: diffuse. No glints, but a bright diffuse surface near the lens field
  of view adds scattered light (ASSUMED qualitative).
- Rework: strip and respray; a fresh coat needs 7 days cure. Touch-up of small damage:
  OPEN.
- Cost and lead time: not published. Vendor says AZW/LA-II is more expensive than AZ-93
  (VERIFIED [S6]). OPEN.

### 2.2 Silver Teflon tape (second-surface silver FEP with 3M 966 acrylic)

- Process: pressure-sensitive tape applied by hand to a clean surface. Cleaning with IPA/water
  or heptane. 50% of ultimate bond in 20 min, 90% in 24 h, 100% in 72 h; apply at 21 C to 39 C;
  do not apply below 10 C (VERIFIED [S3]). Applied in a controlled area with gloves; new blade
  per cut (VERIFIED [S3]).
- Construction: FEP 0.5 to 10 mil, silver 1500 A, Inconel overcoat 275 A, adhesive 2.3 mil;
  widths 25 to 100 mm standard; 33 m rolls (VERIFIED [S3]). 0.150 m plate width needs two
  strips side by side or a custom width; seams are bare gaps (ASSUMED).
- Thickness and areal mass: 5 mil 333 g/m^2, 10 mil 606 g/m^2 (VERIFIED [S3]); about 10 g and
  18 g per 0.030 m^2 plate (DERIVED).
- Temperature: continuous -60 C to 120 C, intermittent -185 C to 230 C, "Zero peel strength of
  acrylic pressure sensitive adhesive is at about -45 C" (VERIFIED [S3]). Sheldahl also says
  "once properly applied, low temperature holding is generally satisfactory" (VERIFIED [S3]).
  The off-facility soak can go below -45 C; adhesion margin is OPEN.
- Edges and holes: trim around fastener heads; keep tape out of bolted faying surfaces
  (ASSUMED: PSA creep relaxes preload). Trapped-air blisters: perforated tape is available
  (0.76 mm holes on 6.35 mm centers, 1.1% open area) (VERIFIED [S3]).
- Handling: vacuum-deposited coatings are "fragile" and damaged by moderate abrasion
  (VERIFIED [S3]). Fingerprints on FEP raise a (ASSUMED).
- AO and UV for 6 months: FEP erosion yield 2.00e-25 cm^3/atom (VERIFIED [S8]) gives 1.4 to
  2.8 um per 6 months in ram (DERIVED), small against 127 or 254 um. MISSE 4-year data show
  no material change for 5 and 10 mil (VERIFIED [S5]). SiOx-coated versions exist for AO
  protection (VERIFIED [S3][S5]). Long-term UV/thermal-cycling embrittlement of FEP: OPEN for
  6 months (not expected to matter, ASSUMED).
- Grounding and charging: silver/Inconel layer sits under insulating FEP and is not measured
  for resistivity (VERIFIED [S3]). Without a conductive top coat, surface charges "can build
  potentials of 20,000 to 30,000 volts" (VERIFIED [S3], context is radiation-belt charging).
  ITO-coated silver FEP tape with conductive 3M 9703 adhesive is a catalog item (VERIFIED [S3]).
  ISS LEO charging requirement for this payload: OPEN.
- Specular versus diffuse: specular second-surface mirror. Sun glint into the lenses is a
  risk near optics. Embossed film before coating gives "a more diffuse reflection pattern"
  (VERIFIED [S3]).
- Rework: peel and replace; clean adhesive residue (ASSUMED). Shelf life 12 months; retest
  older material (VERIFIED [S3]).
- Cost and lead time: not published. OPEN.

### 2.3 Regular anodize (clear sulfuric, Type II)

- Process: tank process, MIL-A-8625 Type II; seal options sodium dichromate, nickel acetate,
  cobalt acetate, or hot water (VERIFIED [S5]). NASA authors "recommend hot deionized (DI)
  water seal" because NiAc or nickel fluoride sealed anodize darkened after only 800 ESH
  (VERIFIED [S5]). One hot-DI-specified baseplate still darkened; batches vary (VERIFIED [S5]).
- Thickness: sets e. Kauder thickness series 0.75 / 0.81 / 0.85 for three increasing
  thicknesses (VERIFIED [S1]; the unit as printed is ambiguous). Specify thickness, seal, and
  measure witness coupons from the same batch (ASSUMED recommendation).
- Edges and holes: anodize is an electrical insulator; mask grounding pads and faying surfaces,
  and treat them with chromate conversion (ASSUMED standard practice). Sharp edges and thread
  roots get uneven film (ASSUMED).
- Handling: hard, abrasion resistant, tolerant of handling and cleaning (ASSUMED).
- AO and UV for 6 months: e stable; a rises +0.01 to +0.06 in 1 year (VERIFIED [S5]).
- Grounding: insulating film; ground through masked bolted joints (ASSUMED).
- Specular versus diffuse: follows the substrate finish; bead-blast before anodize for a
  diffuse surface (ASSUMED).
- Rework: strip and re-anodize; removes some base metal (ASSUMED).
- Cost and lead time: not published; local job-shop process (ASSUMED shortest lead time and
  lowest cost of the three).
- Thermal fit: a/e of about 0.4 to 0.6 makes the kickplates warmer than AZ-93 or silver
  Teflon. That hurts the on-facility hot case and helps the cold case.

### 2.4 AO erosion depth per 6 months in ram (DERIVED from VERIFIED yields)

| Material | Erosion yield (cm^3/atom) | Depth at 0.7e21 / 1.4e21 O/cm^2 |
|---|---|---|
| FEP Teflon | 2.00e-25 (VERIFIED [S8]) | 1.4 / 2.8 um |
| Kapton H | 3.00e-24 (VERIFIED [S8]) | 21 / 42 um; 1 mil gone at 0.85e21 |
| Z306 polyurethane | >= 5e-25 (VERIFIED [S7]) | >= 3.5 / >= 7 um |
| Zinc oxide/silicate, anodize, metals | no measurable change on MISSE (VERIFIED [S5]) | none |

## 3. Passive cold-case measures without MLI

### 3.1 Why the soak is an equilibrium problem (DERIVED)

- Lumped capacity 5.5 kJ/K (DERIVED in INPUTS 7). Exposed area about 0.135 m^2 (envelope
  0.165 m^2 minus the 0.030 m^2 mounting face, DERIVED).
- Radiative conductance 4 sigma T^3 at -20 C = 3.68 W/m^2/K.

| Exposed e (all faces) | G to space (W/K) | Time constant (h) | Loss at -20 C to 0 K (W) |
|---|---|---|---|
| 0.90 | 0.447 | 3.4 | 28.3 |
| 0.50 | 0.248 | 6.2 | 15.7 |
| 0.20 | 0.099 | 15.4 | 6.3 |
| 0.05 | 0.025 | 61.5 | 1.6 |
| 0.03 | 0.015 | 102.5 | 0.9 |

All are short against 168 to 336 h. Low-e finishes still help: they damp the orbit swing and
they shift the equilibrium (next item).

- Crude orbit-average equilibrium of an isothermal convex body (sphere-average fluxes):
  sigma T^4 = r q_s + q_IR with r = sum(A a)/sum(A e), q_IR about 80 W/m^2 per unit area
  (0.33 view factor x 241 W/m^2), q_s = 200 to 300 W/m^2 (solar with 0.39 eclipse plus
  albedo). All ASSUMED scoping inputs; the orbital-heating topic owns the real fluxes.

| r | T (q_s 200) | T (q_s 250) | T (q_s 300) |
|---|---|---|---|
| 0.176 (all AZ-93) | -61 C | -57 C | -53 C |
| 0.317 (AZ-93 radiators + VDA elsewhere) | -49 C | -43 C | -37 C |
| 0.45 (AZ-93 radiators + gold elsewhere) | -39 C | -32 C | -25 C |
| 0.62 (AZ-93 radiators + black anodize elsewhere) | -28 C | -19 C | -11 C |
| 1.0 | -8 C | +3 C | +13 C |

The r values use radiator area 0.0626 m^2 (INPUTS 3.3) and 0.0724 m^2 of other exposed
area (DERIVED). This matches the INPUTS 7 estimate of about -60 C for AZ-93. The real cold
case is colder than the sphere average when the low-a faces face the sun and the high-e faces
face space; the transfer attitude is OPEN.

### 3.2 Low-e finishes on non-radiator surfaces

Candidates for stationary non-radiator faces (hood, mounting-plate exposed area, lens cover,
inner cavity walls that do not need to radiate): VDA tape (e 0.03), gold (e 0.02 to 0.03),
polished aluminum (e 0.03), Alodine (e 0.04 to 0.14). Each face with e about 0.03 instead of
0.9 cuts its loss about 30x (DERIVED). Gold and VDA tapes are 81 to 133 g/m^2 (VERIFIED [S3]).
Hot-case penalty: a sunlit thin low-e part reaches a high temperature (a/e 4 to 10). Bolted
to the structure it adds heat to the structure on-facility (DERIVED qualitative).

Alodine is the low-cost default for unpainted 6061: it keeps the surface conductive for
grounding and gives e about 0.08 (VERIFIED range 0.04 to 0.14).

### 3.3 Radiation shield or single-layer cover

One low-e shield (e 0.03 both sides) over a surface of e 0.9 gives an effective emittance of
about 0.015 (DERIVED: inner gap e_eff = 1/(1/0.9 + 1/0.03 - 1) = 0.030; shield balance gives
about 0.5 x 0.030). That equals about half the loss of VDA tape applied directly. The outer
face of the shield can carry a high a/e finish to collect sunlight. Shields must be rigid and
robot-safe (section 4.5).

### 3.4 Closing the open cavity

An open cavity radiates with an effective emittance near 1 (ASSUMED, multiple reflections).
Off-facility the lenses already face an aluminum cover (GIVEN). Make the cover inner face low-e
(gold, VDA, polished) so the lenses radiate to a warm low-e surface; make the cover outer face
the high a/e or low-e finish chosen by the model (ASSUMED). The aperture area is OPEN; for
0.01 m^2 at -20 C the open-cavity loss is about 2.2 W (DERIVED, e_eff 0.95).

### 3.5 Low-conductance mounting

Material data: G10 normal 0.52 to 0.61 W/m/K and warp 0.77 to 0.86 W/m/K over 250 K to 300 K
(DERIVED from the NIST fit, VERIFIED coefficients [S9]); Ti-6Al-4V 6.6 W/m/K at 250 K and
7.6 W/m/K at 300 K (DERIVED from NIST fit [S9]); Ultem 1000 0.18 to 0.24, typical 0.22 W/m/K
(SNIPPET, vendor sheets); 304 stainless 14.4 W/m/K (INPUTS 8.4).

Per-part bulk conductance, G = k A / L (DERIVED, contact resistance ignored, so upper bounds):

| Part | G10 (k 0.56) | Ultem (k 0.22) | Ti-6Al-4V (k 6.6) |
|---|---|---|---|
| M3 washer OD 7, ID 3.2, t 1 mm | 0.017 W/K | 0.0067 W/K | 0.20 W/K |
| M3 washer, t 2 mm | 0.0085 W/K | 0.0033 W/K | 0.10 W/K |
| M4 washer OD 9, ID 4.3, t 1 mm | 0.028 W/K | 0.011 W/K | 0.32 W/K |
| M4 washer, t 2 mm | 0.014 W/K | 0.0054 W/K | 0.16 W/K |
| M3 standoff OD 5.5, ID 2.5, L 10 mm (G10 warp) | 0.0015 W/K | 0.0004 W/K | 0.012 W/K |
| M3 standoff, L 20 mm | 0.0008 W/K | 0.0002 W/K | 0.0062 W/K |
| M4 standoff OD 7, ID 3.3, L 10 mm (G10 warp) | 0.0025 W/K | 0.0007 W/K | 0.020 W/K |
| M4 standoff, L 20 mm | 0.0012 W/K | 0.0003 W/K | 0.0099 W/K |

Steel bolt shank (core 0.85 d, L 10 mm): M3 0.0074 W/K, M4 0.013 W/K (DERIVED).

Isolated bolted joint (washer between parts, washer under head, bushing on shank, bulk only):
M3 G10 about 0.022 W/K, M4 G10 about 0.036 W/K, M3 Ultem about 0.010 W/K, M4 Ultem about
0.017 W/K per fastener (DERIVED). Titanium washers give little isolation (0.1 to 0.3 W/K);
titanium is useful as long standoffs or as the bolt (DERIVED). Metal-to-metal per-bolt
conductance for comparison: OPEN (conduction-paths topic). Polymer washers creep and lose
preload under thermal cycling; Loctite is GIVEN on all joints (ASSUMED concern; check torque
retention).

Where isolation helps: between the imaging assembly node and the radiators (strap switch,
section 4.1), and between the lens cover and the cold structure. Isolating the whole payload
from the mounting plate conflicts with the on-facility need to stabilize through the plate
(GIVEN, INPUTS 2.2).

### 3.6 High a/e finishes on selected faces

See section 1.3. Faces that see the sun most off-facility are unknown (OPEN attitude).
Robust choice: raise r on all non-radiator faces (section 3.1) instead of betting on one
sun-facing face (ASSUMED).

## 4. Passive variable heat rejection (stationary parts only)

Time scales: eclipse about 36 min = 2160 s (DERIVED, INPUTS 8.1); unpowered soak 1 to 2 weeks.

### 4.1 Thermal switches

| Item | Value | Status |
|---|---|---|
| Paraffin switch, Mars Exploration Rover battery | closed > 1.2 W/K, open < 0.018 W/K | SNIPPET (SAE 2002-01-2275 abstract) |
| Same, development test | closed about 0.6 W/K, open 0.019 W/K | SNIPPET (SAE 2002-01-2273 abstract) |
| Starsys/JPL 1996 switch | 0.015 to 0.45 W/K between 290 K and 298 K | SNIPPET |
| Mechanism | paraffin in a seal boot closes two aluminum surfaces; springs open them | SNIPPET |
| Two-phase bellows switch (ACT prototype) | on 0.7 W/K, on/off ratio 20 | VERIFIED [S10] |
| Mass, size, set points of the MER switch | OPEN | OPEN |
| Vendors | Starsys (heritage), Advanced Cooling Technologies (prototype) | VERIFIED [S10] / SNIPPET |

Fit to this payload: put the switch in series with the lens strap at the backstop end fitting
(stationary). Closed it matches the 0.2 W/K strap; open it is about 10x lower. Set point
between the lens cold limit and the on-facility operating band, for example 0 C to +10 C
(ASSUMED; the model should sweep it). Eclipse: the switch reacts on the paraffin melt time
scale (minutes to hours, OPEN) and is not needed in eclipse on-facility because the Jetson can
heat (GIVEN). Soak: the open switch lengthens the lens time constant but does not change the
lens equilibrium over 2 weeks if other paths (motor path, radiation) remain (DERIVED, section
3.1). Its value is that the lens equilibrium is then set by the lens, the cover, and the motor
path, not by the radiators.

Bimetallic switches and shape-memory actuators: no flight-qualified product with numbers was
found for this size; OPEN.

### 4.2 Louvers at small scale

GSFC CubeSat louvers (bimetallic springs) flew on Dellingr in 2018 (VERIFIED [S11]). Measured
open-versus-closed difference for a 1U face: 0.5 to 0.9 W at a 60 C to 70 C heater set point
(VERIFIED [S11]). The design-analysis open-louver effective emittance was only 0.054 versus
0.03 closed (VERIFIED [S11]). Bimetal actuation range example -20 C to +30 C (SNIPPET).
Pioneer closed-louver effective emittance 0.04 (SNIPPET). Verdict: the modulation is too small
for 50 W and the blades near optics add glint and robot-snag risk (ASSUMED). Drop.

### 4.3 Thermostatic and shape-memory devices

Thermostatic flaps and shape-memory hinges are the same family as louvers; no flight numbers
found (OPEN). Drop for the model.

### 4.4 Variable-emittance and thermochromic coatings

VO2 smart radiator device: e 0.31 at 23 C to 0.81 at 100 C; with top stack e 0.35 to 0.81 and
measured a = 0.28 (baseline 0.43); VO2 transition about 68 C; "stability of the very thin VO2
layer ... under a simulated space environment remains relatively unknown"; no VO2 flight named
(VERIFIED [S12]). Doped manganite tiles flew on JAXA spacecraft (VERIFIED mention [S12]).
The transition temperature is far above the cold-case need (about -20 C) and the hot-case need
is to radiate below 60 C. Low maturity. Drop.

### 4.5 Phase-change material

Paraffin latent heat about 200 kJ/kg (ASSUMED typical). Eclipse at 30 W net loss: 64.8 kJ,
0.32 kg wax plus container (DERIVED); the lumped payload alone swings 11.8 K for the same loss
(DERIVED). The Jetson 25 W eclipse heater does the same job with no mass (GIVEN). Soak at 10 W
for 2 weeks: 12.1 MJ, about 60 kg wax (DERIVED). Drop for both cases.

### 4.6 The 4 Wh heater battery

- 4 Wh = 14.4 kJ (DERIVED, INPUTS 2.1). On the whole payload it is 2.6 K once (DERIVED).
- Thermostatted on an isolated lens node (DERIVED, steady power = G x deltaT):

| Lens coupling G | deltaT 5 K | deltaT 10 K |
|---|---|---|
| 0.20 W/K (strap closed) | 1.0 W, 4 h | 2.0 W, 2 h |
| 0.05 W/K | 0.25 W, 16 h | 0.5 W, 8 h |
| 0.02 W/K | 0.10 W, 40 h | 0.2 W, 20 h |
| 0.01 W/K | 0.05 W, 80 h | 0.1 W, 40 h |

- Use: ride-through of a short cold excursion (for example one robotic overnight park),
  not the 2-week soak. Needs a thermostat that closes near -15 C (ASSUMED). Battery chemistry
  output at low temperature: OPEN.

### 4.7 What "NASA moving away from MLI" can mean

- VERIFIED [S13] (ISS external transfer planning, ICES 2018): for robotic (EVR) transfers
  "thermal protection is purely passive and rarely reliant on removable protective thermal
  covers", and "Robotically removed covers/MLI are generally not pursued". Heaters may be
  powered through robot-compatible power feeds, and overnight-park positions are chosen in a
  benign environment. A small ORU "thermal clock" is about 2 h (VERIFIED [S13]).
- VERIFIED [S5]: ISS MLI is 15 to 20 double-aluminized Kapton layers with beta cloth covers;
  beta cloth darkens under UV; AO erodes Kapton (section 2.4).
- ASSUMED interpretation: for a 6 kg robotically handled payload, MLI adds snag and debris
  risk, workmanship cost, contamination, and degraded small-blanket performance (seams and
  penetrations). A low-e finish (e 0.03) or a single rigid shield (e_eff about 0.015) gets
  much of the benefit with none of the handling issues.
- Accepted instead (from the same sources): low a/e and low-e finishes, rigid covers,
  thermal mass, heaters on robot power, and scheduling of transfers in a favorable beta or
  park position (VERIFIED [S13]). The exact NASA or Aegis guidance behind the owner's statement
  is OPEN; ask Aegis for the written requirement.

## 5. Ranked recommendation for the model

Carry as design variables (most important first):

1. Kickplate radiator finish: AZ-93 (nominal 0.16/0.91 EOL; contaminated high 0.23). Best
   stability, diffuse near optics. Add AZ-2100-IECW as the grounding fallback (same a).
2. Kickplate radiator finish: silver Teflon 10 mil (0.10/0.85 EOL). Carry 5 mil as a
   variant (0.08/0.78). Lowest a; specular glint and adhesive cold limit are the risks.
3. Kickplate radiator finish: clear sulfuric anodize, hot-DI seal, as a range
   (a 0.28 to 0.56, e 0.67 to 0.88 EOL). Cheapest; warmer in both cases. The model should show
   whether its higher a/e helps the cold case more than it hurts the hot case.
4. Non-radiator low-e class (VDA tape, gold, polished Al, Alodine): one variable with
   e 0.03 to 0.10 and a 0.12 to 0.45, per face. Main cold-case lever (section 3.1).
5. Black anodize (0.88/0.86) as the high-e, high-a option for inner cavity walls, baffles near
   optics, and selected faces. Same class covers hard anodize and Z306.
6. Lens strap thermal switch: on 0.2 to 1.2 W/K, off 0.015 to 0.02 W/K, set point swept.
7. Fastener isolation per joint: 0.01 to 0.04 W/K (polymer) versus metal-to-metal (OPEN).
8. Lens cover inner and outer finish (low-e inside; outer per item 4 or 5).
9. Battery heater on the lens node, 0 to 4 Wh, only if items 6 and 7 isolate the lens.

Drop (with reason):

- Silver Teflon 2 mil: e 0.60 to 0.68, too low for a radiator.
- Chromic acid anodize: e 0.15 to 0.67 depends on process; little flight data; covered by the
  anodize range and the low-e class.
- Hard anodize: same thermal class as black anodize.
- Second-surface aluminized Kapton: 1 mil erodes through in about 0.85e21 O/cm^2 of ram AO.
- Goldized Kapton as a separate item: covered by the gold low-e class.
- Z306 outside: AO erosion and particles near optics; black anodize gives the same a and e.
- Electroless nickel and bare copper: small internal areas; model as fixed low-e values
  (0.40/0.08 and 0.32/0.03), not as variables.
- Louvers, variable-emittance coatings, PCM: insufficient modulation, low maturity, or useless
  on the 2-week scale (section 4).

## 6. Unverified and open items

- 6-month EOL for hard anodize, bare as-machined 6061, VDA, gold, copper: ASSUMED.
- As-machined 6061 a and e: no source opened; measure the real parts.
- AZ-93 primer, application details, touch-up method; all costs and lead times: OPEN.
- MER paraffin switch mass, size, set point: SNIPPET or OPEN (SAE papers not opened).
- Ultem conductivity: SNIPPET. Contact conductance of isolators and metal joints: OPEN.
- ISS charging and grounding requirement for this payload; Aegis requirement text on MLI: OPEN.
- Silver Teflon adhesive performance below -45 C over 2 weeks: OPEN.
- Real off-facility attitude and fluxes: OPEN (orbital-heating and iss-environment topics).

## 7. Sources actually opened

- [S1] L. Kauder, Spacecraft Thermal Control Coatings References, NASA/TP-2005-212792, GSFC,
  Dec 2005. NTRS 20070014757. Tables 4.1 to 4.9, pages 40 to 49.
- [S2] J. H. Henninger, Solar Absorptance and Thermal Emittance of Some Common Spacecraft
  Thermal-Control Coatings, NASA RP-1121, GSFC, 1984. NTRS 19840015630. Pages 4 to 16 (scan).
- [S3] Sheldahl, The Red Book, Rev E, 24 Jan 2020 (copy at jbc-tech.com). Pages 8 to 12, 45,
  49, 53, 67 to 68, 95 to 99.
- [S4] M. Finckenor, H. G. Pippin, G. Frey, MISSE Thermal Control Materials with Comparison
  to Previous Flight Experiments, NTRS 20080031037.
- [S5] M. M. Finckenor, J. L. Golden, M. Kravchenko, Analysis of International Space Station
  Vehicle Materials Exposed on MISSE From 2001 to 2011, NASA/TP-2013-217498. NTRS 20140003183.
  Tables 2 to 12, 21 to 23.
- [S6] AZ Technology web pages: product/1/az-93 and products-cat/1/paints-coatings
  (aztechnology.com), read Nov 2026.
- [S7] J. L. Golden, Selected Results for LDEF Thermal Control Coatings, NTRS 19930019090
  (N93-28279), pages 1099 to 1105.
- [S8] B. A. Banks, J. A. Backus, K. K. de Groh, Atomic Oxygen Erosion Yield Predictive Tool
  for Spacecraft Polymers in Low Earth Orbit, NASA/TM-2008-215490. NTRS 20090011780 (MISSE 2
  PEACE yields, fluence 8.43e21).
- [S9] NIST Cryogenic Material Properties pages: G-10 CR and Ti-6Al-4V fit coefficients
  (trc.nist.gov). Fits valid to 300 K.
- [S10] N. Van Velson, C. Tarau, W. G. Anderson, Two-Phase Thermal Switch for Spacecraft
  Passive Thermal Management, ICES-2015-51.
- [S11] A. Evans, Design and Testing of the CubeSat Form Factor Thermal Control Louvers,
  SSC19-P4-23. NTRS 20190028943.
- [S12] Low Solar Absorptance, High Emittance Performance Thermochromic VO2-Based Smart
  Radiator Device, PMC9783994 (2022).
- [S13] R. A. Henson, J. Iovine, Determining Thermal Capabilities for External Transfer
  Operations on the International Space Station, ICES 2018. NTRS 20180004474.

SNIPPET-only leads (not opened): SAE 2002-01-2273 and 2002-01-2275 (MER paraffin switch);
Ultem vendor sheets; patent text on AZ-93 porosity; Golden LDEF CP-3134 Z306 erosion of at
least 10 um on leading edge.
