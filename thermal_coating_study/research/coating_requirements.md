# Coating Requirements for the Payload on TAMU-SPIRIT (ELC-3)

Question from the owner: what exactly is the ISS specular limit, is it a NASA requirement,
does it apply to this payload, and, after all requirements that limit thermal control
coatings are applied, which coatings are viable for one coating on every exposed surface?

Inputs read first: `research/coating_values_check.md` (called "the check" below),
`research/coatings_and_passive_options.md` and its review. Values that the check already
verified are re-used and cited as [CHK]; they were not re-derived here.

Tags. VERIFIED = read by this author in a source opened for this file (document and page or
paragraph named). SNIPPET = search-result text only, source not opened. ASSUMED = engineering
judgement or memory, not re-read. DERIVED = arithmetic or logic on VERIFIED items.
Applicability: CERTAIN, PROBABLE, UNKNOWN (for this payload, on a TAMU-SPIRIT carrier).
Notation: a = solar absorptance, eN = normal emittance, eH = total hemispherical emittance,
BOL = beginning of life, 6 mo = after about 6 months on the facility plus up to 2 weeks
in transfer. 1 mil = 25.4 um.

---

## 1. Direct answers

**What the specular limit is.** The text, quoted word for word in two NASA proposer's
guides, is:

> "Payload Surface Specular Reflectivity. External payload surfaces with a view to any ISS
> or other external payload surface shall have a specular reflectivity of 10% or less
> (SSP 57003, Revision H, Paragraph 3.4.3)."

Source: SSP 51071 Baseline, "External Payloads Proposer's Guide to the ISS", ISS Program,
JSC, August 2017, section 4.1.4 "Thermal", page 4-8 (VERIFIED); and GSFC 420-01-09, 2015,
same wording, "Section 3.4.3" (VERIFIED). The requirement sits in the thermal section, next
to the radiator view-factor rule and the rule that a payload must not reject heat to its
neighbours. SSP 57003 itself was not found in public form; only these quotations were read.
No opened source gives the waveband, the angle or the measurement method for this
requirement. The only ISS definition found is in SSP 57000 Rev R (pressurized payloads):
"Specularity: Defined as the ratio of the flux leaving a surface or medium by regular
(specular) reflection to the incident flux" (VERIFIED, glossary). Related interior limits use
400 to 700 nm (WORF payloads, 10 percent specular; SSP 57000 Rev R, VERIFIED). The current
revision of SSP 57003 is Rev M (listed as applicable in a 2024 ISS deployer IDD, VERIFIED);
whether 3.4.3 still reads "10%" in Rev M is UNKNOWN.

**Is it a NASA requirement?** Yes. SSP 57003 is an ISS Program (NASA JSC) interface
requirements document for attached payloads. SSP 51071 states that the ELC version
(SSP 57003-ELC) is "the principle source of interface design requirements for attached
payloads flying on the ELC" and that the IRD requirements "are allocated to an external
payload ... through the applicability matrix in the unique payload ICD" (section 5.1.2.1,
VERIFIED). The rationale is not written in any opened source. The evidence points to two
reasons: (1) thermal: reflected sunlight concentrated onto ISS hardware and neighbour
payloads. The rule sits in the thermal section; SAGE III obtained concurrence for it from
the ISS Passive Thermal Control Systems group by computing heat transfer from its silver
Teflon surfaces to the ISS (ICES-2017-170, VERIFIED); the Columbus external sites limit
reflected solar plus infrared onto other segments to 30 W/m^2 average and 60 W/m^2 local
(SSP 51071 4.3.3, VERIFIED). (2) cameras and robotics: JAXA prohibits specular materials
such as silver Teflon on one face of i-SEEP payloads as a "Restriction due to the FOV for
robotic operation" and accepts "white paint and beta-cloth" (JMX-2017108, 3.2 item (14),
VERIFIED), and standard silver Teflon on the Canadian Mobile Servicing System "exhibits
excessive glare" for its video cameras (Kleiman 2021, abstract, VERIFIED). Glare to EVA
crew is a plausible third reason but no source found says so (ASSUMED).

**Does it apply to this payload?** PROBABLE, not certain. The chain is: SSP 57003 (and
-ELC) -> NASA-to-Aegis ICD for the facility (applicability matrix) -> Aegis-to-experiment
IDD. TAMU-SPIRIT documents say only that each experiment gets an IDD "negotiated after an
experiment is selected" and that Aegis "obtains NASA safety approval" and certifies each
carrier "safe to fly" (TAMU-SPIRIT QRG v3 and Fall 2026, VERIFIED). The proposal template
asks the experimenter to justify compliance with "ISS external payload restrictions"
(SNIPPET). No public Aegis document mentions surface finishes. On a MISSE-type facility
almost every face of a pallet-carrier experiment sees the facility, a neighbour carrier,
the ELC or the truss, so if the rule is flowed down it covers nearly every surface
(DERIVED). Practice shows the rule is administered by analysis and concurrence, not as an
absolute ban: silver Teflon is "a common thermal control material on the ISS"
(NASA/TP-2013-217498 section 7, VERIFIED); the SCaN Testbed on the P3 ELC (ELC-3) flew
1.22 m^2 of 10 mil silver Teflon radiators (TFAWS 2014, VERIFIED); SAGE III on ELC-4 used
silver Teflon extensively after PTCS concurrence (VERIFIED); MISSE has carried silver and
aluminized Teflon coupons since 2001 (TP-2013-217498 Tables 21 to 23, VERIFIED). Only
Aegis can say whether a small hosted experiment gets the same treatment.

**What it does to the three current candidates.**

| Candidate | Specular limit | Net effect |
|---|---|---|
| AZ-93 white | Meets the intent. Vendor states "Nonspecular white" (VERIFIED). JAXA accepts white paint where it bans silver Teflon (VERIFIED). No measured specular fraction was found; a single measurement or a certificate of compliance will probably be asked for | Viable, the baseline |
| Silver FEP 5 mil, smooth | Fails as written: about 90 percent specular, specular reflectance about 0.8 (the check, DERIVED from NASA CR-165657) | Viable only with Aegis/NASA concurrence (as SAGE III did) plus a cold adhesion test |
| Silver FEP 10 mil, smooth | Same as 5 mil | Same, and the adhesive edge-peel load at -60 to -100 C is higher than for 5 mil (ASSUMED) |
| Embossed silver FEP | About 15 percent "specularity" (CR-165657), so a specular reflectance of about 0.13; still above 10 percent (DERIVED) | Does not cure the problem; reduces it |

---

## 2. Requirements that limit the coating

"Applies" is for this payload on a TAMU-SPIRIT pallet carrier (the payload, 0.2 x 0.15 x
0.15 m and 6 kg, fits the pallet carrier volume 381 x 203 x 229 mm and 10 kg of the Fall
2026 QRG, VERIFIED; the science carrier underdeck volume is too small).

### 2.1 Requirements table

| # | Requirement (short) | Source, paragraph | Applies? | Tag |
|---|---|---|---|---|
| R1 | Specular reflectivity <= 10 % for external surfaces with a view to ISS or other payloads | SSP 57003 Rev H 3.4.3, quoted in SSP 51071 4.1.4 p.4-8 and GSFC 420-01-09 | PROBABLE (via Aegis ICD/IDD); administered by concurrence in practice | Quote VERIFIED; SSP 57003 text not opened |
| R2 | Active radiators: cumulative view factor <= 0.1 to ISS radiators or to the envelope of any other S3/P3 site | SSP 57003-ELC Rev D 3.4.4.2, quoted in SSP 51071 4.1.4 | UNKNOWN; facility level. Affects radiator orientation, not coating choice | Quote VERIFIED |
| R3 | No use of the ELC as a heat sink; no rejection of heat to neighbouring payloads; heat rejection by radiation only | SSP 57003-ELC Rev D 3.4.4.3, quoted in SSP 51071 4.1.4 | PROBABLE at carrier level | Quote VERIFIED |
| R4 | Survive 6 h unpowered in translation and power-downs | SSP 57003-ELC Rev D 3.4.4.1.1, quoted in SSP 51071 | Facility level; this payload already plans 2 weeks unpowered | Quote VERIFIED |
| R5 | Experiments must withstand -46 C to 55 C unpowered; passive samples are thermally cycled over that range | TAMU-SPIRIT QRG Fall 2026, 2.1.7 | CERTAIN (Aegis document). Note: the payload's predicted -80 to -100 C is outside this range; ask Aegis | VERIFIED |
| R6 | M&P per NASA-STD-6016 (or SSP 30233 for ISS); non-compliant use needs a Material Usage Agreement (MUA) | NASA-STD-6016C (2021) 4.1.6; SSP 57000 Rev R 3.11.1 points to SSP 51700 3.10 | PROBABLE, through Aegis' M&P process | VERIFIED (6016C, 57000); SSP 30233 not opened (site refused) |
| R7 | For non-mission-critical and COTS hardware, M&P may be limited to safety of flight (flammability, toxic offgassing) and vehicle compatibility (vacuum outgassing) | NASA-STD-6016C 4.1.3 [MPR 22] | PROBABLE: likely the tailoring a hosted experiment gets | VERIFIED |
| R8 | Flammability: nonflammable or self-extinguishing per NASA-STD-6001B Test 1; ceramics and metal oxides exempt; flammable material < 0.25 mm thick on metal > 1.6 mm thick acceptable by analysis | NASA-STD-6016C 4.2.1.1 [MPR 44] a and g | CERTAIN: the payload is in the pressurized cabin before transfer and after return | VERIFIED |
| R9 | Toxic offgassing per NASA-STD-6001B Test 7 for nonmetallics in habitable compartments; ceramics, metal oxides, inorganic glasses exempt | NASA-STD-6016C 4.2.1.2 [MPR 45] | CERTAIN (cabin phase) | VERIFIED |
| R10 | Vacuum outgassing: ASTM E595 TML (less WVR) <= 1.0 %, CVCM <= 0.1 %; ceramics and metal oxides exempt; tighter limits near contamination-sensitive surfaces | NASA-STD-6016C 4.2.3.6 [MPR 95]; same limits in the ISS deployer IDD NR-NRCSD-S0003 Rev A 4.4.13.3 | CERTAIN | VERIFIED |
| R11 | ISS external contamination: design-to 130 A/year on sensitive surfaces from all sources; payload delivers a contamination-source characterization (vacuum-exposed nonmetallics, area, temperature, ASTM E1559 data); "control and minimize the use of silicones (... silicone-based thermal control paints ...)" | SSP 41000 3.2.6.1.3 and 3.3.10.3 calling SSP 30426 Rev D 3.4 to 3.6, per SSP 51071 3.2.x p.3-30 to 3-31 | CERTAIN in substance; delivered via Aegis | Guide text VERIFIED; SSP 30426 not opened |
| R12 | External environment survivability: critical properties must meet operational needs for life-cycle exposure (AO, UV, plasma, vacuum, thermal cycling, contamination) | NASA-STD-6016C 4.2.3.7 [MPR 97] | CERTAIN | VERIFIED |
| R13 | Atomic oxygen design flux 5.0e21 atoms/cm^2/year at external payload locations | SSP 51071 3.2.4 | CERTAIN as a design value; measured MISSE-FF values were 3.3e20 to 4.5e20 per year [CHK] | VERIFIED |
| R14 | No silver-plated fasteners where the silver is directly exposed to AO for more than 2 weeks (silver forms a "loose, friable, black oxide") | NASA-STD-6016C 4.2.6.6.2 [MPR 202] | Not directly: silver FEP silver is under FEP and Inconel. Cut edges expose a thin silver line (ASSUMED small). Note: one ISS deployer IDD bans "silver" outright as an SSP 30233 material (NR-NRCSD-S0003 Rev A 4.4.13.2, VERIFIED); SSP 30233 Rev F, per search, bans silver plating on wiring boards and bus bars only (SNIPPET) | VERIFIED (6016C) |
| R15 | Plasma: exposed materials, "including surface coatings", must not break down at ISS floating potential +20/80 V (inboard of SARJ) or +20/90 V (outboard, including SARJ); induced current < 0.25 mA; identify dielectric surfaces of arcing concern | SSP 51071 3.2.9 p.3-36 (CVDS EL-06 data list) | CERTAIN as data delivery. All candidate coatings are dielectric layers of 25 to 330 um; breakdown far above 90 V expected (ASSUMED) | VERIFIED |
| R16 | EMC, grounding SSP 30240, ESD SSP 30243, bonding SSP 30245 | SSP 51071 4.1.9 | PROBABLE. Bonding faying surfaces must stay conductive (masked from coating). No surface-resistivity requirement for external thermal coatings was found in any opened ISS source | Pointer VERIFIED; SSP 30240/30243/30245 not opened (site refused) |
| R17 | Charging precedent: ISS uses non-conductive Z-93/AZ-93 on its ATCS radiators and silver Teflon widely; ITO is used "for both thermal control and static dissipation" on some ISS items | TP-2013-217498 sections 5.1, 7 | Indicates dissipative coatings are not generally required in LEO (DERIVED) | VERIFIED |
| R18 | IVA touch temperature: 0 C to 45 C non-hazardous; outside, control by analysis of contact | SSP 51721 Baseline (Sep 2019) 4.9.2.1 | CERTAIN for crew handling after return through the airlock; affects procedures, not the coating | VERIFIED |
| R19 | EVA incidental contact: -118 C to +113 C (-180 F to +235 F) or heat-rate limits; KOZ / no-touch areas for sharp edges | SSP 51721 4.10.1.1 and 4.10 | PROBABLE (contingency EVA only on facility). The payload's -80 to -100 C is inside the limit | VERIFIED |
| R20 | Sharp edges and corners: minimum radii for crew operations in the pressurized volume | SSP 57000 Rev R 3.12.8.2 | CERTAIN (cabin handling). Edge radii also help paint and tape adhesion | VERIFIED |
| R21 | Frangible materials: identify; preclude release of debris; Aegis must be told up front of "shatter-prone, contact-sensitive" materials | TAMU-SPIRIT QRG 2.5; NR-NRCSD-S0003 Rev A 4.4.1 (analogous ISS IDD) | CERTAIN (Aegis text) | VERIFIED |
| R22 | Pallet carrier hardware is "exposed to handling and space environments once their protective covers are removed by the crew" | TAMU-SPIRIT QRG v3 2.4 | CERTAIN: the coating will be handled near crew gloves and the transfer tray | VERIFIED |
| R23 | Secondary fastener locking (Loctite 222MS or locking insert); NASA GEVS testing | TAMU-SPIRIT QRG Fall 2026 2.1.6 | CERTAIN; mask threads | VERIFIED |
| R24 | Ground handling in a class 10K cleanroom, 20 to 24 C, RH <= 50 % | TAMU-SPIRIT QRG tables 5 and 6 | CERTAIN; fine for both paint and tape | VERIFIED |
| R25 | Venting: trapped air must escape at airlock depress (tape over recesses; enclosed volumes) | Practice: SAGE III slit tape over recessed bolt heads (ICES-2017-170); vent-ratio limit in NR-NRCSD-S0003 4.4.2 | PROBABLE (airlock cycle) | VERIFIED practice; limit for Aegis UNKNOWN |

### 2.2 What the requirements mean for coatings (DERIVED unless tagged)

- Inorganic paints (AZ-93, Z-93P, AZW/LA-II, AZ-2100-IECW, YB-71P) are zinc oxide or zinc
  orthotitanate in potassium silicate: ceramics/metal oxides. They are exempt from the
  flammability, offgassing and E595 tests of NASA-STD-6016C (R8 to R10). This is the
  cleanest M&P position available. Whether Aegis' M&P reviewer accepts the exemption for
  a silicate paint, or wants a MAPTIS rating, is to be asked (ASSUMED likely accepted).
- Silver FEP tape: FEP is an extremely low flammability fluoropolymer (ASSUMED, memory);
  the 3M 966 acrylic adhesive is flammable. Under R8 g, the 5 mil tape (127 um FEP + 58 um
  adhesive = 0.19 mm) on 12.5 mm aluminum is "acceptable by analysis"; the 10 mil tape
  (254 + 58 um = 0.31 mm) exceeds 0.25 mm unless the analysis counts only the adhesive.
  Sheldahl describes the 966 adhesive as providing "a strong bond with low outgassing"
  (Red Book p.63 and the other 966 tape pages, VERIFIED) but gives no E595 numbers for it
  (UNKNOWN; check outgassing.nasa.gov). Test 7 offgassing for the tape in the cabin: rating
  not found (UNKNOWN; the tape is widely used on ISS hardware such as SAGE III).
- Silicone binders and silicone adhesives (S13GP:6N/LO-1, AZ-410, silicone-adhesive tapes)
  run against R11, which names "silicone-based thermal control paints" as a source to
  minimize. Not banned, but every square centimetre must be reported and justified.
- R1 removes every second-surface mirror (silver FEP, aluminized FEP, ITO versions, quartz
  OSR) unless Aegis/NASA accept it by concurrence. It leaves diffuse white paints, beta
  cloth and anodize.
- R16/R17: no ISS document opened requires a dissipative exterior coating. If Aegis does
  require one, the white-paint answer is AZ-2100-IECW (same a as AZ-93) and the tape answer
  is ITO silver FEP (a about 0.05 higher, fragile).
- R5: the Aegis thermal-cycle qualification range stops at -46 C. The silver FEP adhesive
  ratings (3M service -40 C; Sheldahl continuous -60 C; "zero peel" about -45 C) [CHK] fall
  in the band between the Aegis test floor and the payload's predicted -80 to -100 C.
  AZ-93 is rated -180 C to 1400 C (vendor, VERIFIED [CHK]).
- R20/R21/R22: thick ceramic paint chips at sharp edges and is porous; it must be applied
  over broken edges and kept off handling points. Tape lifts at corners and is scratched
  easily ("silver Teflon must be handled very carefully as it can be damaged (scratched)
  relatively easily", ICES-2017-170, VERIFIED). Quartz OSRs are glass: a frangible item in
  the cabin.

---

## 3. Coating matrix

### 3.1 Properties

a and e are BOL / 6 mo. e is normal (eN) unless marked eH; vendor e values are of unstated
type and are treated as eN. Flight changes are ISS MISSE data from TP-2013-217498 unless
tagged.

| Coating | a BOL | a 6 mo | e | Specular | AO / UV | Outgassing, M&P | Conductive | Low temperature | ISS external heritage |
|---|---|---|---|---|---|---|---|---|---|
| AZ-93 (ZnO / K-silicate) | 0.15 +/- 0.02 at >= 5 mil (vendor) | 0.16 (upper 0.18) [CHK] | eN 0.91; eH 0.87 DERIVED [CHK] | Nonspecular (vendor) | No change 1 to 4 yr ram and wake, Table 12 | Inorganic; exempt class | No (vendor "N/A") | Vendor -180 C | ISS ATCS radiators use this class (TP section 5.1); MISSE 1 to 7 |
| Z-93P (Alion) | 0.14 | 0.13 to 0.15 (Table 11) | eN 0.91 | Diffuse (ASSUMED) | Stable | Inorganic | No | ASSUMED as AZ-93 | MISSE 2 to 6; ISS radiators |
| Z-93C55 (conductive Z-93) | no source opened | - | - | Diffuse (ASSUMED) | UNKNOWN | Inorganic (ASSUMED) | Yes (name only) | UNKNOWN | UNKNOWN; supplier status UNKNOWN |
| AZ-2000-IECW | 0.28 +/- 0.02 | UNKNOWN | 0.90 +/- 0.02 | UNKNOWN | UNKNOWN | Inorganic | 1e4 to 1e6 ohm/sq | UNKNOWN | UNKNOWN |
| AZ-2100-IECW | 0.15 +/- 0.02 at >= 5 mil | UNKNOWN; vendor "maintains optical and electrical properties" | 0.90 +/- 0.02; eH about 0.86 (DERIVED, same ratio as AZ-93) | "Nonspecular white" | MISSE, POSA-I (vendor) | Inorganic | 1e8 to 1e9 ohm/sq | Vendor -180 C to 1000 C | MISSE (vendor statement) |
| AZW/LA-II | 0.09 +/- 0.02 at >= 10 mil | <= 0.12 (vendor: +0.03 after 4 yr MISSE; 6 mo DERIVED as at most that) | 0.91 +/- 0.02 | "Nonspecular white" | AO 7.4e20, 832 ESH: < 4 % change in a (vendor) | Inorganic | No | Vendor -180 C | MISSE (vendor) |
| YB-71P / AZ70-WIZT (Zn2TiO4 / K-silicate) | 0.12 / 0.09 to 0.10 | 0.11 to 0.12 / 0.09 to 0.10 (Tables 13, 14) | eN 0.86 to 0.88 / 0.90 to 0.91 | Diffuse (ASSUMED) | Stable 1 to 4 yr | Inorganic | No | UNKNOWN | MISSE 1 to 4. Neither is on the current AZ product list (VERIFIED absence); availability UNKNOWN |
| S13GP:6N/LO-1 (ZnO / silicone) | 0.18 | ram 0.20; wake 0.23 after 900 ESH, 0.34 after 4900 ESH (Table 15) | eN 0.90 | Diffuse | UV darkens it where AO does not bleach it | Silicone binder: R11 concern | No | UNKNOWN | MISSE only |
| AZ-410 (silicone) | 0.06 to 0.10 at 8 to 12 mil; 0.10 to 0.15 at 2 to 7 mil | UNKNOWN | 0.91 +/- 0.03 | "White" | No data | Silicone: R11 concern | No | Vendor -190 C | None stated |
| Aeroglaze A276 (polyurethane) | 0.22 to 0.28 (Gilmore Table 4.1) | LDEF trailing edge 0.28 -> 0.55 in 5.8 yr; leading edge 0.23 (Gilmore Table 4.4); 6 mo UNKNOWN | 0.88 | Diffuse | Binder erodes in ram, darkens in UV off-ram | Organic; flammability test needed | No | UNKNOWN | LDEF; no ISS data opened |
| Silver FEP 5 mil, smooth, 3M 966 | 0.08 (spec <= 0.09) | 0.08 (upper 0.10) [CHK] | eH 0.76 (calorimetric) [CHK] | About 90 % specular | Stable 4 yr MISSE; erosion 0.3 to 3 um per 6 mo ram [CHK] | "Low outgassing" (Sheldahl, no E595 numbers); adhesive flammable, < 0.25 mm total | No (silver not measured; FEP insulating) | 3M -40 C; Sheldahl -60 C continuous; LN2 shock failure on Al [CHK] | MISSE; SAGE III (5 mil) |
| Silver FEP 10 mil, smooth, 3M 966 | 0.08 to 0.09 (spec <= 0.10) | 0.09 (upper 0.11) [CHK] | eH 0.81 DERIVED [CHK] | About 90 % specular | As 5 mil | Total 0.31 mm > 0.25 mm rule (R8 g) | No | As 5 mil; higher edge load (ASSUMED) | "Usual thickness" on ISS (TP section 7); SCaN on ELC-3 |
| Embossed silver FEP | as smooth, possibly +0.03 if the silver crazes (G74 via [CHK]) | UNKNOWN | as smooth | About 15 % (CR-165657) | as smooth | as smooth | No | as smooth | Shuttle Orbiter radiators (CR-165657) |
| Ion-beam textured silver FEP (Kleiman) | "very close to the original values" (no numbers) | same | same | "Milky white"; specular share not given | Later surface treatment added for AO/VUV | as smooth | No | as smooth | Flight samples (paper); Canadian MSS application |
| ITO silver FEP 5 / 10 mil | <= 0.14 / <= 0.15 (spec) | UNKNOWN; ITO on Kapton lost conductivity on MISSE-7 (TP section 7) | >= 0.75 / >= 0.85 (spec) | Specular | ITO resistance rose 20 kohm/sq -> 2e6 to 3e6 in 17 months (on Kapton) | ITO tape adhesive 966 or 9703 | 2 to 10 kohm/sq | -60 C continuous, -75 C intermittent [CHK] | Used on ISS items for dissipation (TP) |
| SiOx-coated silver FEP 5.5 mil | 0.08 | 0.08 (Table 23, 4 to 5 yr) | eN 0.80 | Specular | Stable | as smooth | No | as smooth | MISSE 1, 2 |
| Aluminized FEP tape 5 / 10 mil | <= 0.14 / <= 0.15 (Red Book p.63 spec) | 2 mil: 0.12 -> 0.12 (Table 21) | eN, eH >= 0.75 / >= 0.85 (spec) | Specular | Stable | as silver FEP | No | as silver FEP | MISSE-6 |
| Quartz OSR (second-surface mirror tiles) | 0.05 to 0.08; diffuse version 0.11 (Gilmore Table 4.1) | Stable to UV; contamination-sensitive (Gilmore) | 0.80 | Specular (diffuse variant exists) | Inert | Bonded tiles; adhesive outgassing | No (needs ITO and bonding) | Bonded glass on Al: CTE mismatch (ASSUMED) | Satellites; no ISS payload use found |
| Beta cloth (plain / aluminized) | 0.29 to 0.36 | 0.30 to 0.42 (Tables 17 to 20) | eN 0.87 to 0.91 | Diffuse | Darkens in UV | Fabric, Teflon on glass; fiber shedding in cabin (ASSUMED) | No | Fine (ASSUMED) | ISS MLI covers |
| White PEO / ceramic conversion | 0.16 to 0.43 (lab, silicate baths on 6061) | UNKNOWN | 0.72 to 0.93 (lab) | Diffuse | Lab VUV studies only | Inorganic, integral | No | Integral layer (ASSUMED good) | None found |
| White anodize | no source opened | - | - | - | - | - | - | - | None found |
| Clear sulfuric anodize (Type II) | 0.27 to 0.70 by process | +0.01 to +0.06 within about 800 ESH; NiAc seal up to 0.59 [review] | eN 0.67 to 0.88 | Follows substrate finish | Darkens; seal-dependent | Inorganic | No (insulating film) | Integral | Widely on ISS hardware and MISSE trays |
| Chromic anodize (Type I) | 0.28 to 0.44 | small rise | eN 0.15 to 0.67 by thickness | as above | Stable | Inorganic | No | Integral | MISSE |

### 3.2 Verdict against the requirements

Key: M = meets, F = fails, C = needs concurrence, waiver or MUA, T = needs a test,
U = unknown, - = not relevant.

| Coating | R1 specular | R8/R9 flam./offgas | R10/R11 outgas./silicone | R12/R13 AO/UV 6 mo | R14 silver | R15/R16 plasma, ESD | R5 cold, adhesion | R20-R22 handling, frangible | Thermal fit for 50 W radiator | Overall |
|---|---|---|---|---|---|---|---|---|---|---|
| AZ-93 | M (vendor statement; measurement may be asked) | M (inorganic, exempt) | M (exempt) | M | - | M unless dissipative coating required | M | T: chipping at edges, porous, touch marks | Good (a/eH 0.18) | VIABLE |
| AZ-2100-IECW | M | M | M | M (vendor; no data opened) | - | M including dissipative | M | as AZ-93 | Good (0.17 to 0.18) | VIABLE if ESD required |
| AZW/LA-II | M | M | M | M (+0.03 in 4 yr) | - | M | M (vendor range); T for 10 mil thick film on cycling | as AZ-93, thicker film | Best diffuse (a/eH about 0.10 to 0.14) | VIABLE with condition (cost, thickness) |
| Z-93P, YB-71P, AZ70-WIZT | M | M | M | M | - | M | M | as AZ-93 | Good | Equivalent alternates; availability U |
| Z-93C55, AZ-2000-IECW | M | M | M | U | - | M dissipative | U | as AZ-93 | AZ-2000: a 0.28, poor | Not needed; AZ-2100 is better |
| S13GP:6N/LO-1 | M | U | C (silicone, R11) | F off-ram: 0.18 -> 0.23 to 0.34 | - | M | U | M | Degrades | RULED OUT |
| AZ-410 | M | U | C (silicone) | U (no data) | - | M | U | M | Good on paper | RULED OUT (no heritage, silicone) |
| Aeroglaze A276 | M | T (organic) | U | F off-ram (LDEF 0.28 -> 0.55); erodes in ram | - | M | U | M | Poor | RULED OUT |
| Silver FEP 5 mil smooth | F / C | M by analysis (0.19 mm < 0.25 mm) | M | M | M (silver covered) | M (U if dissipative required) | T (outside 3M and Sheldahl ratings below -60 C) | T: scratches, edge lift, seams | Best (a/eH 0.10 to 0.13) | CONDITIONAL |
| Silver FEP 10 mil smooth | F / C | C (0.31 mm > 0.25 mm unless FEP counted nonflammable) | M | M | M | as 5 mil | T (higher edge load) | as 5 mil, stiffer at edges | Best (0.11 to 0.14) | CONDITIONAL, second to 5 mil |
| Embossed silver FEP | F (about 13 %) / C, small reduction | as smooth | M | M | M | as smooth | T | as smooth | Slightly worse a | Only helps a concurrence case |
| Ion-textured silver FEP | U (no number) | as smooth | M | U (AO protection added) | M | as smooth | T | as smooth | Good | UNKNOWN, specialist supplier |
| ITO silver FEP | F / C | as smooth | M | C: ITO conductivity degrades | M | M dissipative | T (-75 C intermittent) | Fragile ITO | a 0.14 to 0.15: no gain over AZ-93 | RULED OUT unless ESD required and tape mandated |
| Aluminized FEP | F / C | as smooth | M | M | - | as smooth | T | as smooth | a 0.14 to 0.15 with lower e than AZ-93 | RULED OUT (no gain) |
| Quartz OSR | F / C | M (glass) | adhesive U | M | - | needs ITO | T (bonded glass) | F: frangible glass in cabin, small tiles on edges | Good | RULED OUT |
| Beta cloth | M | M (heritage) | M | darkens to 0.42 | - | M | M | Fabric attachment; fibers | Poor (a/e about 0.4) | RULED OUT for radiators |
| White PEO, white anodize | M | M | M | U | - | M | M | M | U (lab 0.16 to 0.43) | RULED OUT (no flight data; cannot be modelled with confidence) |
| Clear sulfuric anodize | M if bead-blasted (ASSUMED) | M | M | Darkens up to +0.06 | - | M | M | M (hard, robust) | Poor for 50 W (a/e 0.4 to 0.8) | Drop is right on thermal grounds |
| Chromic anodize | M | M | M | M | - | M | M | M | e too low and process-set | Drop is right |

On the owner's earlier drop of anodize: it was right for a 50 W radiator because a/e is 2 to
4 times that of AZ-93, and its a is process-dependent and darkens in 6 months. It was not
right on practicality grounds: anodize is the most robust, cheapest and easiest finish to
handle, it meets R1 and all M&P items, and it is the obvious finish for any face that should
run warm in the cold case (DERIVED from the property table and [review]).

### 3.3 Application on this hardware

| Item | AZ-93 (and the other silicate paints) | Silver FEP tape |
|---|---|---|
| Who applies | AZ Technology, Huntsville: in-house HVLP spray, booth for parts up to about 9 m^2, controlled temperature, humidity and particulates (vendor application page, VERIFIED). No licensing scheme for other applicators was found (search; UNKNOWN). Bare aluminum: abrade, no primer; chromate conversion "must be completely removed" [CHK] | Hand applied by the experimenter (SAGE III wrote its own procedure from Sheldahl and GSFC procedures, VERIFIED); clean with IPA/water or heptane; apply at 21 to 39 C [CHK] |
| Thickness, cure | 5.0 +/- 1.5 mil; 7 days full cure (AZ-93); AZW/LA-II 7 to 13 mil, 7 to 14 days (VERIFIED) | 72 h to full bond [CHK] |
| Edges and corners of 12.5 mm plates | Spray reaches edges; break all edges to a radius first (R20 needs radii anyway); ceramic chips on sharp edges (ASSUMED) | Do not wrap over sharp edges; stop short or radius the edge; round cut-outs ("Cutouts were circular to avoid sharp corners which may catch or peel up", VERIFIED SAGE III); edges of the plates (12.5 mm) need separate strips |
| Fasteners, threads, bonding faces | Mask threads, faying and bonding surfaces (R16, R23); masked areas stay bare or chem-film | Trim around heads; slit over recesses so trapped air vents (R25, VERIFIED SAGE III practice) |
| Inner cavity faces | Line-of-sight spray; inside corners build up thickness; reachable if the cavity is coated before assembly (ASSUMED) | Small faces: many cut pieces and seams |
| Seams | None | 0.150 m faces need two strips or a custom width; seams are bare [CHK] |
| Repair | Strip and respray, 7-day cure; touch-up method UNKNOWN (ask vendor) | Peel and patch (SAGE III patched cut-outs after TVAC, VERIFIED) |
| Cost and lead time | Not published (UNKNOWN). AZW/LA-II "more expensive than AZ-93" (VERIFIED) | Not published (UNKNOWN); tape shelf life 12 months [CHK] |
| Stray light in the camera cavity | A white diffuse inner face scatters light into the optics (ASSUMED, not a requirement) | A specular inner face makes ghost images and glints into the optics (ASSUMED) |

---

## 4. Recommended viable set

### 4.1 Carry into the thermal model with confidence

**AZ-93 white paint (baseline).** Meets every requirement found, with the M&P exemptions
of an inorganic coating, no adhesive cold limit, diffuse, and ISS heritage on 6061.

| Value | Hot case / nominal | Cold case |
|---|---|---|
| a | BOL 0.15; 6 mo 0.16; upper 0.18 [CHK] | 0.15 (floor 0.13) |
| eH | 0.87 (eN 0.91 x 0.955, DERIVED [CHK]); range 0.85 to 0.89 | 0.87 |
| Minimum temperature | none in the payload range (vendor -180 C) | - |

**AZ-2100-IECW, only if Aegis requires a dissipative exterior.** Use a = 0.15 BOL,
0.16 6 mo (ASSUMED equal to AZ-93; MISSE data claimed by vendor but not opened),
eH = 0.86 (eN 0.90 x 0.955, DERIVED), no minimum temperature in range (vendor -180 C).

### 4.2 Viable only with a stated condition

**AZW/LA-II (low-absorptance silicate white).** Condition: confirm price and lead time with
AZ Technology, and that a 7 to 13 mil inorganic film survives the payload's edges and
thermal cycling (vendor rating -180 C; ask for adhesion data on 6061 at that thickness).
Model values: a BOL 0.09 (tolerance 0.07 to 0.11); 6 mo 0.10, upper 0.12 (vendor 4-year
MISSE change +0.03, used in full as the upper bound, DERIVED); eH 0.87 (eN 0.91 x 0.955,
DERIVED, same ratio as AZ-93); no minimum temperature in range. This is the coating that
gets close to silver FEP absorptance without the specular, adhesive and handling problems.

**Silver FEP tape, 5 mil (prefer to 10 mil).** Two conditions, both needed:
(1) written Aegis/NASA acceptance of the specular surfaces (concurrence as for SAGE III, or
a waiver) after a reflected-heat analysis to the facility and neighbours; (2) a coupon test
of the 966 acrylic tape on 6061 with the real edges and fasteners through a slow soak at the
predicted minimum (-100 C or the model value) and several cycles [CHK section 7]. Model
values: a BOL 0.08 (cold case 0.07 to 0.08), 6 mo 0.08, upper 0.10; eH 0.76; adhesive limit
flag: 3M service -40 C, Sheldahl continuous -60 C, zero peel about -45 C [CHK]. Embossing
does not satisfy condition (1) by itself (about 13 percent specular).

**Silver FEP tape, 10 mil.** Same two conditions, plus a flammability analysis that the
0.31 mm tape is acceptable (R8 g limit 0.25 mm). Model values: a BOL 0.08 to 0.09, 6 mo
0.09, upper 0.11; eH 0.81 (DERIVED); same adhesive flags. It has a higher emittance than
5 mil but a higher edge-peel load at low temperature (ASSUMED).

**Z-93P, YB-71P, AZ70-WIZT.** Thermally equivalent to AZ-93 (or better for AZ70-WIZT,
a 0.09 to 0.10, eN 0.91) and stable on MISSE, but current supply is UNKNOWN. Use only if a
supplier confirms; model as AZ-93 with their own BOL a.

### 4.3 Ruled out

| Coating | Reason |
|---|---|
| S13GP:6N/LO-1, AZ-410, other silicone whites | Silicone contamination (R11); S13GP darkens 0.18 -> 0.23 to 0.34 off-ram on ISS; AZ-410 has no flight data |
| Aeroglaze A276 | Darkens in UV off-ram (LDEF 0.28 -> 0.55), erodes in ram, a 0.22 to 0.28 even at BOL |
| ITO silver FEP | Specular; a 0.14 to 0.15 removes its advantage over AZ-93 or AZ-2100-IECW; ITO fragile and degrades on ISS; -75 C intermittent rating |
| Aluminized FEP | Specular, a 0.14 to 0.15 with lower e than AZ-93: no gain |
| Quartz OSR | Specular, frangible glass in the cabin, tile bonding on small faces and edges |
| Beta cloth | a/e about 0.35 to 0.45 and rising; a fabric that needs attachment; not a radiator finish |
| White PEO, white anodize | No flight data; lab a 0.16 to 0.43; cannot be modelled with confidence |
| Clear sulfuric and chromic anodize | Thermally unsuitable for the radiator (owner's drop confirmed on thermal grounds); keep sulfuric anodize in mind for faces that should run warm |
| Ion-beam textured silver FEP | Not ruled out on merit; UNKNOWN specular number and supply. Ask only if silver FEP is wanted and concurrence is refused |

---

## 5. Questions for Aegis Aerospace (and NASA through Aegis), in priority order

1. Does the TAMU-SPIRIT facility ICD with NASA carry SSP 57003 paragraph 3.4.3 (specular
   reflectivity of 10 percent or less, or its current Rev M wording) and allocate it to
   pallet-carrier experiments? Please give the exact text, revision, waveband and the
   accepted verification (analysis, measurement, certificate). Are silver or aluminized
   Teflon surfaces accepted on experiments, and under what area limit or concurrence
   process (for example ISS PTCS concurrence as for SAGE III)?
2. Is a white silicate paint (AZ-93, AZ-2100-IECW or AZW/LA-II) on all exposed surfaces
   acceptable to you without further data? Will you ask for a measured specular fraction?
3. Is there any surface-resistivity or charge-dissipation requirement for exterior
   coatings on an experiment (SSP 30243 / SSP 30245 flow-down)? What bonding class and
   resistance are required between the experiment and the pallet-carrier plate, and which
   faces must stay bare or chem-filmed?
4. Which M&P standard and process do you apply to experiments (SSP 30233, NASA-STD-6016
   with the 4.1.3 tailoring for non-critical hardware)? Do you need MAPTIS flammability
   (Test 1) and offgassing (Test 7) ratings or MUAs for: AZ-93, Sheldahl silver FEP with
   3M 966? Do you accept the ceramic/metal-oxide exemption for silicate paints?
5. Contamination: what materials list do you need (vacuum-exposed nonmetallic area,
   temperatures, ASTM E1559 data)? Any limit on silicone near the facility?
6. Thermal: the QRG qualification range is -46 C to 55 C unpowered. The payload predicts
   -80 to -100 C during up to 2 weeks unpowered in transfer. Is that 2-week unpowered
   period real, is the transfer tray powered, and will you accept a coupon test down to
   the predicted minimum for the coating and tape?
7. Handling: the pallet carrier is handled by crew with its cover removed. Are porous
   white paint or scratch-sensitive tape acceptable on handled faces? Do you require
   handling points, no-touch markings or a protective cover during cabin operations?
8. Heritage: which exterior finishes have your MISSE-FF experiments and carriers used
   (white paint, silver Teflon, anodize), and which did NASA question?
9. Viewing: the payload carries a camera in an open cavity. Is a NASA viewing analysis
   required (QRG 2.3.2), and does it include glare toward ISS cameras or robotics?

---

## 6. Sources

### 6.1 Opened and read for this file

| Key | Document | URL | Used for |
|---|---|---|---|
| [SSP51071] | SSP 51071 Baseline, External Payloads Proposer's Guide to the ISS, ISS Program, JSC, Aug 2017 (effective 09-29-2017) | https://explorers.larc.nasa.gov/2021APMIDEX/pdf_files/External-Payloads-Proposers-Guide-to-ISS-SSP-51071-Baseline.pdf | Specular text (4.1.4 p.4-8), ELC thermal rules, IRD flow-down (5.1.2.1), contamination (p.3-30 to 3-31), AO (3.2.4), plasma (3.2.9), EMC pointers (4.1.9), Columbus reflected-heat limit (4.3.3). Its footnote 41 on the specular line points to SSP 51700 in the reference list, while the text names SSP 57003; the 2015 guide's footnote points to SSP 57003. Treated as an editorial slip |
| [PG15] | External Payloads Proposer's Guide to the ISS, GSFC 420-01-09, 2015 | https://explorers.larc.nasa.gov/HPSMEX/MO/pdf_files/ISS-External-Payload-Proposers-Guide.pdf | Same specular text, "Section 3.4.3" |
| [SSP57000] | SSP 57000 Rev R, Pressurized Payloads IRD, Oct 2015 (NTRS 20190001390) | https://ntrs.nasa.gov/api/citations/20190001390/downloads/20190001390.pdf | Specularity definition; 20 % work-surface and 10 % WORF (400 to 700 nm) limits; scope statement that payloads going outside must meet SSP 57003; M&P 3.11.1; sharp edges 3.12.8.2 |
| [SSP51721] | SSP 51721 Baseline, ISS Safety Requirements Document, Sep 2019 (NTRS 20210009936) | https://ntrs.nasa.gov/api/citations/20210009936/downloads/SSP%2051721-Baseline.pdf | IVA touch temperature 4.9.2.1; EVA incidental contact 4.10.1.1; KOZ/no-touch areas |
| [6016C] | NASA-STD-6016C, Standard Materials and Processes Requirements for Spacecraft, 2021 | https://s3vi.ndc.nasa.gov/ssri-kb/static/resources/2021-09-30_nasa-std-6016c_-_approved.pdf | 4.1.3, 4.1.6, 4.2.1.1, 4.2.1.2, 4.2.3.6, 4.2.3.7, 4.2.6.6.2 |
| [ISEEP] | JAXA JMX-2017108 Rev NC, i-SEEP Payload ICD, Jul 2017 | https://humans-in-space.jaxa.jp/kibouser/library/item/iseep_icd_en.pdf | 3.2 item (14) ban on specular materials for robotic FOV; bonding per SSP 30245; EVA sharp edges 3.8.2 |
| [NRCSD] | Nanoracks/Voyager NR-NRCSD-S0003 Rev A, CubeSat Deployer IDD, 19 Jan 2024 | https://voyagertechnologies.com/wp-content/uploads/2025/10/Voyager-CubeSat-Deployer-IDD_2024.01.26.08.00.15.pdf | SSP 57003 Rev M listed; E595 limits; silver/SSP 30233 statement; frangibles; venting; bonding |
| [QRG3] | TAMU-SPIRIT Quick Reference Guide v3 | https://engineering.tamu.edu/_files/_documents/_content-documents/TAMU-SPIRIT-Quick-Reference-Guidev3.pdf | Transfer via JEM airlock, IDD process, safety certification by Aegis, PC handling exposure |
| [QRG26] | TAMU-SPIRIT Quick Reference Guide, Fall 2026 (Aug 2026) | https://engineering.tamu.edu/_files/_documents/_content-documents/TAMU-SPIRIT-Quick-Reference-Guide-2026-A11y1.pdf | PC volume and mass, -46 to 55 C unpowered, fastener locking, safety |
| [SAGE] | Liles et al., Thermal Design and Analysis of an ISS Science Payload - SAGE III on ISS, ICES-2017-170 (NTRS 20170007404) | https://ntrs.nasa.gov/api/citations/20170007404/downloads/20170007404.pdf | Silver Teflon use, PTCS concurrence for reflective surfaces, tape practice |
| [SCAN] | GRC, Passive Thermal Design approach for the SCaN experiment on the ISS, TFAWS-2014-PT-11 | https://tfaws.nasa.gov/wp-content/uploads/TFAWS-2014-PT-11-Paper.pdf | 10 mil silver Teflon radiators on the P3 ELC |
| [TP13] | Finckenor, Golden, Kravchenko, NASA/TP-2013-217498 (NTRS 20140003183) | https://ntrs.nasa.gov/api/citations/20140003183/downloads/20140003183.pdf | Tables 11 to 24; sections 5.1, 5.2, 6.1, 7 |
| [GIL4] | Gilmore et al., Spacecraft Thermal Control Handbook, ch. 4 "Thermal Surface Finishes" (copy on a university course site) | http://matthewwturner.com/uah/IPT2008_summer/baselines/LOW%20Files/Thermal/Spacecraft%20Thermal%20Control%20Handbook/04.pdf | Table 4.1 (OSR, A276, S13G, beta cloth), Table 4.4 (LDEF paints), ITO and grounding text |
| [AZ] | AZ Technology product pages: paints list; AZ-2100-IECW; AZW/LA-II; AZ-410; application services | https://www.aztechnology.com/products-cat/1/paints-coatings ; /product/5/az-2100-iecw ; /product/2/azw-la-ii ; /product/38/az-410 ; /products-cat/3/paints-coatings-application-development | Vendor values and application facility |
| [RB] | Sheldahl Red Book Rev E, 24 Jan 2020 (copy at jbc-tech.com, already downloaded by the check) | https://www.jbc-tech.com/media/y2zpfrx0/sheldahl-red-book.pdf | Aluminized FEP tape p.63; embossing; 966 "low outgassing" wording; silicone-adhesive tape ratings |
| [KLE] | Kleiman, Reducing the Specular Properties of Metalized Teflon Coverings on Canadian MSS on the ISS, Mechanics and Advanced Technologies 5(3) 2021, abstract page | http://journal.mmi.kpi.ua/article/view/249629 | Glare problem, ion-beam texturing, no numbers |
| [CHK] | `research/coating_values_check.md` and the sources it opened (Henninger RP-1121, GSFC 1974 Ag-FEP report, NASA CR-165657, 3M 966 data sheet) | see that file | Values re-used, not re-read here |

### 6.2 Search-result text only (SNIPPET)

- SSP 30233 Rev F silver statement (plating on wiring boards, terminal boards, bus bars) -
  snebulos.mit.edu copy refused the connection (certificate error).
- NASA-STD-6016B silver-fastener wording (same as 6016C).
- TAMU-SPIRIT call for proposals and proposal template wording ("comply with ISS external
  payload restrictions"); the PDF link returned 404.
- White PEO coating lab values (RSC Advances 2022 and others).
- A 2017 NASA presentation citing SSP 57003 Rev L.
- An Orion paper stating the "LM baseline ISS radiator uses silver Teflon coating"
  (0.11 / 0.88); not opened, not used.

### 6.3 Could not be verified

- SSP 57003 (any revision) and SSP 57003-ELC: not public; paragraph 3.4.3 is known only
  through the two proposer's guides. Its waveband, angle, method, size threshold, exceptions
  and rationale are UNKNOWN. Whether the 10 percent figure survives in Rev M is UNKNOWN.
- SSP 57004 / 57004-ELC, SSP 30426, SSP 30240, SSP 30243, SSP 30245: not opened (not public or
  the mirror site refused). The ESD/bonding statements above rest on SSP 51071 pointers and
  ISS practice in [TP13], [ISEEP], [NRCSD].
- Any MISSE-FF, Aegis or TAMU-SPIRIT document that names allowed surface finishes: none
  found; the IDD is negotiated per experiment.
- Measured specular fraction of AZ-93: vendor says "nonspecular" only.
- 6-month data for AZ-2100-IECW, AZ-2000-IECW, Z-93C55, AZ-410, ion-textured and ITO
  silver FEP on ISS.
- Calorimetric eH for AZ-93 and 10 mil silver FEP (the check uses a ratio).
- Current availability of Z-93P, YB-71P, Z-93C55 (Alion) and AZ70-WIZT.
- Cost and lead time for any coating.
- Whether the payload's ELC-3 site is inboard of the port SARJ (+20/80 V) or treated as
  outboard (+20/90 V); either bound is far below the breakdown of the candidate coatings
  (ASSUMED).
