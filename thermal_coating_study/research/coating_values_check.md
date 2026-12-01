# Coating Values Check: AZ-93, Silver Teflon 10 mil, Silver Teflon 5 mil

Independent check of the three `coatings` entries in `design/study.json` against primary
sources. The checker started from `INPUTS.md` 8.3 and 8A.1, `research/coatings_and_passive_options.md`
(called "the notes" below) and its review, treated them as claims, and re-opened the sources.

Tags follow INPUTS.md section 0. VERIFIED = read by this checker in a source opened in this
check (page, table or figure named). DERIVED = arithmetic on VERIFIED values. SNIPPET = search
result text only. ASSUMED = engineering judgement or textbook knowledge not re-read here.
Notation: a = solar absorptance, eN = normal emittance, eH = total hemispherical emittance.
1 mil = 25.4 um.

## 1. Verdict table

"BOL" = beginning of life. "6 mo" = after about 6 months on facility plus up to 2 weeks
transfer. The model needs eH (diffuse gray exchange), so the emittance columns give eH.

| Coating | Property | study.json | BOL (verified) | 6 mo expected | 6 mo upper | Verdict | Tag | Source |
|---|---|---|---|---|---|---|---|---|
| AZ-93 | a | 0.16 | 0.15 +/- 0.02 (vendor, >= 5 mil); flight coupons 0.15 to 0.17 | 0.16 | 0.18 | Confirmed | VERIFIED BOL and flight change; EOL DERIVED | [AZ], [TP13] Table 12 |
| AZ-93 | e | 0.91 | eN 0.91 +/- 0.02 (flight coupons 0.91 to 0.93); eH about 0.87 | 0.87 (no change in flight) | range 0.85 to 0.89 | Change to 0.87 (0.91 is a normal value) | eN VERIFIED; eH DERIVED with ASSUMED eH/eN = 0.955 | [AZ], [TP13] Table 12, [RB] p.99, [HEN] p.8 |
| Ag-FEP 10 mil | a | 0.10 | spec max 0.10; typical 0.08 to 0.09 | 0.09 | 0.11 | Confirmed as a conservative EOL value (expected 0.09) | VERIFIED | [RB] p.67, [HEN] p.16, [TP13] Table 22 |
| Ag-FEP 10 mil | e | 0.85 | eN 0.85 (flight coupons) to 0.88 (Henninger); eH about 0.81 | 0.81 (no change in flight) | range 0.80 to 0.83 | Change to 0.81 (0.85 is a normal value) | eN VERIFIED; eH DERIVED with VERIFIED ratio 0.945 | [TP13], [HEN], [G74] |
| Ag-FEP 10 mil | min_temp_c | -40 | 3M service rating -40 C; Sheldahl tape rating continuous -60 C, intermittent -185 C; "zero peel" at about -45 C | - | - | Keep -40 C as a flag, but it is a manufacturer service rating, not a tested failure point (section 4) | VERIFIED | [3M], [RB] p.67 |
| Ag-FEP 5 mil | a | 0.09 | spec max 0.09; typical 0.075 to 0.085 | 0.08 | 0.10 | Confirmed as a conservative EOL value (expected 0.08) | VERIFIED | [RB] p.67, [HEN] p.16, [G74], [TP13] Table 22 |
| Ag-FEP 5 mil | e | 0.78 | eN 0.78 to 0.81; eH 0.76 (calorimetric) | 0.76 (no change in flight) | range 0.75 to 0.77 | Change to 0.76 | VERIFIED (eH measured) | [G74], [RB] p.67, [TP13] |
| Ag-FEP 5 mil | min_temp_c | -40 (tag ASSUMED) | Same adhesive rating as 10 mil: Sheldahl states the temperature rating is "independent of film thickness" | - | - | Confirmed; change tag ASSUMED to VERIFIED | VERIFIED | [RB] p.67 |

Thicknesses: 5 mil = 127 um and 10 mil = 254 um are standard Sheldahl items (G401900 / item
146411 and G409100 / item 146534) and the MISSE rows are labeled 0.0127 cm (5 mil) and
0.0254 cm (10 mil). The values in study.json belong to those thicknesses (VERIFIED [RB] p.67-68,
[TP13] Table 22).

## 2. Sources opened in this check

| Key | Document | How read | What was used |
|---|---|---|---|
| [AZ] | AZ Technology, AZ-93 product page, aztechnology.com/product/1/az-93; product list aztechnology.com/products-cat/1/paints-coatings | HTML | a, e, thickness, cure, specularity, resistivity, exposure claims |
| [AZS] | AZ Technology, "Summary table for application of inorganic coatings/paints versus various substrate materials", 3/28/06, aztechnology.com/uploadimage/materials-substrate.pdf | PDF rendered | surface preparation and primer |
| [TP13] | Finckenor, Golden, Kravchenko, NASA/TP-2013-217498, NTRS 20140003183 | PDF, text extracted by position | Section 1 (instruments), section 3 (contamination), section 5.1, Tables 11, 12, 22, 23 |
| [RB] | Sheldahl, The Red Book, Rev E, 24 Jan 2020, copy at jbc-tech.com/media/y2zpfrx0/sheldahl-red-book.pdf | PDF, text extracted; p.67 table rendered as an image to read the column headers | p.8-11, 65, 67-74, 95-99 |
| [HEN] | Henninger, NASA RP-1121, 1984, NTRS 19840015630 | Scanned pages rendered as images and read | p.8 (White Coatings), p.16 (Films and Tapes), measurement section |
| [G74] | "Evaluation of commercially supplied silver coated Teflon for spacecraft temperature control usage", GSFC, 1974, NTRS 19740009173 | NTRS full-text layer | eN to eH conversion, calorimetric eH, thermal cycling with 3M 467 acrylic |
| [CR81] | "Evaluation of non-specular reflecting silvered Teflon and filled adhesives", NASA CR-165657, 1981, NTRS 19810023654 | NTRS full-text layer (OCR; quotes below are reconstructed from broken OCR word order) | specularity 90 % vs 15 %; Y-966 tape cryogenic test |
| [3M] | 3M Technical Data Sheet, Adhesive Transfer Tape 966, revision Sept 2024 (copy at mm.digikey.com) | PDF text | temperature ratings |
| [PG] | External Payloads Proposer's Guide to the ISS, GSFC 420-01-09, 2015, explorers.larc.nasa.gov/HPSMEX/SMEX/pdf_files/ISS-External-Payload-Proposers-Guide.pdf | PDF text | specular reflectivity requirement, contamination forecast |
| [PCE] | de Groh, Banks, NASA/TM-20240000755/REV1 (2025), MISSE 9-15 PCE 1-4 exposure | NTRS full text | MISSE-FF location, AO fluence, Si contamination, FEP embrittlement |
| [EY] | Banks, Backus, de Groh, NASA/TM-2008-215490, NTRS 20090011780 | NTRS full text | FEP erosion yield |
| [TIL] | Tillman et al., "Space Flight Materials in the Jovian Environment", NASA CCMPP 2017 (ccmpp.gsfc.nasa.gov) | PDF slides | 966 peel after radiation; no cold-only result shown |

Not opened: Gilmore, Spacecraft Thermal Control Handbook, Appendix A (globalspec returned
HTTP 403); SSP 57003 itself (only quoted through [PG]); Kauder TP-2005-212792 (downloaded, but its
text layer did not extract; the notes and review read it, and nothing below depends on it);
Finckenor, Pippin, Frey NTRS 20080031037 (thin AZ-93 on flexible substrates); the Liu et al. 2017
Aerospace slides on silver Teflon contamination (read by the facility-boundary review, not by
this check); the THEMIS adhesive problem report (server refused the connection).

## 3. Per coating

### 3.1 Status of the existing claims

| Claim in notes / INPUTS / study.json | Earlier tag | This check |
|---|---|---|
| AZ-93 0.15 +/- 0.02, 0.91 +/- 0.02 at >= 5 mil | VERIFIED [S6] | Re-read [AZ]: same digits. Emittance type not stated |
| MISSE AZ93 delta a -0.01 to +0.01, e unchanged | VERIFIED [S5] | Re-read [TP13] Table 12: same |
| AZ-93 contaminated 0.23 | VERIFIED, corrected to Mir case by review | Re-read [TP13] p.17: Mir POSA, 5000 A, 571 ESH. Review correct |
| All Sheldahl silver FEP digits | VERIFIED in notes; UNRESOLVED in review (PDF not readable) | Now VERIFIED: text extracts with PyMuPDF; p.67 table read as an image |
| Henninger silver Teflon 0.08/0.81 (5 mil), 0.09/0.88 (10 mil) | VERIFIED in notes; "ASSUMED from memory" in review | Now VERIFIED from the scan, p.16, header "eN" |
| Silver Teflon MISSE 0.07 to 0.09 -> 0.08 to 0.10, e 0.85 | VERIFIED [S5] | Re-read [TP13] Table 22: same |
| 966 adhesive "-40 C" | SNIPPET in review | Now VERIFIED [3M] |
| "Zero peel strength ... about -45 C" | VERIFIED in notes, UNRESOLVED in review | Now VERIFIED [RB] p.67 footnote A |
| 10 percent specular reflectivity limit | VERIFIED via [PG] | Re-read [PG] sec. 3.1.3: same wording |
| Emittance values are normal, not hemispherical | UNRESOLVED | Resolved: [HEN] and [TP13] values are normal (sections 3.2 to 3.4) |

### 3.2 AZ-93

What the sources say:

- [AZ]: a = 0.15 +/- 0.02 "at >= 5.0 mils thickness"; e = 0.91 +/- 0.02, type not stated;
  nominal dry thickness 5.0 +/- 1.5 mil over 85 % of the area; full cure 7 days; adhesion
  ASTM D3359 not less than 3A; "Nonspecular white"; surface resistivity N/A; AO 5.6e22 O/cm^2
  with under 4 % change in a and under 1 % in e; LDEF precursor 0.01 change in a after 5.8 years.
- [TP13] section 1: a by AZ Technology LPSR-300; e by AZ Technology TEMP 2000A; changes of
  +/-0.01 not statistically significant. [RB] p.99 states that the TEMP 2000A gives "a
  calculated normal emittance value". So [TP13] emittances are normal.
- [TP13] Table 12, AZ93 on 6061 (pre-flight -> post-flight, a / e):
  MISSE-1 ram 0.16 -> 0.15 / 0.93 -> 0.91 (9e21 O/cm^2, 7000 ESH);
  MISSE-2 ram 0.15 -> 0.15 / 0.92 -> 0.92; MISSE-3 ram 0.15 -> 0.15; MISSE-3 wake 0.15 -> 0.16
  (790 ESH, about 6 months of sun); MISSE-4 ram 0.15 -> 0.15; MISSE-6B ram and wake 0.17 -> 0.17;
  MISSE-7B ram and wake (ELC-2) 0.16 -> 0.16; e 0.91 throughout. AZ93 on Kapton (thin coat)
  0.21 -> 0.22. Z-93P (Table 11): 0.14 -> 0.13 to 0.15, e 0.91 -> 0.90 to 0.91.
- [HEN] p.8 "Zerlauts Z-93 White Paint": a 0.17, eN 0.92 (old PS7 binder Z-93, not AZ-93).
- [TP13] p.17: Z-93P on Mir POSA rose 0.15 -> 0.23 with 5000 A of contamination and 571 ESH;
  [TP13] section 3: ISS MISSE samples "fairly clean, on the order of 500 A of silicate or less",
  "not enough to impact radiator performance".

Disagreements: none of substance for a. BOL scatter between production lots is 0.15 to 0.17,
which is the vendor tolerance band. Emittance: the vendor gives no type; the flight data are
normal emittance.

Reasoning: 6-month change is zero to +0.01 in every ISS row, including the 790 ESH wake row
that matches 6 months of sun. Expected EOL = 0.15 + 0.01 = 0.16. Upper = top of BOL band
0.17 + 0.01 = 0.18; that also covers the [PG] design-to contamination (section 3.5). 0.23 is a
stress case that needs a local silicone source. For eH: a high-emittance dielectric has eH below
eN. [G74] uses eH/eN = 0.945 at eN = 0.805 (Jakob factors); for eN near 0.91 the ratio is about
0.95 to 0.96 (ASSUMED, textbook trend). eH = 0.91 x 0.955 = 0.87 (DERIVED). The vendor and
flight values give no information on eH directly; a calorimetric eH from AZ Technology would
close this.

### 3.3 Silvered FEP tape, 10 mil

What the sources say:

- [RB] p.67 (tape with 3M 966), table header read from the image: "a <=", "eN >=", "eH >=".
  Rows: 0.5 mil <=0.09 / >=0.40 / >=0.40; 1 mil <=0.09 / >=0.47 / >=0.48; 2 mil <=0.09 / >=0.60 /
  >=0.60; 5 mil <=0.09 / >=0.75 / >=0.75; 10 mil <=0.10 / >=0.80 / >=0.85. These are
  acceptance limits, not typical values. [RB] p.97: "Optical properties ... of tapes are measured
  prior to combining with adhesive." [RB] p.9 Table 3 "typical emittance" of FEP film: 5 mil
  0.79, 10 mil 0.86 (type not stated). [RB] p.98: eH is from a Lion emissometer, "a good
  approximation of total hemispherical emittance".
- [HEN] p.16, Teflon with silver backing, a / eN: 2 mil 0.08 / 0.68; 5 mil 0.08 / 0.81;
  10 mil 0.09 / 0.88. [HEN] states eN is from a Gier-Dunkle DB-100 and is converted to eH with
  Jakob factors.
- [TP13] Table 22, 10 mil (a pre -> post / e pre -> post): MISSE-2 ram 0.08 -> 0.08 / 0.85 ->
  0.85 (7.6e21, 6000 ESH, about 4 years); MISSE-6 ram with 966 adhesive 0.07 -> 0.09 / 0.85 ->
  0.85 (2600 ESH); MISSE-7B ram 0.09 -> 0.10 / 0.85 -> 0.85; MISSE-7B wake 0.09 -> 0.09; MISSE-7B
  ram with 966 0.08 -> 0.09 / 0.85 -> 0.86; MISSE-7B wake with 966 0.08 -> 0.09 / 0.85 -> 0.86.
  [TP13] text: "The usual thickness of the Teflon layer is 0.0254 cm (10 mil)" on ISS.

Disagreements:

- eN 0.85 (TEMP 2000A, flight coupons) versus 0.88 (Henninger DB-100). Instrument and lot
  difference; both are normal values.
- [RB] gives eH >= 0.85 above eN >= 0.80 for 10 mil. For a dielectric second-surface mirror eH
  is below eN ([G74]: 0.76 versus 0.805 at 5 mil), and the ITO versions of the same tape list
  0.85 / 0.85. The 10 mil row is therefore either a misprint or a pair of independent minimums;
  it cannot be read as "eH = 0.85". Do not use it as the hemispherical value. Ask Sheldahl.

Reasoning: BOL a 0.08 to 0.09 (flight coupon pre-flight values and Henninger), never above the
0.10 limit. Change in 1.45 to 1.49 years at ISS is 0 to +0.02, +0.01 typical, so 6 months gives
0.09 expected. Upper: 0.10 (spec limit) + 0.01 = 0.11. The study.json value 0.10 sits between
expected and upper; keep it for the hot case. eH: 0.85 to 0.88 x 0.945 = 0.80 to 0.83; use 0.81
(DERIVED). The ratio 0.945 is VERIFIED for 5 mil silver FEP in [G74]; using it at 10 mil is a
small extrapolation (ASSUMED). Emittance did not change in flight (0.85 -> 0.85 to 0.86).

Atomic oxygen erosion of FEP:

- Erosion yield 2.00e-25 cm^3/atom, MISSE 2 PEACE, fluence 8.43e21 O/cm^2 (VERIFIED [EY]).
- 6-month ram fluence: MISSE-FF missions (2018 to 2020, solar minimum) measured 3.3e20 to
  4.5e20 O/cm^2 per year of exposure; MISSE 2 to 8 gave 1.4e21 to 2.8e21 per year; the model
  in [PCE] Fig. 55 gives 6.97e20 (solar minimum) to 3.27e21 (solar maximum) per year
  (VERIFIED [PCE] Tables 20, 21 and text).
- Depth per 6 months in full ram = 2.0e-25 x (0.17e21 to 1.6e21) = 0.3 to 3.3 um (DERIVED).
  FEP yield is known to rise when solar exposure is large relative to AO (ASSUMED; HST
  experience); a factor 3 margin gives at most about 10 um. That is 4 % of 254 um.
- Effect on emittance: [RB] Table 3 gives 0.79 at 127 um and 0.86 at 254 um, about 0.0006 per
  um in this range (DERIVED). 10 um lowers e by under 0.01. Negligible for 6 months.
- In +XVV the kickplates see only grazing AO (INPUTS 3.1). The erosion question matters only
  for a face that sees ram.

Cracking and embrittlement: [PCE] p.6 reports through-thickness cracking of 5 mil Al-FEP on HST
after 6.8 years and brittle fracture after 19 years, and greater embrittlement of MISSE-7 Al-FEP
on zenith (4300 ESH) than wake (2000 ESH) (VERIFIED). No MISSE silver FEP row in [TP13] Table 22
reports cracking after 1 to 4 years. For 6 months, cracking is not expected (ASSUMED); a
bonded tape is also not loaded like a free MLI layer.

Silver and Inconel backing: [RB] p.65/67: silver 1500 A with a 275 A Inconel overcoat "to
prevent the silver from oxidizing". [G74]: heating Ag-FEP above about 125 C crazes the silver;
sharp bending, stretching or pulling the film from an adhesive fractures the silver in the same
way; this "can increase a by about 0.03" and reduces specularity (VERIFIED). The payload stays
far below 125 C. Cut edges and creases are the practical risk (section 6). AO attack on silver
at cut edges is a known mechanism but was not found in an opened source (ASSUMED, small area).

### 3.4 Silvered FEP tape, 5 mil

What the sources say:

- [RB] p.67: a <= 0.09, eN >= 0.75, eH >= 0.75.
- [HEN] p.16: 0.08 / eN 0.81.
- [G74]: commercial (Sheldahl, then "G. T. Schjeldahl") 5 mil Ag-FEP, average a = 0.085, as low
  as 0.075; DB-100 eN typical 0.805; "a value of e = 0.76 is obtained from e/eN = 0.945. This is in
  good agreement with calorimetric measurements performed on 125 um (5 mils) thick Ag/teflon
  which yield an e = 0.76 at 300 K" (VERIFIED, NTRS text layer).
- [TP13] Table 22, 5 mil: MISSE-2 ram 0.08 -> 0.07 / 0.78 -> 0.77 (about 4 years); MISSE-2 wake
  0.08 -> 0.07 / 0.78 -> 0.79; MISSE-5 nadir 0.08 -> 0.07 / 0.78 -> 0.78 (525 ESH).

Reasoning: BOL 0.08 (0.075 to 0.085). Flight shows no rise; the post-flight values are 0.07.
Expected 6 months = 0.08 (or 0.07). Upper = 0.09 limit + 0.01 contamination margin = 0.10. The
study.json 0.09 is conservative for the hot case. eH = 0.76 is a measured calorimetric value at
300 K; 0.78 is a normal value from the TEMP 2000A. Use 0.76.

## 4. Adhesive and low temperature

Adhesive supplied: Sheldahl's standard second-surface silver FEP tape uses 3M 966 acrylic
pressure-sensitive adhesive, nominally 2.3 mil, "can be used over a moderate temperature range"
([RB] p.67). The MISSE-6 and MISSE-7B 10 mil coupons carried 966 ([TP13] Table 22).

Ratings, word for word where it matters (all VERIFIED):

| Source | Statement | Nature |
|---|---|---|
| [3M] p.3 | "Low Temperature Service: -40 F (-40 C). Parts should be tested for low temperature shock service." | Adhesive maker's service rating |
| [3M] p.3 | Bond strength generally increases after four cycles of 4 h at 70 C, 4 h at -29 C, 16 h room temperature | Only cold test data in the sheet; -29 C |
| [3M] p.4 | Application below 10 C not recommended; "once properly applied, low temperature holding is satisfactory" | Application guidance |
| [RB] p.67, tape with 966 | Continuous -60 C to 120 C; intermittent -185 C to 230 C; footnote "Zero peel strength of acrylic pressure sensitive adhesive is at about -45 C (-50 F)"; parameters "independent of film thickness" | Tape maker's rating plus a property statement |
| [RB] p.71, 73, ITO tapes with 966 or 9703 | Continuous -60 C to 65 C; intermittent -75 C to 65 C; same -45 C footnote | Narrower rating for the ITO tapes |
| [RB] p.96 | "once properly applied, low temperature holding is generally satisfactory" | Guidance |

So the -40 C figure is a manufacturer service rating from 3M, not a tested failure point.
The -45 C "zero peel" is a property statement: the adhesive no longer resists peel, which is
consistent with it becoming glassy. Sheldahl nevertheless rates the same tape for continuous use
to -60 C and intermittent use to -185 C. The study.json note "adhesive rated to about -40 C" is
correct as a 3M rating; the Sheldahl rating of the assembled tape is wider.

Test evidence below -40 C (VERIFIED unless marked):

- [CR81] (NASA CR-165657, 1981): specular 5 mil silver Teflon tape with 3M Y-966 acrylic
  adhesive (Sheldahl G401900, which is the 5 mil standard item in [RB] p.68) was bonded to
  aluminum, by hand and by autoclave. In the liquid-nitrogen cryogenic adhesion test (three
  immersions required by the Vought specification) the panel "failed ... by delamination of the
  tape from the aluminum panel during the first immersion in the liquid nitrogen"; the report
  attributes this to the thermal contraction difference between the Teflon film and the
  aluminum. The silicone-adhesive tapes passed. This is a -196 C thermal-shock test, much more
  severe than a slow soak, but it is a documented failure of the 966 tape on aluminum.
- [G74] (GSFC 1974): 5 mil Ag-FEP tape with factory-applied 3M 467 acrylic adhesive (a
  different 3M acrylic, not 966) on aluminum, in vacuum, slow cycles to -136 C, -95 C and
  -120 C. The two 467 samples stayed bonded; one showed slight lift over under 2 % of its area
  along one edge, at +70 C during cool-down. Samples on other adhesives lifted at corners
  (one at -112 C, one at -20 C).
- [TIL] (APL 2017): 966 cycled 10 times to -230 C in vacuum, but the slide shown gives peel
  results only for radiation exposure (peel fell to 10 to 20 % of control after 40 to 100 Mrad).
  No cold-only result is shown. Not usable here.
- No source opened gives the glass transition of 966 or a peel value between -45 C and -100 C.

Reading: the tape is outside the 3M service rating and below the stated zero-peel point
whenever it is colder than about -45 C, but inside the Sheldahl continuous rating down to -60 C
and the intermittent rating below that. The documented failure mode is edge peel driven by the
FEP-to-aluminum contraction mismatch under fast cooling. For a slow 2-week soak at -60 to
-100 C there is no documented failure and no documented pass for 966 specifically (the 1974
pass is for 467). A coupon test is needed (section 7). A 10 mil film carries about twice the
membrane force of a 5 mil film for the same strain, so the edge peel load is higher for 10 mil
(ASSUMED, elementary mechanics). The model's -40 C flag should stay, with the text changed to
"3M service rating -40 C; Sheldahl continuous -60 C; untested for this use below -45 C".

## 5. Specularity and the ISS reflectivity requirement

- Requirement wording (VERIFIED [PG] sec. 3.1.3): "Payload Surface Specular Reflectivity:
  External payload surfaces with a view to any ISS or other external payload surface shall have
  a specular reflectivity of 10% or less (SSP 57003, Revision H, Section 3.4.3)." The source
  is the generic attached-payload IRD quoted through a 2015 proposer's guide. No waveband, size
  threshold or exemption is stated in [PG]. SSP 57003 itself was not opened. Whether Aegis
  flows it down to a sub-payload on its carrier is OPEN.
- Silver FEP (VERIFIED [CR81]): for the Shuttle Orbiter radiators, embossed (non-specular)
  silver Teflon "may change the specularity of the radiator surface from 90% to 15%". With a
  total solar reflectance of about 0.9 (1 - a), smooth tape has a specular reflectance of about
  0.8 and embossed tape about 0.14 (DERIVED). Both exceed 10 %. [RB] p.68 offers embossing "to
  provide a more diffuse reflection pattern" but gives no number. Crazed or abraded silver is
  more diffuse but has higher a ([G74] +0.03).
- AZ-93: "Nonspecular white" (VERIFIED [AZ]). No number for the specular fraction. AZ-93
  meets the intent of the requirement; silver FEP, smooth or embossed, does not meet it as
  written.
- Effect of modelling silver FEP as diffuse (ASSUMED, qualitative reasoning): the absorbed solar
  and emitted heat of the taped face itself are the same either way (a and eH are hemispherical
  properties). The difference is where the reflected sunlight and reflected infrared go. On the
  outer faces of a convex box, reflected energy leaves to space either way, so the payload's own
  temperatures change little. The difference matters where the taped face sees other surfaces:
  the lens hood or cavity, the carrier, neighbour payloads and ISS structure. A specular face
  puts reflected sunlight into a narrow beam (glint, local hot spot on whatever it hits); a
  diffuse model spreads it thinly. The diffuse model therefore under-predicts peak heating on
  the surfaces in the beam path and over-predicts low-level heating elsewhere. For the
  payload's own node temperatures the error is small; for optics glint and the IRD requirement
  it is the deciding issue.

## 6. Practical points for small plates and edges

| Item | AZ-93 | Silver FEP tape |
|---|---|---|
| Application | Sprayed; bare aluminum needs surface abrasion, no MLP-300 primer; Alodine or Iridite "must be completely removed"; sulfuric-anodized aluminum needs neither (VERIFIED [AZS]) | Hand applied; clean with IPA/water or heptane; apply at 21 to 39 C, not below 10 C; 50 % bond in 20 min, 90 % in 24 h, 100 % in 72 h (VERIFIED [RB] p.96) |
| Thickness for quoted a | 5.0 +/- 1.5 mil (127 +/- 38 um); a is quoted only at >= 5 mil (VERIFIED [AZ]). Thin coat on Kapton flew at 0.21 to 0.22 ([TP13] Table 12) | Fixed by film: 5 mil 333 g/m^2, 10 mil 606 g/m^2 tape (VERIFIED [RB] p.67) |
| Cure | 7 days (VERIFIED [AZ]) | 72 h to full bond |
| Edges, bends | Brittle ceramic; adhesion >= 3A; edge break advisable (ASSUMED) | No bend radius in [RB] (searched; none found). Sharp bends fracture the silver and raise a by about 0.03 ([G74]). Do not wrap around sharp edges; stop the tape short of edges or use a radius (ASSUMED). 10 mil is stiffer and peels more at edges (ASSUMED) |
| Widths | n/a | 1, 2, 3, 4 in standard; custom widths; 33 m rolls (VERIFIED [RB]). A 0.150 m plate needs two strips or a custom width; the seam is uncoated |
| Electrostatic discharge | No resistivity (N/A). Dissipative alternative AZ-2100-IECW: a 0.15 +/- 0.02, e 0.90 +/- 0.02, 1e8 to 1e9 ohm/sq (VERIFIED [AZ] list) | Silver layer not measured for resistivity ([RB] p.97). ITO versions: a <= 0.14 (5 mil), <= 0.15 (10 mil), eN/eH >= 0.75 (5 mil), >= 0.85 (10 mil); ITO 2 to 10 kohm/sq; tape rated only to -75 C intermittent; ITO "require extreme care when handled" (VERIFIED [RB] p.11, 71, 73, 95). ITO adds about 0.05 to a |
| Handling | Porous; contamination is the main risk ([TP13]); vendor handling and cleaning instructions not found (OPEN) | Vacuum-deposited coatings "fragile"; gloves; new blade per cut; shelf life 12 months, retest after 1 year (VERIFIED [RB] p.68, 95) |
| AO, UV | No change in MISSE 1 to 4 years | No a or e change beyond +0.02 in MISSE; erosion small (section 3.3) |

If ESD dissipation is required on this payload (OPEN, owner question), the silver FEP option
becomes the ITO tape with a near 0.14 to 0.15 BOL, which removes its absorptance advantage over
AZ-93 or AZ-2100-IECW.

## 7. Recommended single values for the model

Hot case and nominal runs (end of life, about 6 months; hemispherical emittance):

| Coating | a | eH | Change from study.json |
|---|---|---|---|
| AZ-93 | 0.16 (upper 0.18) | 0.87 | e 0.91 -> 0.87 |
| Silver FEP 10 mil | 0.10 (expected 0.09, upper 0.11) | 0.81 | e 0.85 -> 0.81 |
| Silver FEP 5 mil | 0.09 (expected 0.08, upper 0.10) | 0.76 | e 0.78 -> 0.76; min_temp tag ASSUMED -> VERIFIED |

Cold case: the coldest unpowered equilibrium comes with the lowest a/e, and a does not rise in
6 months enough to matter, so the cold case should use beginning-of-life a:

| Coating | Cold-case a | Cold-case eH | Note |
|---|---|---|---|
| AZ-93 | 0.15 (tolerance floor 0.13) | 0.87 | |
| Silver FEP 10 mil | 0.08 (floor 0.07) | 0.81 | |
| Silver FEP 5 mil | 0.07 to 0.08 | 0.76 | flight post values were 0.07 |

Size of the difference (DERIVED, scoping): unpowered equilibrium follows
sigma T^4 = (a/eH) q_solar + q_IR, so dT/T = 0.25 x f x d(a/e)/(a/e), where f is the solar share
of absorbed heat. With f about 0.6 and T about 190 K:

- AZ-93, 0.16 -> 0.15: a/e -6 %, about -2 K.
- 10 mil, 0.10 -> 0.08: a/e -20 %, about -6 K.
- 5 mil, 0.09 -> 0.07: a/e -22 %, about -6 K.
- Using eH instead of eN raises a/e by 2.6 to 4.7 %, about +0.7 to +1.4 K in the cold case, and
  lowers radiator rejection by 2.6 to 4.7 % in the hot case.
- With no direct sun (f = 0) the a value has no effect and only the face layout matters.

Emittance at low temperature: one search snippet (SAE 941517, not opened) reports that total
hemispherical emittance of flexible optical solar reflectors rises with temperature from 223 K
to 348 K. If that holds for silver FEP, eH at -60 to -100 C is below the 300 K value. Then the
real unpowered equilibrium is slightly warmer than the 300 K values predict, so the 300 K values
are conservative for the cold case. Not used; listed as open.

## 8. Not verified, and the cheapest way to close each item

| Item | Why open | Cheapest closure |
|---|---|---|
| eH of AZ-93 | Vendor and flight values are normal or untyped; 0.87 uses a textbook ratio | E-mail AZ Technology for calorimetric eH at 300 K; or one coupon measured by eH-capable lab |
| eH of 10 mil silver FEP; Sheldahl eN >= 0.80 / eH >= 0.85 row | Row is physically inconsistent; 0.81 uses the 5 mil ratio | E-mail Sheldahl (tftech@sheldahl.com, the address printed on [RB]) asking for typical eN and eH of item 146534 and whether p.67 is a misprint |
| 966 adhesive below -45 C for a 2-week slow soak | No test found; one LN2 shock failure ([CR81]) | Coupon test: tape on 6061 coupons with the real edge and fastener geometry, vacuum or dry N2, slow ramp to -110 C, hold 24 h or more, 5+ cycles, then visual and peel. A few days of chamber time |
| Glass transition of 966 | Not in [3M] | Ask 3M technical service |
| Gilmore Appendix A values | Site refused | Library copy; not needed to settle any value here |
| Flow-down of the 10 % specular limit | Program question | Ask Aegis in writing |
| ESD requirement for this payload | Program question | Ask Aegis; it decides between plain AZ-93, AZ-2100-IECW and ITO tape |
| ELC-3 specific contamination | [PG] forecasts are for envelope faces; design-to 130 A/yr (VERIFIED), some ELC-3 faces above that at -40 C receiver temperature (read by the facility-boundary notes; table layout did not extract cleanly here); MISSE-FF analog flew on ELC-2 site 3 ([PCE]) | Ask Aegis for the current forecast map for the assigned site; otherwise keep the 0.18 / 0.11 / 0.10 upper values |
| AZ-93 handling, cleaning and touch-up | Not on vendor pages | Ask AZ Technology for the application and handling specification |
| Silver FEP bend radius | Not in [RB] | Ask Sheldahl; or a bend coupon inspected under 10x |
| Low-temperature eH of silver FEP | SNIPPET only | Open SAE 941517 or ask Sheldahl |
