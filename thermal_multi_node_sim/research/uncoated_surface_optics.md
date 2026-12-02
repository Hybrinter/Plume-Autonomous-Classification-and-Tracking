# Uncoated component surfaces -- solar absorptance and infrared emittance

Research note for the payload owner. Scope: the exterior surfaces that keep their
as-delivered finish (lens front elements, the two camera bodies, the Jetson). The lens barrels
are out of scope (they will be coated). Copper straps and the motor are handled elsewhere.

Tags follow `INPUTS.md` section 0: GIVEN, DERIVED, VERIFIED (source opened), SNIPPET
(search-result text only), ASSUMED. Notation: a = solar absorptance, eN = normal infrared
emittance, eH = total hemispherical infrared emittance near 300 K. The model needs eH.

## 1. Summary table (copy into `finishes`)

| Finish key (proposed) | Surface | Finish as found | a (rec.) | eH (rec.) | Range a / eH | Tag | Source |
|---|---|---|---|---|---|---|---|
| `lens_glass` (visible) | 100 mm f/2.8 Cr lens front element, about 0.036 to 0.045 m dia. | Optical glass, 425-675 nm BBAR coating, recessed in a M46 x 0.75 front thread | 0.90 (effective, see 2.1) | 0.84 | 0.80-0.95 / 0.78-0.88 | DERIVED (a), VERIFIED basis (e) | Edmund #15-521 spec sheet [C1]; glass eN 0.900, eH/eN 0.936 [L3]; OSR (silica) eN 0.80 [L1] |
| `lens_glass_swir` | 50 mm C-series SWIR lens front element, about 0.026 to 0.030 m dia. | Optical glass, 900-1700 nm BBAR coating, 2.04 mm behind the M30.5 x 0.5 filter thread | 0.85 (effective) | 0.84 | 0.75-0.95 / 0.78-0.88 | DERIVED (a), VERIFIED basis (e) | Edmund #23-224 spec sheet and drawing [C2]; [L3]; [L1] |
| `camera_body_vis` | JAI GOX-8901C-USB housing | Lime-green housing on top and sides, black front plate, rear plate and base (datasheet photos); material and process not stated | 0.65 | 0.81 | 0.45-0.90 / 0.76-0.86 | ASSUMED (finish type), VERIFIED basis (values) | JAI datasheet [C3]; green anodize 0.66 / eN 0.88, eH about 0.80 at 300 K [L1]; black anodize [L1] |
| `camera_body_swir` | Attollo Phoenix 5 core | Black housing plates with PCB edges visible on the sides (datasheet photo); rear is a connector board | 0.85 | 0.83 | 0.65-0.94 / 0.75-0.87 | ASSUMED (finish type), VERIFIED basis (values) | Attollo XM000049 [C4]; black anodize eN 0.82-0.89, eH about 0.83 at 300 K [L1] |
| `pcb_conformal` | Outward (port) face of the Jetson stack = underside of the P3768 carrier board | Populated PCB (solder mask colour not found), two M.2 Key-M sockets on this side, conformal coat not selected | 0.80 | 0.85 | 0.55-0.95 / 0.70-0.90 | ASSUMED | NVIDIA blog [C6]; glass and polymer eN 0.87-0.92 [L1], [L3]; FR4 e = 0.8 used in [L4] |

Notes on the table:
- Every eN in the literature used here is normal emittance (ASTM E408 emissometer) unless the
  source plots eH. The eH values above apply the insulator ratio eH/eN = 0.94 to 0.96 for eN
  0.82 to 0.90 (Kauder figure 1.1-5 [L1], VERIFIED) or the measured 0.936 for glass [L3].
- The old placeholders were lens 0.05 / 0.88, camera 0.70 / 0.855, PCB 0.70 / 0.855. The only
  change that matters thermally is the lens absorptance (section 2.1). The emittances move by
  0.01 to 0.04.

## 2. Per component

### 2.1 Visible lens -- Edmund Optics 100 mm f/2.8 Cr Series, stock #15-521

Sources actually opened:
- The US product page (edmundoptics.com/p/.../49691/) returned HTTP 403 to automated access.
- Opened instead: the same product on the India site,
  https://www.edmundoptics.in/p/100mm-f28-cr-series-fixed-focal-length-lens/49691/, and its
  spec sheet https://www.edmundoptics.in/Catalog/Specsheet/Specsheet/49691 (8 pages, including
  dimensional drawing 15521) [C1].

Found (VERIFIED [C1]):
- Stock #15-521. 7 elements (6 groups). Coating specification "425 - 675nm BBAR". Wavelength
  range VIS. Maximum sensor format 1". Fixed iris.
- Length 82.73 mm (drawing: 81.80 mm), outer diameter 50 mm, maximum rear protrusion 1.64 mm.
- Front thread M46 x 0.75 (female). Drawing: front diameter 50.00, next barrel step 42.00,
  rear body 37.88, C-mount 1"-32 UN-2A.
- Ruggedization "Stabilized"; "All individual lens elements are glued in place"; "stainless
  steel locking C-Mount clamp".
- Photos: black barrel with bare metallic (stainless) clamp ring.

Not found: weight, operating and storage temperature, front element diameter, glass types,
barrel material and finish. The spec sheet has no weight field.

Front element size (DERIVED): entrance pupil diameter = 100 mm / 2.8 = 35.7 mm. The front
element sits inside the M46 female thread, so its diameter is between about 36 mm and 45 mm.
The model's 0.040 m disc is reasonable.

Reasoning from finish to values:
- Infrared emittance. Oxide optical glass is opaque beyond about 5 um, so the front glass
  surface is the radiating surface. Measured room-temperature glass: eN = 0.900 and
  eH/eN = 0.936 for float and borosilicate glass (Lohrengel et al. 1996 abstract [L3],
  VERIFIED), so eH = 0.84 (DERIVED). Fused-silica OSR front: eN = 0.80 [L1]. A sub-micron AR
  stack changes the 8 to 12 um emittance very little (ASSUMED; no source opened). Recommended
  eH = 0.84, range 0.78 to 0.88. The old 0.88 is a normal value, not hemispherical.
- Solar absorptance. The glass itself absorbs only a few percent of sunlight. But the lens is a
  closed black tube with a camera behind it: sunlight or albedo that passes the front element
  is absorbed on internal barrel walls, element edges, spacers and (for in-field light) the
  sensor. Only the front-surface and internal reflections that leave through the aperture are
  lost (BBAR reflectance of about 0.5 to 2 percent per surface in band, more outside the band;
  ASSUMED). If the model treats the front as an opaque surface of the lens node, the correct
  effective absorptance is therefore close to 1 minus the retro-reflectance: about 0.90,
  range 0.80 to 0.95 (DERIVED). The 0.05 placeholder is correct only if the transmitted
  fraction is routed to another node explicitly; otherwise it drops about 85 percent of the
  absorbed solar and albedo load.
- Where the energy goes. Earth fills about 140 deg of view from 410 km; the lens field is
  9.07 deg diagonal [C1]. Most albedo enters at angles outside the field and lands on the lens
  interior, not the sensor. The in-field fraction is below 1 percent (DERIVED from the field
  angle), so assigning all of it to the lens node is adequate.
- Out-of-band light. The colour camera may have an IR-cut filter (not confirmed in [C3]). A
  dichroic filter reflects 700 to 1100 nm light back out through the lens. That lowers the
  effective absorptance toward the low end of the range (ASSUMED).

Sensitivity (DERIVED, scoping only): front area pi/4 x 0.040^2 = 1.26e-3 m^2. A nadir albedo
flux near 450 W/m^2 at the sub-solar point gives (0.90 - 0.05) x 1.26e-3 x 450 = 0.48 W peak,
about 0.15 W orbit average. Through the lens-to-camera conductance 0.03 / 0.15 / 0.5 W/K
(INPUTS 8A.3) that is about 16 / 3 / 1 K at peak, less on average. It matters for the hot
case with a low lens-to-camera conductance. It adds heat, so the low value (0.05) is the
conservative choice for the cold case only. A 0.04 change in emittance moves the lens heat
balance by about 0.015 W: negligible.

Six months in LEO: on-facility the lens faces nadir, so it gets little direct ram atomic
oxygen; off-facility it is behind the aluminum cover. Glass and oxide AR layers do not erode
in atomic oxygen. Molecular contamination on cold optics is the realistic change and raises
absorptance slightly (ASSUMED; no lens-specific flight source opened).

### 2.2 SWIR lens -- Edmund Optics 50 mm C Series Fixed Focal Length SWIR Lens, stock #23-224

Sources actually opened:
- The US product page returned HTTP 403.
- Opened instead: https://www.edmundoptics.com.tw/p/50mm-c-series-fixed-focal-length-swir-lens/52455/
  and its spec sheet https://www.edmundoptics.com.tw/Catalog/Specsheet/Specsheet/52455
  (9 pages, including drawing 23224 sheets 1 and 2) [C2].

Found (VERIFIED [C2]):
- Stock #23-224, family "C SWIR Series". 6 elements (4 groups). Coating "900 - 1700nm BBAR".
  Wavelength range 900 to 1700 nm. f/2 to f/22, variable iris. Maximum sensor format 2/3".
- Length 53.70 mm (drawing: 49.72 mm system length at infinity focus, 55.51 mm at 250 mm),
  outer diameter 35.8 mm, weight 107 g.
- Filter thread M30.5 x 0.50 (female); front bezel inner diameter 32.20 mm; front element
  2.04 mm behind the face (1.84 mm thread depth); 4.39 mm recessed at infinity focus.
- Storage temperature -20 to +60 C. "For questions regarding operating temperature please
  contact our support team" (no operating range given).
- Photo: black barrel with knurled rings and an orange rear ring at the C-mount end.

Not found: glass types, front element diameter, barrel finish.

Front element size (DERIVED): entrance pupil at f/2 = 25 mm; the element sits inside a
30.5 mm thread, so its diameter is about 26 to 30 mm. The model uses 0.025 m (radius
0.0125 m); 0.028 m is closer.

Differences from the visible lens:
- The BBAR is optimized for 900 to 1700 nm. In the visible band a SWIR AR stack typically
  reflects several percent per surface (the orange and violet reflections in the photo are
  consistent with that; ASSUMED). More sunlight is returned out of the aperture, so the
  effective absorptance is a little lower: recommended 0.85, range 0.75 to 0.95 (DERIVED).
- The glasses are chosen for SWIR transmission but are still oxide glasses that are opaque
  in the thermal infrared (ASSUMED; glass types not published). eH 0.84 as for the visible lens.
- Sensitivity (DERIVED): front area about 6.2e-4 m^2 (0.028 m), half that of the visible lens,
  so about 0.2 W peak change between a = 0.05 and 0.85.

### 2.3 Visible camera -- JAI GOX-8901C-USB

Sources actually opened:
- The B&H page returned HTTP 403.
- Opened instead: the JAI datasheet "GOX-8901-USB" dated December 15, 2020, copy at
  https://www.1stvision.com/cameras/JAI/dataman/Datasheet_GOX-8901-USB.pdf [C3], and the
  Edmund Optics Taiwan listing https://www.edmundoptics.com.tw/p/jai-go-x-8901c-usb-1-89mp-usb-color-camera/52918
  (Edmund stock #29-159) [C5].

Found (VERIFIED [C3] unless marked):
- Sensor 1" CMOS global shutter (IMX267), 4096 x 2160. C-mount.
- Dimensions (H x W x L) 29 mm x 29 mm x 51.5 mm; drawing: body 41.5 mm plus a 10 mm C-mount
  section.
- Weight 62 g ([C5] lists 65 g).
- Power: 6-pin, +10 to +25 V DC, 4.2 W typical at +12 V; USB 3.0, +5 V DC, 4.35 W typical at
  +5 V ([C5] lists 4.3 W).
- Operating temperature (ambient) -5 to +45 C; storage -25 to +60 C. Vibration 10 G, shock 80 G.
- Photos: lime-green housing on the top and sides; black front plate, black rear plate and
  black base. [C5] lists the housing as "Full".

Not found: housing material, whether the green is anodize or paint, whether the colour model
has an IR-cut filter.

Reasoning from finish to values:
- Green surfaces: GSFC measured green anodize a = 0.66, eN = 0.88 (Kauder table 4.4 [L1]) and
  eH about 0.80 at 300 K (Kauder figure 6.8 [L1]); yellow anodize 0.47 / 0.87 [L1]. The JAI
  shade is lighter and yellower than a typical green dye, so a may be 0.45 to 0.70 (ASSUMED).
- Black surfaces: black anodize a = 0.65 to 0.94, eN = 0.82 to 0.89 [L1] and eH about 0.83 at
  300 K (Kauder figure 6.7 [L1]).
- Area split (DERIVED from the drawing): the top face (29 x 41.5 mm) is under the gap pad and
  does not radiate. Exposed: two green sides (2 x 1204 mm^2), black base (1204 mm^2), black
  rear (841 mm^2). Area-weighted a = 0.69 with a = 0.60 green and 0.80 black; eH = 0.81.
  Recommended a = 0.65 (range 0.45 to 0.90), eH = 0.81 (range 0.76 to 0.86).
- Sensitivity: the camera sides face the cavity, not the Sun for most of the orbit, so a is a
  second-order input; eH controls radiation to the cavity.
- If the green is paint, not anodize, eN of colored paints is also 0.85 to 0.90 [L1 table 4.2],
  so eH barely changes (ASSUMED).

Six months in LEO: dyed anodize can fade under UV, which tends to move a toward the clear
anodize value; MISSE black anodize was stable over 4 years (coatings note [S5], VERIFIED there).
No flight data for green dye was opened (ASSUMED small change, inside the range).

### 2.4 SWIR camera -- Attollo Engineering Phoenix 5 series (VGA5 or HD5)

Source actually opened: the given datasheet
https://attolloengineering.com/wp-content/uploads/2025/03/XM000049-Phoenix-VGA-5-and-HD-5-Datasheet.pdf
(XM000049 R.2025.09.26) [C4].

Found (VERIFIED [C4]):
- InGaAs, 0.9 to 1.7 um, "uncooled imaging"; VGA5 640 x 512 or HD5 1280 x 1024, 5 um pitch.
- Size (L x W x H) 20.32 mm x 25.25 mm x 25.25 mm. Weight "32 g (core, no lens)".
- Lens mount C-mount (VGA5 also M16 x 0.75). Mounting 1-64 and 1/4"-20 adapter.
- Input 5 V +/-10 %. Power dissipation 1.6 W at 30 Hz, 1.8 W (VGA5) or 2.0 W (HD5) at 60 Hz.
- Parallel interface included; USB-C, MIPI and Camera Link "With personality board".
- Operating -40 to +71 C; storage -50 to +85 C.
- Photo and drawing: black housing plates with screws; the side view shows stacked board
  edges between the plates; the rear view is a board with a Hirose DF40 connector.

Not found: housing material and finish, window material, the power and size of the USB-C
personality board. No thermoelectric cooler is mentioned ("uncooled"), consistent with
INPUTS 5.2.

Reasoning from finish to values:
- Mostly black housing (black anodize basis [L1]) with some exposed PCB edge and a rear board
  (FR-4 and solder mask, eN about 0.85 to 0.9, ASSUMED from polymer data [L1]). Recommended
  a = 0.85 (range 0.65 to 0.94), eH = 0.83 (range 0.75 to 0.87).
- Solar-band differences: the InGaAs sensor and its window sit behind the C-mount and are
  covered by the lens, so they are not an exterior surface. The sensor responds to 0.9 to
  1.7 um only, which does not affect the thermal optics of the housing.

### 2.5 Computer -- NVIDIA Jetson Orin Nano Super Developer Kit

Sources actually opened:
- The given marketplace page (marketplace.nvidia.com) timed out twice.
- https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/
  : power "7W-25W"; no mechanical data [C7].
- https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/hardware_layout.html :
  module plus "reference carrier board"; M.2 Key-M 2280 (PCIe 3.0 x4), Key-M 2230 (x2),
  Key-E 2230 populated with the wireless module [C8].
- https://developer.nvidia.com/blog/develop-ai-powered-robots-smart-vision-systems-and-more-with-nvidia-jetson-orin-nano-developer-kit/
  : kit is "a Jetson Orin Nano 8 GB module and a reference carrier board", "a preassembled
  heatsink/fan"; "two M.2 Key-M NVMe sockets are provided on the underside of the carrier";
  size "100 mm x 79 mm x 21 mm (height includes feet, carrier board, module, and thermal
  solution)"; module power "7 W to 15 W" (original, pre-Super) [C6].
- https://www.sparkfun.com/nvidia-jetson-orin-nano-developer-kit.html : same 100 x 79 x 21 mm;
  no weight [C9].
- Jetson Orin Nano Series module data sheet DS-11105-001 v0.1 (preliminary, Sept 2022), copy at
  https://connecttech.com/ftp/pdf/nvidia_jetson_orin_datasheet.pdf [C10]: module 69.6 mm x
  45 mm, 260-pin SO-DIMM; Tj -25 to 90 C; modes 7 W / 15 W (8 GB); PCB thickness 1.20 mm;
  drawing shows the SoC ("GPU centroid") on the top side and only keep-outs and ground pads on
  the bottom side.

Not found: kit weight from NVIDIA, carrier solder mask colour, heatsink material and finish,
the thermal design guide (mouser and arrow copies timed out).

What is exposed (DERIVED from [C6], [C8], [C10]):
- In the kit the module plugs into the carrier SO-DIMM with its SoC side up, and the
  heatsink/fan sits on the SoC. With the heatsink and fan removed and the die pressed on the
  kickplate, the stack from the plate outward is: SoC die, module PCB, SO-DIMM gap, carrier
  board top side, carrier board underside. The outward (port) face is the UNDERSIDE OF THE
  CARRIER BOARD (100 x 79 mm), not the module. It carries the two M.2 Key-M sockets (and any
  NVMe SSD with its label), components, and the kit feet.
- Integration note: the carrier top side has tall connectors (USB, RJ45, DP, DC jack) around
  the module. Unless the kickplate has a pocket or the board is a custom carrier, those reach
  the plate before the die does. This needs a check against the CAD.
- If only the module is used on a custom carrier, the outward face is that carrier's underside
  instead; the same finish class applies.

Reasoning from finish to values:
- A populated PCB face is a mixture: solder mask and laminate (polymers, eN about 0.85 to 0.92:
  Kauder black plastics 0.87 to 0.92, E-glass fabric 0.91 [L1]), component bodies (epoxy
  moulding, high e), and bare metal (connector shells, shield cans, SSD heat-spreader labels,
  pads; e about 0.05 to 0.1). The OUFTI-1 thesis models FR4 PCBs at e = 0.8 [L4] (secondary
  value, cites another reference). Recommended eH = 0.85 with conformal coat, range 0.70 to
  0.90; the low end covers a large metal fraction.
- Conformal coat: a thick acrylic, urethane or silicone coat is itself a high-e polymer
  (acrylic lacquer eN 0.90 [L1 table 4.2]) and covers bright metal, so it raises the average.
  Thin parylene is partly transparent in the infrared: on aluminum, GSFC measured eH about
  0.33 to 0.35 at 300 K for 0.44 to 0.5 mil and 0.52 to 0.53 for 1.7 mil (Kauder figure 6.24
  [L1]). Over solder mask parylene does not lower e; over bright metal it only raises e to
  those values.
- Solar absorptance depends on the mask colour (not found). Dark green, blue or black masks
  are likely 0.75 to 0.95; components and labels vary. Recommended a = 0.80, range 0.55 to
  0.95 (ASSUMED). The port face is sunlit all orbit at positive beta (INPUTS 8A.2), so a is a
  first-order input for the Jetson in the hot case. Sweep it.

Six months in LEO: the port face is perpendicular to the velocity vector in +XVV, so it sees
only grazing atomic oxygen (ASSUMED; ram-facing fluence values are in the coatings note).
Organic conformal coats (acrylic, urethane, parylene) erode in atomic oxygen; silicones form a
silica skin and erode little ([S8] in the coatings note; not re-opened here). UV darkening of
organic coats raises a by a few hundredths (ASSUMED). Keep the a range above as the EOL band.

## 3. Datasheet cross-check against INPUTS.md (sections 3.2, 5.1, 5.2, 5.3)

| Item | Quantity | INPUTS.md | Datasheet (source) | Status |
|---|---|---|---|---|
| Visible lens | Mass | 0.260 kg | Not published for #15-521 [C1] | Not checkable |
| Visible lens | Size | (not stated) | 82.73 mm long, 50 mm dia. [C1] | Info |
| Visible lens | Front thread / front element | model disc 0.040 m | M46 x 0.75 female; pupil 35.7 mm (DERIVED) | Consistent |
| Visible lens | Temperature limits | -20 / -20 / 60 C | Not published for #15-521 [C1] | Not checkable; INPUTS says "datasheet value" |
| SWIR lens | Mass | 0.109 kg | 107 g [C2] | Agrees (2 g) |
| SWIR lens | Size | (not stated) | 53.70 mm long, 35.8 mm dia. [C2] | Info |
| SWIR lens | Filter thread / front element | model disc 0.025 m | M30.5 x 0.5; bezel 32.2 mm; pupil 25 mm (DERIVED) | FLAG (minor): front element likely 0.026 to 0.030 m |
| SWIR lens | Temperature limits | survival -20, hot operating 60 C | Storage -20 to +60 C; operating not given [C2] | Agrees for survival; FLAG: 60 C is a storage value, no operating limit is published |
| Visible camera | Mass | 0.065 kg | 62 g [C3]; 65 g [C5] | Agrees |
| Visible camera | Power | 5 W | 4.2 W typ. at 12 V, 4.35 W typ. at 5 V USB [C3] | FLAG (minor): 5 W is about 15 percent above typical; acceptable as a margin, but it is not the datasheet value |
| Visible camera | Temperature limits | -25 / -5 / 45 C | Storage -25 to +60, operating -5 to +45 C (ambient) [C3] | Agrees (limits are ambient, not case) |
| Visible camera | Size | gap pad 0.050 x 0.030 m on top face | 29 x 29 x 51.5 mm; top face of body 29 x 41.5 mm [C3] | FLAG: pad 30 mm wide is wider than the 29 mm body; 50 mm long exceeds the 41.5 mm body |
| SWIR camera | Mass | 0.035 kg | 32 g core, no lens [C4]; personality board extra | Agrees if 3 g is the USB-C board (not confirmed) |
| SWIR camera | Power | 5 W | 1.6 W at 30 Hz, 1.8 to 2.0 W at 60 Hz (core) [C4] | FLAG: INPUTS is 2.5 to 3 x the core value; the USB-C personality board power is not published |
| SWIR camera | Cold survival | -50 C | Storage -50 C [C4] | Agrees |
| SWIR camera | Minimum turn-on | -20 C | Operating -40 C [C4] | FLAG (conservative): datasheet allows -40 C |
| SWIR camera | Hot operating | 85 C | Operating max +71 C; storage max +85 C [C4] | FLAG: 85 C is the storage limit; the operating limit is 71 C |
| SWIR camera | Size | gap pad 0.025 x 0.030 m on top face | 20.32 (L) x 25.25 x 25.25 mm [C4] | FLAG: pad 30 mm exceeds the 20.32 mm length (25 mm fits the 25.25 mm width) |
| SWIR camera | Cooler | none as far as known | "uncooled imaging", no TEC listed [C4] | Agrees |
| Jetson | Mass | 0.400 kg | Not published by NVIDIA in the pages opened. Waveshare lists 0.768 and 0.89 kg (SNIPPET, likely boxed with PSU) | Not checkable |
| Jetson | Footprint blocked on the port plate | 0.100 x 0.090 m | Kit 100 x 79 x 21 mm incl. feet and thermal solution [C6], [C9]; module 69.6 x 45 mm [C10]; 103 x 90.5 x 34.77 mm at a retailer (SNIPPET) | Agrees in length; 0.090 m is 11 mm more than the 79 mm board (connector overhang possible) |
| Jetson | Power | 25 / about 10 / 5 to 7 W | "7W-25W" (Super) [C7]; 7 W / 15 W modes (original module) [C10] | Agrees with the Super kit |
| Jetson | Temperature limits | turn-on -20 C; 90 C at die | Tj -25 to 90 C [C10] (preliminary sheet) | Agrees on 90 C; -20 C turn-on is inside -25 C |
| Jetson | Cooled surface 80 C | about 80 C | Not found (thermal design guide not opened) | Not checkable |

## 4. Unknowns and the cheapest way to close each

| Unknown | Effect | Cheapest closure |
|---|---|---|
| Effective lens absorptance and how the model splits lens front, lens interior and sensor | Up to about 0.5 W peak into the visible lens | Model decision: keep the opaque-front simplification with a = 0.85 to 0.90 and sweep down to 0.05 for the cold case |
| Visible lens mass and temperature limits for #15-521 | Lens heat capacity; the -20 C limit attribution | Ask Edmund technical support (they invite operating-temperature questions on the SWIR sheet); weigh the lens on a scale |
| Front element diameters | Lens radiating and absorbing area | Measure with calipers (minutes) |
| JAI housing material and finish (anodize or paint), IR-cut filter | Camera a and eH within the stated range | Ask JAI; or measure with a portable emissometer and a handheld solar reflectometer |
| Phoenix USB-C personality board power, size and finish | SWIR camera power (1.6 vs 5 W) and mass | Ask Attollo; measure input current on the bench |
| Carrier board solder mask colour, metal fraction of the underside, SSD label | Jetson a (0.55 to 0.95) and eH (0.70 to 0.90) | Photograph the board; measure e and a on the actual board with a portable emissometer and reflectometer (for example a Devices and Services AE1 and SSR) before and after conformal coating |
| Conformal coat type and thickness | Jetson eH low end and EOL a | Select the coat; prefer a silicone or a thick acrylic/urethane over thin parylene if high e is wanted |
| Mechanical fit of the devkit carrier with the die on the plate | Whether the exposed face is the devkit carrier or a custom board | CAD check of connector heights against the kickplate |
| Kit and module mass | Jetson heat capacity | Weigh the hardware |
| Jetson cooled-surface limit (about 80 C) | Hot-case pass/fail | Obtain Jetson Orin NX / Orin Nano Thermal Design Guide TDG-11127-001 from NVIDIA download center |

## 5. Sources

Component sources (opened):
- [C1] Edmund Optics, 100mm f/2.8 Cr Series Fixed Focal Length Lens #15-521, product page and
  spec sheet (India site), read 30 Nov 2026.
- [C2] Edmund Optics, 50mm C Series Fixed Focal Length SWIR Lens #23-224, product page and spec
  sheet with drawing 23224 (Taiwan site), read 30 Nov 2026.
- [C3] JAI, GOX-8901-USB datasheet, 15 Dec 2020 (1stvision.com copy).
- [C4] Attollo Engineering, Phoenix 5 Series SWIR Camera Core datasheet XM000049 R.2025.09.26.
- [C5] Edmund Optics Taiwan, JAI Go-X GOX-8901C-USB listing (#29-159).
- [C6] NVIDIA developer blog, "Develop AI-Powered Robots, Smart Vision Systems, and More with
  NVIDIA Jetson Orin Nano Developer Kit".
- [C7] NVIDIA, Jetson Orin Nano Super Developer Kit product page.
- [C8] NVIDIA, Jetson Orin Nano Developer Kit User Guide, Hardware Layout.
- [C9] SparkFun, NVIDIA Jetson Orin Nano Developer Kit listing.
- [C10] NVIDIA, Jetson Orin Nano Series Data Sheet DS-11105-001 v0.1 (preliminary), connecttech
  copy.

Blocked or not opened: B&H (403), edmundoptics.com US pages (403), marketplace.nvidia.com
(timeout), Jetson Thermal Design Guide (timeout).

Literature (opened):
- [L1] L. Kauder, Spacecraft Thermal Control Coatings References, NASA/TP-2005-212792, GSFC,
  2005 (NTRS 20070014757). Used: figure 1.1-5 (eH/eN for insulators), table 4.1 (black
  coatings), 4.2 (white and colour coatings), 4.4 (anodized aluminum), 4.7 (solar cells and
  OSRs), figures 6.7 (black anodize eH vs T), 6.8 (green anodize eH vs T), 6.24 (parylene on
  aluminum eH vs T). Tables measured to ASTM E408-71 (normal emittance) and E903-82.
- [L3] J. Lohrengel, M. Rasper, F. Geotti-Bianchini, L. De Rio, "Angular emissivity at room
  temperature and spectral reflectance at near normal incidence of float glass, borosilicate
  glass and glass-ceramics", Glastechnische Berichte / Glass Sci. Technol. 69 (1996); abstract
  at oa.tib.eu (handle 123456789/14307). eN = 0.900, eH/eN = 0.936.
- [L4] L. Jacques, Thermal Design of the OUFTI-1 nanosatellite, Master thesis, Universite de
  Liege, 2009 (orbi.uliege.be), table 4.1: PCBs FR4 e = 0.8 (cites its reference [64]).
- Coatings note `research/coatings_and_passive_options.md` for Henninger RP-1121 [S2] and
  MISSE [S5] values (opened by that note, not re-opened here).

Not opened (named in the brief, no copy reached): Gilmore, Spacecraft Thermal Control Handbook;
Sheldahl Red Book (used only through the coatings note).
