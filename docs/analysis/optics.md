# Optics: TOSLINK (PMMA POF) vs glass/silica fibre for this spectrometer

Static analysis. No network access. Sources are the owner's posts, the repo and EasyRobot only:
- `post:portable:N` = `itohio.github.io/blog/content/colorimetry/portable-vis-spectrometer/index.md`
- `post:grating:N` = `…/mini-spectrometer-grating/index.md`
- `post:uv:N` = `…/uv-fluorescence-experiments/index.md`

Code paths are relative to the PySpectrometer3 repo root. General physics and datasheet numbers that are not in local sources are marked `[INFERENCE: textbook/typical value, needs source]` and collected in §8.

---

## 1. Current rig, as described by the owner

| Part | What the posts say | Citation |
|---|---|---|
| Computer | Raspberry Pi Zero 2 W, Raspberry Pi OS Trixie with desktop | post:portable:167-171,534; `README.md:235-237` |
| Display | 3.5" touch. Repo: Waveshare 3.5" DPI LCD, 640×480 | post:portable:172-174; `README.md:242` |
| Camera | OV9281 monochrome, 1280×800, CSI. IR-cut filter suspected, then confirmed: "cliff edge around 700–720 nm" | post:portable:148-151,514,523; post:grating:61-69 |
| Camera lens | 8 mm lens, fast aperture, focused on the near slit, very narrow depth of field. Focused using an Hg UV lamp through a 1 m TOSLINK cable | post:portable:251,276-285 |
| Dispersive element | Pocket "jewel spectroscope": slit + **diffraction grating** + eyepiece. Originally believed to be a prism (the Feb-2026 post says prism throughout; a Nov-2026 correction is inserted at the top) | post:grating:27-33; post:portable:49,152 |
| Camera angle | ~20–22° off the spectroscope barrel axis. Holder needs a redesign for this angle | post:grating:91-99 |
| Upper λ limit | Order overlap above ~800 nm (2nd-order 400 nm lands on 1st-order 800 nm). Practical limit ~780 nm. Order-sorting long-pass is the fix | post:grating:47-59 |
| Range | ~350 nm (UV cut-off seen) to >785 nm. Visible 380–750 nm "well characterized" | post:portable:330-342 |
| Slit | The spectroscope's own slit. Path: "Fiber optics → Slit → Prism [grating] → 8mm camera lens → OV9281". Slit width not stated | post:portable:251; post:grating:29 |
| Fibre | TOSLINK couplers and cables, 1 mm receptacle. "Could be upgraded to laser-grade fiber" / "200 µm core laser fiber" | post:portable:155-158,228,398-406,434 |
| Illumination | 3 W white LED, nominal 6500 K. Heat sink → LED → lens (120°→15°) → 2nd lens (spot ~4–5 mm, near-collimated) → 6 mm FL lens → 1 mm TOSLINK receptacle. Coupling lens glued with UV resin | post:portable:160-165,216-240 |
| Lamp control (code) | GPIO22, gpiozero software PWM, 3 kHz default. Pi Zero only | `src/pyspectrometer/hardware/led.py:18-19,59-68,220-239`; `README.md:274-279` |
| Power | USB-C PD, ≥12 V, ~15 W with LED | post:portable:162-165,190-196 |
| Mechanics | 130×80×60 mm, 3D-printed, modular sliding fibre and camera carriers. An earlier design with an internal TOSLINK link was abandoned because of fibre bend radius | post:portable:182-186,266-272,289-291 |
| Accessories | 4-port TOSLINK cuvette holder (10 mm quartz cuvettes). Foam-lined box with UV laser and 785 nm laser, interlock. Mechanical TOSLINK switcher (transmission / 90° scatter / fluorescence) | post:uv:73-81,83-103 |
| Planned | Light box with white, RGB, 380 nm, 360 nm UV, laser. Halogen wanted. Silica-fibre "second modular version in progress". 200 µm MM fibre + microscope backscatter Raman teaser | post:portable:242-246; post:uv:125-131 |

**Stale "prism" assumptions in the repo:**
- `docs/ARCHITECTURE.md:18` ("A camera looks through a prism").
- `README.md:229,300`.
- The calibration fit is a "prism dispersion model" (Cauchy-inverse `1/λ² = poly(px)`, degree ≤ 2): `src/pyspectrometer/core/calibration.py:349,390-444`; `experiments/calibration_matching_and_fitting.md:117`.
- A grating gives near-linear λ(px) (post:grating:37-41). The Cauchy form can bend a near-linear map at the edges [INFERENCE]; CalAnalyst's calibration.md owns that review.

## 2. Comparison: TOSLINK vs silica fibre

| Property | TOSLINK (PMMA step-index POF) | Silica MM fibre (SMA905 patch cords) | Consequence here |
|---|---|---|---|
| Core | ~0.98–1 mm (owner: "1mm receptacle", post:portable:228) | 50–1000 µm; typical spectro cords 200, 400, 600 µm [INFERENCE: typical value, needs source] | Core sets throughput, and possibly resolution (§4) |
| NA (full acceptance half-angle) | ~0.5 (≈30°) [INFERENCE: typical value, needs source] | 0.22 (≈12.7°) standard; 0.39/0.50 variants exist [INFERENCE: typical value, needs source] | POF overfills a slow spectroscope more, which means more stray light inside |
| Etendue G = π·A·NA² | 0.59 mm²·sr (0.98 mm, 0.5) | 600 µm/0.22: 0.043 (**13.8× less**). 400 µm: 0.019 (31×). 200 µm: 0.0048 (124×). 50 µm: 0.0003 (~2000×) | Computed from the core/NA assumptions above. Applies at the *source* end. Collection-end loss is smaller when the spectrometer slit and NA limit (§3) |
| Transmission 400–700 nm | Usable at 1 m. PMMA has low-loss windows near 520/570/650 nm and C–H overtone bands (one near ~620–630 nm), with loss of order 0.1–1 dB/m [INFERENCE: textbook/typical value, needs source] | ~10s dB/km, negligible at 1–2 m [INFERENCE: typical value, needs source] | POF adds a length-dependent spectral tilt and dips. Must be inside the CRR curve |
| Near UV (<400 nm) | Strong absorption; UV-stabilised grades cut ~380–400 nm [INFERENCE: textbook/typical value, needs source] | High-OH ("UV/VIS") transmits down to ~200–250 nm. Low-OH absorbs in deep UV [INFERENCE: typical value, needs source] | The 350 nm cut-off the owner sees (post:portable:331) may be partly the fibre |
| NIR (>700 nm) | Owner measured "significant, length-dependent attenuation above 800nm". C–H overtones above ~700 nm | Low-OH ("VIS/NIR") best to ~2 µm. High-OH has OH bands at ~945/1240/1380 nm [INFERENCE: typical value, needs source] | Moot today: IR-cut at ~700–720 nm and order overlap >800 nm (post:grating:47-69) |
| Fluorescence | PMMA "glows… visibly" under UV, emitting ~440–520 nm. Also picks up UV through the cladding/jacket | Silica: none of note. Jacket and epoxy may fluoresce [INFERENCE] | UV excitation plus POF contaminates the visible range (post:uv:25-41,109) |
| Spec wavelength | TOSLINK "specified for 660nm links" (post:uv:121) | broadband | — |
| Mechanical tolerance | 1 mm core: "mechanically tolerant"; a paper guide is enough | 50 µm MM: "alignment tolerance… tighter than a 3D printer can reliably produce" (post:uv:79). 200–600 µm cores need metal SMA bulkheads [INFERENCE] | Printed TOSLINK-style ports do not carry over to small silica cores |
| Bend | Owner already constrained by bend radius (post:portable:291). POF min radius ~25 mm [INFERENCE: typical value, needs source] | Thick cores (600 µm) need larger radius; 200 µm is more forgiving [INFERENCE: typical value, needs source] | Box layout |
| Throughput vs movement | Large core plus high NA: bending changes the output angular distribution. With an overfilled slit and limited NA this changes the coupled flux [INFERENCE] | Same effect, smaller at low NA. Mode scrambling/fixed routing helps [INFERENCE] | Do not move fibres between reference and sample (use-cases.md) |
| Cost and connectors | Cheap, everywhere (post:portable:398-406) | SMA905 cords and bulkheads are more expensive [INFERENCE] | — |

## 3. Coupling efficiency and etendue: what actually limits light

- **Conservation:** flux through a system is set by the smallest etendue in the chain (source, fibre, slit × spectrometer NA) times radiance [INFERENCE: textbook]. A large-etendue fibre helps only where the next element can accept it.
- **Source end (LED → illumination fibre):**
  - A 3 W LED die is a large, Lambertian source [INFERENCE], so coupled flux scales with fibre etendue. A 600 µm/0.22 fibre takes ~14× less than TOSLINK. 200 µm/0.22 takes ~124× less (§2 numbers).
  - **Current coupling NA, derived from the post:** a 4–5 mm beam into a 6 mm FL lens (post:portable:234) gives half-angle atan(2–2.5/6) = 18–23°, i.e. **NA ≈ 0.32–0.38**. That is within POF NA 0.5 but **over silica NA 0.22**. Light outside 0.22 is lost or becomes cladding light [INFERENCE].
  - Silica needs a new coupler: spot ≤ core, NA ≤ 0.22. For example, a ~11 mm FL lens for a 4.5 mm beam [INFERENCE: computed, NA = 2.25/f].
- **Collection end (collection fibre → spectroscope slit):**
  - The fibre is butt-coupled to the spectroscope slit (post:portable:251). Light accepted = (core ∩ slit area) × min(NA_fibre, NA_spectroscope)².
  - If the slit is narrow (pocket spectroscopes typically tens of µm [INFERENCE]) and the spectroscope is slower than NA 0.22, both fibres **overfill**. Switching 1 mm POF to 600 µm silica then loses only the slit-height overlap (≈1/0.6 ≈ 1.7×) at the spectrometer, not 14× [INFERENCE: depends on slit height and spectroscope NA, both unknown].
  - The light POF delivers beyond the spectroscope NA does not reach the sensor usefully. It scatters off the barrel and holder: a **stray-light source** [INFERENCE]. Lower NA (silica) or an aperture stop reduces it.
- **Net for reflectance/transmission:** both fibres are in the path. Expect a total loss of roughly (source-end ratio) × (collection-end ratio), i.e. ~1.7× to >100× depending on core. The exposure range in code (100 µs … 10 s; `src/pyspectrometer/capture/picamera.py:64,116`) can absorb ~2 decades. This trades time against dark current and drift.

## 4. The fibre core as entrance slit (resolution)

- Spectral bandpass ≈ (width of the entrance-aperture image on the sensor) × dispersion, convolved with optical blur and pixel width [INFERENCE: textbook].
- Image width = w_aperture × M, where M is the spectroscope-plus-camera-lens magnification (unknown).
- Dispersion on this sensor: the code comment says "~0.29 nm/pixel" (`src/pyspectrometer/config.py:456-459`). The default calibration spans 300–780 nm over 1280 px = 0.375 nm/px (`src/pyspectrometer/config.py:450-451,462-463`). The owner range of ~350–785 nm over ~1280 px gives ≈0.34 nm/px. OV9281 pixel ~3 µm [INFERENCE: datasheet value, needs source].

| Entrance aperture (no separate slit, M = 1 assumed) | Image width (px @ 3 µm) | Bandpass @ 0.34 nm/px |
|---|---|---|
| 1 mm POF core | 333 | ~110 nm (unusable) |
| 600 µm | 200 | ~68 nm |
| 200 µm | 67 | ~23 nm |
| 50 µm slit | 17 | ~6 nm |
| 25 µm slit | 8 | ~3 nm |

- The owner resolves Hg lines sharply (post:portable:278-285). So **the spectroscope slit, not the 1 mm core, sets resolution today**, and/or M < 1 [INFERENCE].
- Practical rule: keep a physical slit narrower than the core and let the fibre fill it. Core size then mostly sets throughput and slit-illumination uniformity, not resolution. If the slit is removed, the core becomes the slit and needs ≤ 50 µm (or strong demagnification) for few-nm resolution [INFERENCE].
- **Measure it, don't guess:**
  - FWHM of Hg 546.07 nm: the Pkd label uses `fwhm_nm` (`src/pyspectrometer/display/peak_width.py:19-70`; toggle at `src/pyspectrometer/modes/measurement.py:107-111`).
  - Whether the Hg 576.96/579.07 nm pair (2.1 nm apart) is resolved. Both lines are in `src/pyspectrometer/data/reference_spectra.py:92-98`.
  - Repeat after any fibre change.
- **Strip height:** the extraction band is `perpendicular_width` = 20 rows (`src/pyspectrometer/config.py:531-533`). The weighted-sum background is the 10th percentile of that band (`src/pyspectrometer/processing/extraction.py:286`), and a per-column black level comes from the top and bottom 8 frame rows (`src/pyspectrometer/processing/extraction.py:137-148`; `src/pyspectrometer/config.py:537`). A smaller core gives a shorter illuminated strip, so retune `perpendicular_width` and re-run Auto-level (`src/pyspectrometer/modes/calibration.py:341-352`).

## 5. What changes in the box for glass fibre

| # | Change | Why | Source |
|---|---|---|---|
| B1 | Replace the TOSLINK receptacle with a metal SMA905 bulkhead (or FC) at the spectroscope input and at the illumination output | Printed ports are not precise enough for small cores | post:uv:79 |
| B2 | Fibre → slit: keep the spectroscope slit, butt-couple the ferrule against it with a centring sleeve. Or relay-image the core onto the slit with lenses matched to NA 0.22 and the spectroscope f/# | Throughput and repeatable centring. Shifting the core relative to the slit shifts line centroids, i.e. wavelength offset [INFERENCE] | post:portable:251 |
| B3 | Illumination coupler redesign: NA ≤ 0.22, spot ≤ core (current ≈ NA 0.32–0.38 into 1 mm) | Otherwise >50 % overfill loss [INFERENCE] | post:portable:234 |
| B4 | Aperture stop / baffle and black flocking between slit and grating and around the camera lens | Lower stray light. More important with POF NA 0.5 | post:grating:49 ("internal reflections") |
| B5 | Order-sorting long-pass (~400–450 nm cut-on) in front of the sensor's long-λ part, only if the IR-cut is removed | Overlap above 800 nm | post:grating:59 |
| B6 | Route the fibre with fixed clamps and a bend radius ≥ the cord's minimum. No free-hanging loops between reference and sample | Throughput stability; bend limits already drove box size | post:portable:291 |
| B7 | Cuvette holder and switcher ports to SMA with collimating lenses (e.g. f ≈ 5–10 mm) | TOSLINK ports are 1 mm-tolerant only | post:uv:73-79,97-103 |
| B8 | UV work (360/380 nm LEDs, UV laser) only via silica (high-OH) | PMMA fluorescence and cladding pickup | post:uv:25-41,109 |
| B9 | Optional reference-channel fibre (bifurcated) to track LED drift | Owner wish; no code support | post:portable:437 |

## 6. What changes in calibration after a fibre swap

| # | Item | Required? | Code it touches |
|---|---|---|---|
| C1 | **Wavelength recalibration** with Hg (or FL). The core image and illumination centroid on the slit change, which shifts the line pixels. Re-run Auto-level (rotation, y-centre), then the peak/reference fit | Yes | `src/pyspectrometer/modes/calibration.py:341-352,460-467`; `src/pyspectrometer/config.py:450-454`; `src/pyspectrometer/core/calibration.py:343-444` |
| C2 | **Extraction geometry:** `perpendicular_width`, `spectrum_y_center`, black-strip rows still dark | Yes | `src/pyspectrometer/config.py:529-537`; `src/pyspectrometer/modes/calibration.py:463-467` |
| C3 | **Sensitivity (CRR) recalibration.** The user curve folds in the whole chain (fibre transmission, grating efficiency, IR-cut, sensor). PMMA vs silica transmission differs, especially <450 nm. Re-fit with the same reference lamp (A/halogen recommended, `README.md:54-55`) through the new fibre | Yes, for emissive SPDs (lamp, LED, lens-on-light). No for ratio measurements (R/T/OD), where it cancels. Note: the code wrongly applies S on ratios; see use-cases.md R1 | `src/pyspectrometer/modes/calibration.py:295-330`; `src/pyspectrometer/processing/sensitivity_correction.py:126-146`; `src/pyspectrometer/config.py:467-474` |
| C4 | **Per-fibre profiles.** Calibration and sensitivity live in the config file (`config.py:445-446,467-474`). Use separate files via `--config` / `-c` (`src/pyspectrometer/__main__.py:158-162`; `src/pyspectrometer/config.py:39-42`) for TOSLINK, silica and the Mac rig. No in-app profile switch | Recommended | — |
| C5 | **Exposure and dark:** less light means longer exposures. Re-take dark at the new exposure; dark current grows with time [INFERENCE] | Yes | `src/pyspectrometer/modes/measurement.py:176-192` |
| C6 | **Stray-light and linearity checks** (use-cases.md §3 and (d)). Stray light changes with NA and baffling | Recommended | none in code |
| C7 | **Resolution check:** Hg 546 nm FWHM, 577/579 nm doublet | Recommended | `src/pyspectrometer/display/peak_width.py:19-70`; `src/pyspectrometer/data/reference_spectra.py:92-98` |
| C8 | Peak-detection thresholds and min distance, if linewidth changes | Maybe | `src/pyspectrometer/bootstrap.py:90-100` |

## 7. Second rig (glass fibre + camera + optics, run from a Mac)

- It would use the OpenCV backend. That backend reports 8 bit (`src/pyspectrometer/capture/opencv.py:148-150`), so 1 LSB ≈ OD 2.4. Exposure is set through `CAP_PROP_EXPOSURE` with a log2 mapping and attempts to switch auto-exposure off (`src/pyspectrometer/capture/opencv.py:133-142,236-240,321-335`). Whether macOS/AVFoundation honours manual exposure is unknown [INFERENCE].
- No lamp control off a Pi Zero (`src/pyspectrometer/hardware/led.py:54-68`).
- Give it its own config file (C4), with its own wavelength and CRR calibration.

## 8. Facts needing external verification

| # | Claim used above | Status |
|---|---|---|
| F1 | TOSLINK/POF core ≈ 0.98–1 mm, NA ≈ 0.5 | [INFERENCE: typical value, needs source] (owner gives "1mm" only) |
| F2 | Silica MM NA 0.22 standard; 0.39/0.5 variants; common cores 200/400/600 µm; SMA905 ferrule 3.175 mm | [INFERENCE: typical value, needs source] |
| F3 | PMMA attenuation windows (~520/570/650 nm), C–H overtone bands (~620–630, >700 nm), loss magnitude 0.1–1 dB/m in VIS | [INFERENCE: textbook/typical value, needs source] (owner observed NIR loss only, post:uv:119) |
| F4 | PMMA UV absorption edge ~380–400 nm | [INFERENCE: textbook/typical value, needs source] |
| F5 | High-OH vs low-OH silica windows; OH bands ~945/1240/1380 nm; silica loss ~10s dB/km in VIS | [INFERENCE: typical value, needs source] |
| F6 | OV9281 pixel pitch ~3 µm, full-well and read-noise figures | [INFERENCE: datasheet value, needs source] |
| F7 | Pocket-spectroscope slit width (tens of µm) and internal f/# | [INFERENCE] — measure or ask vendor |
| F8 | Min bend radii (POF ~25 mm; silica core-dependent) | [INFERENCE: typical value, needs source] |
| F9 | Typical stray light 0.05–0.5 % for a compact single-grating instrument | [INFERENCE: typical value, needs source] |
| F10 | Etendue conservation G = π·A·NA² and flux limited by the smallest G | [INFERENCE: textbook] |
| F11 | White LED has little output below ~420 nm and a dip near ~480 nm | [INFERENCE: typical phosphor-LED shape, needs source] |
| F12 | libcamera AGC stays active until `ExposureTime` is set | [INFERENCE: needs Picamera2/libcamera doc check] |

## Improvement candidates

| # | candidate | evidence (path:line) | value (H/M/L) | effort (S/M/L) | notes |
|---|-----------|----------------------|---------------|----------------|-------|
| 1 | Replace "prism" wording and the Cauchy-only fit with a grating-aware model (linear/poly in λ(px)); keep Cauchy as an option | `docs/ARCHITECTURE.md:18`; `README.md:229,300`; `src/pyspectrometer/core/calibration.py:349,390-444`; post:grating:37-41 | H | M | Coordinate with calibration.md. The optics changed, the model did not. |
| 2 | Silica (high-OH, 400–600 µm, NA 0.22, SMA905) for UV and fluorescence work; keep TOSLINK for VIS transmission | post:uv:25-41,119-127 | H | M | Hardware. Eliminates PMMA fluorescence and near-UV loss. |
| 3 | Redesign the illumination coupler for NA ≤ 0.22 (current ≈ 0.32–0.38) | post:portable:234 | H | S | Derived from the post's beam size and lens focal length. |
| 4 | SMA905 metal bulkheads plus a centring sleeve at the slit | post:uv:79; post:portable:251 | H | S | Small cores need it. |
| 5 | Baffles/aperture stop and an order-sorting filter (if IR-cut removed) | post:grating:49-59 | M | M | Stray light sets the OD ceiling (use-cases.md §3). |
| 6 | Per-fibre/per-rig config profiles, documented, with an in-app indicator of the active profile and CRR reference | `src/pyspectrometer/__main__.py:158-162`; `src/pyspectrometer/config.py:467-474` | M | S | Works today via `-c`; make it visible in metadata. |
| 7 | Built-in resolution check: auto-report Hg 546 nm FWHM and the 577/579 nm split after calibration | `src/pyspectrometer/display/peak_width.py:19-70`; `src/pyspectrometer/data/reference_spectra.py:92-98` | M | S | Quantifies the effect of slit or fibre changes. |
| 8 | Stray-light measurement helper (blocker / long-pass) stored per profile | — | M | M | Same as use-cases.md #12. |
| 9 | Record fibre ID, core and NA in CSV metadata | `src/pyspectrometer/modes/measurement.py:231-243` | L | S | Traceability across rigs. |
| 10 | Reference channel (bifurcated fibre) for lamp drift | post:portable:437 | M | L | Hardware plus a second ROI in extraction. |

## Open questions for the owner

1. Spectroscope slit width and height, and is it adjustable? Grating lines/mm (or measured nm/px)? Does the spectroscope have its own collimating optics or only the eyepiece?
2. Exact TOSLINK cable type and length (glass-TOSLINK variants exist [INFERENCE]), and the silica fibre you plan (core, NA, high- or low-OH, connector, length)?
3. Does the camera module or the spectroscope carry the IR-cut filter (post:grating:65)? Do you want NIR at all (order-sorting filter plus IR-cut removal)?
4. Illumination: keep the 3 W white LED, or add halogen (post:portable:244)? LED part number and CCT spectrum?
5. Mac rig: camera, lens, grating and slit, and does the camera allow manual exposure on macOS?
6. Reflectance probe: bifurcated fibre, two separate fibres at 0/45, or integrating sphere?
