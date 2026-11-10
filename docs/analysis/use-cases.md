# Owner use cases: what PySpectrometer3 supports, what is missing, how to measure

Static analysis of `845c232`. Nothing was run. Code claims cite `path:line`, relative to the repo root. `[INFERENCE]` marks anything I did not read directly in code or in the owner's posts. Posts are cited as `post:portable:N` (`itohio.github.io/blog/content/colorimetry/portable-vis-spectrometer/index.md`), `post:grating:N` (`…/mini-spectrometer-grating/index.md`) and `post:uv:N` (`…/uv-fluorescence-experiments/index.md`).

Use cases (owner brief): (a) reflected colour of a sample, (b) absorbed/transmitted colour (filters, liquids), (c) how a lens changes a light's spectrum, (d) ND filter attenuation (OD vs λ) and slight coloration.

---

## 1. The measurement chain all four use cases share

Every number shown or saved in Measurement/Color Science mode passes through this chain. Order matters.

| # | Stage | Code | What it means for ratio (R/T/OD) work |
|---|-------|------|------------------------------------------|
| 1 | Capture → uint16, linear rescale of 10-bit to 0..65535 | `src/pyspectrometer/capture/base.py:7-19` | 10-bit quantisation is kept (×64 scale). OpenCV backend reports 8 bit (`src/pyspectrometer/capture/opencv.py:148-150`): the Mac rig gets 4× coarser steps. |
| 2 | Extraction: weighted mean over `perpendicular_width`=20 rows (default method `weighted_sum`) | `src/pyspectrometer/config.py:529-531`, `src/pyspectrometer/processing/extraction.py:273-298` | Weights = `max(roi − p10, 0)` (`:286-293`). Linear in signal at high SNR. At low SNR the clipped weights favour the positive noise excursions [INFERENCE from the formula]: a small upward bias that depends on signal level. That hurts dense ND filters. |
| 3 | Per-frame black level from the top and bottom 8 rows, clipped at 0 | `src/pyspectrometer/processing/extraction.py:137-148,176-178`, `src/pyspectrometer/config.py:536-537` | Removes bias and some stray light. The clip at 0 rectifies noise in dark columns. |
| 4 | ÷65535 → 0..1 | `src/pyspectrometer/processing/extraction.py:180-193` | Not divided by exposure or gain: intensity has no absolute scale. |
| 5 | Freeze / peak-hold substitution | `src/pyspectrometer/spectrometer.py:190-198` | — |
| 6 | Mode `process_spectrum`: accumulate (Avg/Acc), then dark/white, then optional ABS | `src/pyspectrometer/modes/measurement.py:483-513`, `src/pyspectrometer/modes/colorscience.py:233-304` | Gives R or T = (S−D)/(W−D), clipped to [0,1] (`src/pyspectrometer/processing/reference_correction.py:27,47`). |
| 7 | **Sensitivity correction ("S"), on by default** | `src/pyspectrometer/spectrometer.py:217-220`, `src/pyspectrometer/core/mode_context.py:94`, `README.md:56` | Divides by the sensor curve, then **renormalises to peak = 1** (`src/pyspectrometer/processing/sensitivity_correction.py:148-180`). It runs **after** the ratio, so R/T become R/QE scaled to a peak of 1. See R1. |
| 8 | Pipeline: Normalization → Savitzky-Golay (off) → peaks | `src/pyspectrometer/bootstrap.py:89,101` | "max" mode rescales by the visible peak (`src/pyspectrometer/processing/normalization.py:75-92`). Acc mode forces "max" (`src/pyspectrometer/modes/base.py:362-370`). See R2. |
| 9 | Colorimetry (Color Science) uses the pipeline output `processed.intensity` | `src/pyspectrometer/modes/colorscience.py:352,582,650` | So XYZ/Lab inherit stages 7–8. |
| 10 | CSV save: "Measured" = stage-6 output (pre-S) unless the mode passes raw | `src/pyspectrometer/spectrometer.py:356-360`, `src/pyspectrometer/modes/measurement.py:274-280` vs `src/pyspectrometer/modes/colorscience.py:693-700` | Measurement mode saves the **corrected** ratio. Color Science saves the **raw** pre-correction value. See R7. |

## 2. Cross-cutting risks (ranked)

| ID | Severity | Finding | Evidence |
|----|----------|---------|----------|
| R1 | **High** | **Sensitivity correction is applied on top of R/T/ABS.** The camera response cancels in (S−D)/(W−D). Dividing the ratio by QE(λ) again and renormalising to peak 1 makes the displayed R/T curve wrong, and with it the colour. A perfect white or a perfectly neutral ND does not read flat. In ABS view the scaled absorbance (A/4) gets divided by QE too. Default is on in Measurement and Color Science. | `src/pyspectrometer/spectrometer.py:207-220`; `src/pyspectrometer/processing/sensitivity_correction.py:171-178`; `src/pyspectrometer/core/mode_context.py:94`; `README.md:56` |
| R2 | **High** | **Normalization runs after the ratio.** "max" divides T by its visible maximum, so an ND2 reads T≈1 at its least-dense wavelength (OD 0 if read from T; colour uses this normalised trace). In the ABS view, which is computed before normalisation (`src/pyspectrometer/modes/measurement.py:509-511`), "max" instead pins the highest OD to full scale. "log" maps the visible maximum to 0 dB. Acc mode switches "max" on automatically. | `src/pyspectrometer/bootstrap.py:101`; `src/pyspectrometer/processing/normalization.py:75-102`; `src/pyspectrometer/modes/base.py:362-370` |
| R3 | **High** | **Exposure, gain and lamp level are not locked or checked between reference and sample.** References store only the spectrum and an acquisition label (`LIVE`/`AVG n`/…). Exposure and gain at reference time are not stored. Metadata records the *current* gain and exposure at save time. AE/AG keep running while references are set. They pause only while frozen. The Picamera2 backend never sends `ExposureTime` at start: the property reports 10 000 µs until the E slider is touched. libcamera AGC may own the real exposure until then [INFERENCE: libcamera default]. Nothing scales by the E×G ratio. | `src/pyspectrometer/modes/measurement.py:52-67,186-212,237-241`; `src/pyspectrometer/modes/base.py:388-403`; `src/pyspectrometer/spectrometer.py:733-735,756-763`; `src/pyspectrometer/core/mode_context.py:108-113`; `src/pyspectrometer/capture/picamera.py:27,61-66,135-136` |
| R4 | **High** | **Acc mode ratios are not normalised by frame count.** Acc keeps a raw running sum (`base.py:441-465`). White captured after N_w frames is divided into a sample summed over N_s frames, so T scales by N_s/N_w and is then clipped at 1. A dark captured *in* Acc mode is a sum, yet it is subtracted from *every* frame (`base.py:452-453`): over-subtraction. `build_absorption_metadata` subtracts dark a second time from the already dark-subtracted Acc sum. | `src/pyspectrometer/modes/base.py:434-475`; `src/pyspectrometer/modes/measurement.py:496-505`; `src/pyspectrometer/export/csv_exporter.py:60-88`; `src/pyspectrometer/modes/measurement.py:253-262` |
| R5 | Medium | **Avg does not reset when references are set or the sample changes.** The running mean keeps every frame since Avg was switched on, including frames from before the sample was inserted. Reset only by toggling Avg (`base.py:410-420`). No fixed-N target and no auto-stop. | `src/pyspectrometer/modes/base.py:410-420,455-464`; `src/pyspectrometer/modes/measurement.py:162-166,632-633` |
| R6 | Medium | **Clipping biases ratios.** `subtract_dark` clips negatives to 0 and the white ratio clips to [0,1]. Near T≈1 (clear lens, ND0.1) the noise above 1 is cut off, so mean T is biased low. Near T≈0 (ND3) the noise below 0 is cut off, so T is biased high and OD reads low. Fluorescent samples (R>1 at emission bands) are flattened to 1. The 1e-10 floor maps to OD 10. | `src/pyspectrometer/processing/reference_correction.py:6-9,25-27,47`; `src/pyspectrometer/processing/extraction.py:178` |
| R7 | **High** | **Measurement-mode CSV "Measured" column is already corrected, yet Dark and White are saved next to it.** The exporter docstring says all columns are raw (`csv_exporter.py:378-379`). The actual Measured value is `last_intensity_pre_sensitivity`, i.e. (S−D)/(W−D), or A/4 if ABS was on. Load+ (`spectrum_overlay.py:99-125`) and the CSV viewer (`csv_viewer/mode.py:138-161,287-294`, refs active by default) then apply (M−D)/(W−D) **again**. Color Science saves are not affected (they pass raw, `colorscience.py:693-700`). | `src/pyspectrometer/spectrometer.py:217,356-360`; `src/pyspectrometer/modes/measurement.py:274-280`; `src/pyspectrometer/core/spectrum_overlay.py:32-47,99-125` |
| R8 | **High** | **"Ovrl"/"Overlay" (raw D/W/S overlay) crashes the app.** `ctx.last_intensity_accumulated or ctx.last_raw_intensity` evaluates the truth value of a multi-element numpy array, which raises `ValueError` [INFERENCE: standard numpy semantics; not executed]. The call is in `update_display`, inside the main loop, with no try/except, so the app exits on the first frame after the button is switched on. Affects Measurement and Color Science; Waterfall has no overlay button. This is the only in-app view for checking that D/W/S are unsaturated. No test covers it. | `src/pyspectrometer/modes/measurement.py:524`; `src/pyspectrometer/modes/colorscience.py:338`; `src/pyspectrometer/spectrometer.py:730-795` |
| R9 | Medium | **Colorimetric basis is device-relative and mixes observers.** For R/T, the "illuminant" is the raw camera white W(λ) (counts, QE-weighted, dark not removed), not D65/D50. Lab white = R=1 under W. Observer is always CIE 1964 10° (no caller overrides it), but the xy diagram draws the 1931 2° locus. CCT (Ohno 2013) is computed on 10° XYZ. ΔE is CIE76 only. The swatch sRGB preview uses Von Kries CAT although the docstring and test name say Bradford. | `src/pyspectrometer/modes/colorscience.py:847-859,889-897`; `src/pyspectrometer/colorscience/xyz.py:67-74,168-182`; `src/pyspectrometer/colorscience/chromaticity.py:116-123`; `src/pyspectrometer/colorscience/illumination_metrics.py:18-35`; `src/pyspectrometer/colorscience/swatches.py:64-75,95-105`; `src/pyspectrometer/tests/test_display_chromatic_adaptation.py:1` |
| R10 | Low | **Absorbance metadata is a scalar over the whole axis.** `Absorbance_mean` and `Absorbance_max` cover 300 nm+ (`config.py:488`), including regions where W≈0. Any pixel with S≤D gives T=1e-10, so A=10, so `Absorbance_max` is ~always 10 [INFERENCE]. No per-λ T or A column is exported. | `src/pyspectrometer/export/csv_exporter.py:60-88`; `src/pyspectrometer/config.py:488` |
| R11 | Medium | **Lamp is software PWM at 3 kHz** (GPIO22). At exposures of a few ms, the exposure covers a non-integer number of PWM periods, which causes frame-to-frame ripple [INFERENCE]. Lamp % is recorded only at save time (`measurement.py:225-236`). No reference channel tracks lamp drift (the owner lists one as a wish, post:portable:437). | `src/pyspectrometer/hardware/led.py:18-19,82-84,220-239` |
| R12 | Low | **The ABS display maps OD 0–4 onto the 0–1 axis with no OD unit.** OD>4 saturates. | `src/pyspectrometer/modes/measurement.py:507-511`; `src/pyspectrometer/modes/colorscience.py:299-302`; `src/pyspectrometer/csv_viewer/mode.py:156-159` |

## 3. Sensor dynamic range and achievable OD

Facts from code: 10-bit mono path (`src/pyspectrometer/config.py:356-357`, `src/pyspectrometer/capture/picamera.py:148-150,183`). AE target band 0.80–0.90 of full scale (`src/pyspectrometer/processing/auto_controls.py:17-18`). Exposure minimum 100 µs (`src/pyspectrometer/capture/picamera.py:64`). Frame duration up to 10 s (`src/pyspectrometer/capture/picamera.py:116`). Default analogue gain 10 (`src/pyspectrometer/config.py:350`). Opencv/Mac path is 8 bit (`src/pyspectrometer/capture/opencv.py:148-150`).

Single-exposure OD limit ≈ log10(W_DN / (3·σ_floor/√(N_rows·N_frames))). The white sits at ≈870 DN (0.85 × 1023).

| Assumed per-pixel floor σ (DN) [INFERENCE] | effective rows | frames | 3σ floor (DN) | max OD (1 exposure) |
|---|---|---|---|---|
| 2 | 1 | 1 | 6.0 | 2.2 |
| 2 | 20 | 1 | 1.34 | 2.8 |
| 2 | 20 | 10 | 0.42 | 3.3 |
| 2 | 20 | 100 | 0.13 | 3.8 |
| 1 | 1 | 1 | 3.0 | 2.5 |

- **The random-noise limit is not the binding one.** Systematic floors usually bind first in a single-grating instrument with no order sorting: stray light (owner sees "noise and internal reflections" past 800 nm, post:grating:49-53), rectification bias (R6), and residual bias or dark mismatch. Typical stray light of 0.05–0.5 % caps OD at ≈2.3–3.3 [INFERENCE: typical compact-spectrometer value, needs measurement].
- **Practical ceiling without bracketing: OD ≈ 2 (ND2, 1 %) with good averaging.** ND3 (0.1 %) sits at or under the floor. The weighted mean over 20 rows does not give the full √20, because weights concentrate on the brightest rows [INFERENCE].
- **ND3 and denser need exposure bracketing.** Take the white at E_w and the sample at E_s ≈ 100–1000·E_w with the same gain. Compute T = (S−D_s)/(W−D_w)·(E_w·G_w)/(E_s·G_s). The available exposure span (100 µs … 10 s) is enough on paper. Two conditions must hold:
  - Linearity of counts vs exposure must be verified. Helpers exist but are not wired into the pipeline (`src/pyspectrometer/processing/sensor_units.py:1-34`; `docs/SPECTRUM_INTENSITY_GAIN_EXPOSURE.md:42`).
  - A dark is needed per exposure. The app has one dark slot (`src/pyspectrometer/modes/measurement.py:53`). This is offline-only today.
- **8-bit Mac rig:** 1 LSB = OD 2.4, so bracketing is needed already at ND2.

## 4. Per use case

### (a) Reflected colour of a sample

| | Today | Evidence |
|---|---|---|
| Supported | Color Science → **Refl**. Dark and White buttons give R=(S−D)/(W−D), with Avg/Acc. XYZ, L\*a\*b\* and xy are shown. Swatches store XYZ/Lab plus the spectrum. ΔE76 between 2 selected swatches. Save writes **raw** measured + Dark + White + swatch spectra and Lab metadata. | `src/pyspectrometer/modes/colorscience.py:121-126,285-304,577-603,626-704,746-770` |
| Supported | Lamp on/off and PWM % from the GUI (Pi Zero only). | `src/pyspectrometer/modes/base.py:227-247`; `src/pyspectrometer/hardware/led.py:220-239` |
| Missing / wrong | R shown and used for XYZ is corrupted by S and Nrm (R1, R2). Illuminant is the device lamp W(λ) as seen by the camera, not a standard illuminant. No D50/D65 choice for colorimetry, although the SPD files ship in `data/CIE_std_illum_D50.csv` and `D65.csv` and are used only as calibration references (`src/pyspectrometer/core/reference_spectrum.py:202-209`). No observer choice (10° fixed). No ΔE00 / ΔE94 / CMC. No statistics over N. No white-tile calibration table (assumes R_white = 1). No geometry field in metadata. "Load" is not implemented (`colorscience.py:712-713`). | §2 R1, R2, R9; `src/pyspectrometer/colorscience/xyz.py:73` |
| Geometry | Hardware-only. The owner rig has fibre-delivered LED light and a fibre to the spectrometer; no reflectance probe geometry is described in the posts. A 0/45 fixture (illuminate at 45°, collect at 0°) excludes the specular component. d/8 needs an integrating sphere, includes specular (SCI), and is what most handheld colorimeters use [INFERENCE: typical; CR30 geometry unverified]. Values from different geometries differ for glossy samples. | post:portable:161-165,222-234 |

**Method (current code, with workarounds):**
1. Fixture: printed 0/45 head. Fix the distance. Use a black shroud. Fibres must not move between steps: POF transmission changes with bending [INFERENCE].
2. Warm the LED for ≥10 min at the chosen %. Use **100 %** (DC, no PWM ripple, R11).
3. Turn **S off** and set **Nrm = none**. Turn **AE/AG off**. Set G low (e.g. 1–2) and touch the **E slider** so `ExposureTime` is really sent (R3). Choose E so the white peak reaches ~80–90 % FS. Check peak counts via the status bar or log. Do **not** use "Ovrl" (R8).
4. Dark: lamp off, or lamp on with the head over a light trap. **Avg on**, wait for N ≥ 30 in the status (`modes/measurement.py:632-633`), press **Dark**. Then toggle Avg off/on (R5).
5. White: PTFE or pressed-BaSO4 tile. Avg N ≥ 30, press **White**, toggle Avg.
6. Sample: Avg N ≥ 30, **Add** swatch, **Save** (raw S + D + W go to the CSV). Re-take White every ~10 min or at each sample, to bound drift.
7. Repeat each sample ×3 with re-placement and record the spread.
8. For real colour: offline, R = (S−D)/(W−D) **times the tile's certified R(λ)**, then XYZ under D50 (print) or D65 with the 2° or 10° observer, then Lab and ΔE00. Do not trust the in-app Lab until R1/R2/R9 are fixed. In-app Lab is a device-relative white under the lamp.
9. Record: geometry, tile ID, E, G, lamp %, N, warm-up time, sample orientation.

### (b) Absorbed / transmitted colour (filters, liquids)

| | Today | Evidence |
|---|---|---|
| Supported | Measurement mode: **Drk / Wht** then T=(S−D)/(W−D). **ABS** view shows −log10 T on a 0–4 axis. Absorbance mean/max go into metadata. Color Science → **Trans** gives XYZ/Lab and P/P_w (relative power). Cuvette holder with 4 TOSLINK ports and 10 mm quartz cuvettes exists in hardware. | `src/pyspectrometer/modes/measurement.py:176-212,483-513`; `src/pyspectrometer/export/csv_exporter.py:60-88`; `src/pyspectrometer/modes/colorscience.py:261-262,355-360,902-920`; post:uv:73-81 |
| Supported | Load+ / Cap+ overlays to compare several captures. | `src/pyspectrometer/modes/measurement.py:290-335` |
| Missing / wrong | R1, R2, R3, R4, R6, R7 all apply. No T or A column in CSV. No absorbance in the y-axis unit. No blank/solvent workflow label. No path-length field (for ε or α per cm). No fluorescence flag (T>1 is clipped). No N-capture statistics. | §2 |

**Method:**
1. Collimated path: illumination fibre → collimating lens → sample → lens → collection fibre. Or use the 4-port cuvette holder (post:uv:73-81).
2. Same lamp, S, Nrm, AE/AG and exposure-lock rules as (a), steps 2–3.
3. Dark: lamp off (or beam blocked), Avg N ≥ 30, **Drk**, toggle Avg.
4. Reference: **blank** in the beam (empty filter holder; for liquids a cuvette with the solvent, not air). Avg N ≥ 30, **Wht**, toggle Avg.
5. Sample in, same orientation. Avg N ≥ 30, Save.
6. Because of R7, prefer this: save three plain captures with **no refs set** (Dark, Blank, Sample), so each "Measured" column is the raw average. Compute T and A offline. Or use Color Science → Trans, which saves raw S + D + W (`modes/colorscience.py:693-700`).
7. Coloured liquids: check the sample for fluorescence (e.g. riboflavin, post:uv:65-67). The emission adds to T and the code clips it.
8. Record: path length, cuvette type, blank, temperature, E, G, lamp %, N.

### (c) How a lens changes a light's spectrum (transmission, chromatic effects, coatings)

| | Today | Evidence |
|---|---|---|
| Supported | Same T workflow as (b). Illumination-mode XYZ, CCT/Duv and CRI for a light source, with and without the lens (Color Science → **Illum**). | `src/pyspectrometer/modes/colorscience.py:258-283,361-369`; `src/pyspectrometer/colorscience/illumination_metrics.py:18-66` |
| Missing / wrong | No "apply T(λ) to a standard illuminant → white-balance shift (Δxy, ΔCCT, Duv, Δa\*b\*)" readout. That is the owner's actual question ("why Tamron feels cooler than Sigma", post:portable:461). Illumination XYZ with S on is renormalised to peak 1 (`sensitivity_correction.py:176-178`), so relative Y between with-lens and without-lens is lost. `illumination_metrics.cri_from_spectrum` gets the S- and Nrm-processed intensity (`colorscience.py:369`). CCT on 10° XYZ (R9). | §2 R1, R2, R9 |
| Physics trap | A lens in the beam changes **beam geometry** as well as spectrum. Fibre coupling depends on focus. Axial chromatic aberration therefore produces a fake T(λ) ripple. Spectral T of a lens has to be measured with collection that does not care about geometry: a diffuser (PTFE sheet / opal glass) or a small integrating sphere in front of the collection fibre. [INFERENCE: standard practice] | — |

**Method:**
1. Source: stable broadband lamp. For a lens, halogen is better than the white LED (the white LED has little below ~420 nm and a dip around 480 nm [INFERENCE]; the owner wants halogen, post:portable:244). Collimate the illumination fibre output to a beam smaller than the lens aperture.
2. Collection: diffuser plate placed right after the lens position, with the collection fibre a few mm behind it. Reference = same path with the lens removed and nothing else changed.
3. Lock everything as in (a) steps 2–3. Dark, then reference (no lens), then lens, with Avg N ≥ 50 each. Repeat lens-in/lens-out 3× to see re-placement repeatability.
4. Offline: T(λ). Then XYZ of D65·T versus D65 (2° observer) gives Δxy, ΔCCT and Duv: "how much warmer or cooler", which a camera AWB would compensate. Lab of T under D65 with white = D65 gives a\*, b\*: "colour added".
5. Coatings: measure the reflected colour at ~8° specular with a first-surface mirror or bare glass as reference [INFERENCE: ~4 % per uncoated surface]. Compare coated sides.
6. Lens UV cut-off (<400 nm) cannot be measured with the white LED plus PMMA fibre (PMMA absorbs near UV, post:uv:33-37; optics.md).

### (d) ND filter attenuation (OD vs λ) and slight coloration

| | Today | Evidence |
|---|---|---|
| Supported | ABS view (OD 0–4). Metadata absorbance mean/max. Color Science → Trans Lab (a\*, b\* ≠ 0 means the filter is coloured, relative to the lamp white). | `src/pyspectrometer/modes/measurement.py:507-511`; `src/pyspectrometer/export/csv_exporter.py:60-88`; `src/pyspectrometer/modes/colorscience.py:850-859` |
| Missing / wrong | No exposure bracketing / HDR ratio (§3). No per-exposure dark. No linearity check. No stray-light check. No OD column, OD flatness metric (OD_max − OD_min over 420–680 nm) or OD uncertainty. R1–R6 bias OD directly: R2 sets min OD = 0 when OD is read from the normalised T (the ABS view instead pins max OD to full scale), R6 makes OD read low for dense filters, and R3 means an AE change between W and S scales T by the E ratio. | §2, §3 |

**Method:**
1. Same geometry as (b). Tilt metallic (reflective) ND 3–5° to throw interreflections out of the fibre acceptance [INFERENCE]. Absorptive ND can stay normal.
2. **Linearity check, once per rig:** fixed source. Step E as 1, 2, 4 … ×, from 10 % to 90 % FS, at fixed G. Plot counts/E per wavelength band. Use only the linear range. Keep G fixed for everything below.
3. **Stray-light floor:** at the longest exposure you plan to use, put an opaque blocker where the filter goes. The residual (minus dark) is the floor. Also put a long-pass filter (e.g. OG/RG glass) in: signal below its cut-on is stray light. OD above log10(W/floor) cannot be trusted.
4. ND ≤ 1.5: single exposure. Dark, then blank, then ND, each Avg N ≥ 50. Lock E/G (no AE/AG). Lamp 100 %.
5. ND 2–4: bracketing. Blank at E_w (peak ~85 % FS). ND at E_s = E_w·10^k, chosen so the ND peak is ~50–85 % FS. Take a dark at **each** exposure. Save every capture raw (no refs set, R7). T = (S−D_s)/(W−D_w) · E_w/E_s.
6. Coloration: report OD(λ) and its flatness over 420–680 nm. Offline Lab of T under D65 against a neutral of the same Y: a\*, b\*, ΔE00 (the in-app value is ΔE76 under the device lamp).
7. Repeat ×3 with the filter re-seated. Report the mean ± SD of OD per 10 nm band.

## 5. What is missing, by theme (cross-reference)

| Theme | State | Evidence |
|---|---|---|
| Explicit dark → reference → sample workflow with guards | Partly: buttons exist, no guards (R3–R5) | `src/pyspectrometer/modes/measurement.py:176-212` |
| OD = −log10 T display and export | Display 0–4 only; scalar metadata | R10, R12 |
| Repeatability over N captures | None. Workaround: Waterfall **REC** writes per-frame raw rows (`src/pyspectrometer/spectrometer.py:749-755`; `src/pyspectrometer/modes/waterfall.py:120-166`), but with no per-row time, exposure or gain (`src/pyspectrometer/modes/waterfall.py:134-139`; `src/pyspectrometer/export/csv_exporter.py:722-731`) | — |
| CIE colour from SPD | XYZ/Lab/xy/CCT/CRI exist; device-relative illuminant, 10° fixed, ΔE76 | R9 |
| Illuminant-normalised reflectance | None (R × standard illuminant not offered) | `src/pyspectrometer/colorscience/xyz.py:168-182` |
| Sensor linearity check | Debug helpers only | `src/pyspectrometer/processing/sensor_units.py:1-34` |
| Stray light, dynamic range, bracketing | None | §3 |
| Geometry metadata | None | `src/pyspectrometer/modes/measurement.py:231-243` |
| Light source stability | No reference channel; lamp % only at save | R11; post:portable:437 |

## Improvement candidates

| # | candidate | evidence (path:line) | value (H/M/L) | effort (S/M/L) | notes |
|---|-----------|----------------------|---------------|----------------|-------|
| 1 | Skip sensitivity correction (and its peak renormalisation) whenever a white reference is active (R/T/ABS). Apply S only to emissive SPDs. | `src/pyspectrometer/spectrometer.py:217-220`; `src/pyspectrometer/processing/sensitivity_correction.py:171-178` | H | S | **Bug, high.** Corrupts every displayed R/T and all R/T colorimetry by default. |
| 2 | Bypass NormalizationProcessor for ratio outputs. Or compute colour from the stage-6 ratio, not `processed.intensity`. | `src/pyspectrometer/bootstrap.py:101`; `src/pyspectrometer/modes/colorscience.py:352,582,650` | H | S | **Bug, high.** "max" pins the largest T to 1 (min OD = 0 if read from T, and in colour); in the ABS view it pins the highest OD to full scale. |
| 3 | Snapshot E, G, lamp % and frame count with each reference. Refuse or warn on mismatch, or scale by E·G. Auto-disable AE/AG while refs are set. | `src/pyspectrometer/modes/measurement.py:52-67,186-212`; `src/pyspectrometer/spectrometer.py:733-763` | H | M | **Risk, high.** Core of a trustworthy ratio. |
| 4 | Send `ExposureTime` (and disable AGC) at Picamera2 start, so the reported exposure is the real one. | `src/pyspectrometer/capture/picamera.py:27,135-136` | H | S | Verify libcamera behaviour on the Pi. |
| 5 | Normalise Acc sums per frame (store sum and N per reference; ratio of means). Subtract a dark that is itself per-frame. | `src/pyspectrometer/modes/base.py:441-475`; `src/pyspectrometer/modes/measurement.py:501-505` | H | S | **Bug, high**, in Acc mode. |
| 6 | Fix `array or array` in the raw-overlay path. | `src/pyspectrometer/modes/measurement.py:524`; `src/pyspectrometer/modes/colorscience.py:338` | H | S | **Bug, high**: probable crash [INFERENCE]. Add a test. |
| 7 | Save raw S in the "Measured" column in Measurement mode (as Color Science does), plus explicit `T` and `A` columns. | `src/pyspectrometer/modes/measurement.py:274-280`; `src/pyspectrometer/spectrometer.py:356-360`; `src/pyspectrometer/export/csv_exporter.py:378-379` | H | S | **Bug, high**: double correction on Load+/viewer. |
| 8 | Reset the Avg accumulator on Dark/White set and on Rec/freeze. Add a target-N with auto-freeze. | `src/pyspectrometer/modes/base.py:410-420,455-464` | M | S | Removes stale-frame contamination. |
| 9 | Per-λ mean, SD and SE over N frames (Welford). Export SD/SE columns and an OD uncertainty. | `src/pyspectrometer/modes/base.py:434-465` | H | M | Repeatability for ND/lens claims. |
| 10 | Remove the [0,1] clip on ratios (keep a signed float). Clip only for display. | `src/pyspectrometer/processing/reference_correction.py:9,27,47` | M | S | Removes bias at T≈1 and T≈0. Allows fluorescence R>1. |
| 11 | Exposure-bracketed OD mode: multiple (E, dark) pairs, merged, with a linearity-range mask. | `src/pyspectrometer/processing/sensor_units.py:19-34` | H | M | Needed for ND ≥ 2.5 (≥ 2 on 8-bit Mac rig). |
| 12 | Linearity-check tool (counts/E vs E per band) and stray-light check (blocker / long-pass). | `src/pyspectrometer/processing/sensor_units.py:1-34`; `docs/SPECTRUM_INTENSITY_GAIN_EXPOSURE.md:42` | M | M | One-off rig characterisation, stored in config. |
| 13 | Colorimetry: R or T × selectable standard illuminant (D50/D65/A from `data/`), observer 2°/10°, white-tile R(λ) table, ΔE00. | `src/pyspectrometer/colorscience/xyz.py:67-74,168-182`; `src/pyspectrometer/colorscience/swatches.py:95-105` | H | M | Makes Lab comparable to CR30 or published data. |
| 14 | Consistent observer: 2° for xy diagram, CCT/Duv; label it. Fix the Von Kries/Bradford mismatch. | `src/pyspectrometer/colorscience/chromaticity.py:116-123`; `src/pyspectrometer/colorscience/illumination_metrics.py:18-35`; `src/pyspectrometer/colorscience/swatches.py:66,75` | M | S | Low-risk correctness. |
| 15 | Lens "white-balance shift" readout: T applied to D65/D55 → Δxy, ΔCCT, Duv, Δa\*b\*. | `src/pyspectrometer/modes/colorscience.py:258-283` | M | S | Directly answers the owner's lens question. |
| 16 | Per-λ OD/T export and an OD-flatness metric over a configurable band. Replace whole-axis `Absorbance_max`. | `src/pyspectrometer/export/csv_exporter.py:60-88` | M | S | `Absorbance_max` ≈ 10 today [INFERENCE]. |
| 17 | Lamp at DC for measurements, or hardware PWM ≥ 20 kHz. Log lamp % with references. | `src/pyspectrometer/hardware/led.py:18-19,220-239` | M | S | Removes possible PWM/exposure beat. |
| 18 | Metadata fields: geometry, reference ID, path length, blank, warm-up time. | `src/pyspectrometer/modes/measurement.py:231-243` | L | S | Traceability. |
| 19 | Waterfall REC: per-row timestamp, E and G. | `src/pyspectrometer/export/csv_exporter.py:722-731`; `src/pyspectrometer/modes/waterfall.py:134-139` | M | S | Lamp drift and stability studies. |
| 20 | Consider a plain-sum (or mean) extractor for photometry; the weighted mean is nonlinear at low SNR. | `src/pyspectrometer/processing/extraction.py:286-296` | M | S | Verify with linearity tool (#12). |

## Open questions for the owner

1. Reflectance geometry: is there a probe or fixture (0/45, 45/0, bifurcated fibre, integrating sphere)? What white reference (PTFE, BaSO4, certified tile with R(λ))?
2. Which illuminant and observer do you want colour reported under (D50 for print, or D65), 2° or 10°? Should values match CR30 readings (and which CR30 geometry/mode: SCI/SCE)?
3. Which ND filters (absorptive glass vs metallic film, nominal OD values), and how dense do you need to go (ND3? ND5?)?
4. Lens tests: on-axis only, or field and aperture dependence? Is a diffuser or integrating sphere available for geometry-insensitive collection?
5. Halogen source availability, for the lens and UV-edge measurements (the white LED is weak below ~420 nm [INFERENCE]).
6. Which OV9281 module (Arducam or other, `README.md:274-279`), and does it have the IR-cut filter (post:grating:61-69)? What analogue-gain range is valid on your module?
7. Mac rig: which camera (UVC/8-bit?) and can its exposure be locked under macOS AVFoundation?
