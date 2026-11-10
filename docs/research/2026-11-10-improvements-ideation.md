# Spectrometer improvements: ideation (measurement chain, calibration, modes, use cases, pure-Go port, optics)

Brief: `~/projects-mb/_docs/roster/tasks/SPEC-2-ideation.md` (objective O-008). Input: the SPEC-1 analysis in [`docs/analysis/`](../analysis/README.md), especially the 48 ranked items in [`improvements.md`](../analysis/improvements.md), cited below as `#n`. This note doesn't repeat the analysis. It decides **how** each area should work, gives options with trade-offs, recommends one per section, and lists decisions for Leader and the owner.

**Status:** recommendations. Nothing was built or run, and no installs were done.

**Labels:** observed (read in the SPEC-1 docs or code), reported (a primary source says so), inferred, `#verify`.

**Network (read-only):** 6 web searches (Hg lines, NIST stray-light method, CIEDE2000 notes, CIE 15 / ASTM E308, and two earlier owner-post context searches by SPEC-1 not repeated) and 2 page reads:
- NIST Handbook "Strong Lines of Mercury" (`physics.nist.gov/PhysRefData/Handbook/Tables/mercurytable2.htm`);
- the PubMed abstract of Zong et al. 2006 (stray-light correction).

No downloads.

**Owner (verbatim, O-008):** "calibration needs to be looked at. capturing traces and various modes need to be looked at. usecases I want to try: measure colors(reflected, absorbed), measure how lens affects light spectrum, measure nd filter attenuation and slight coloration."

## Verdict

1. **Measurement chain:**
   - Every ratio mode (T, R, A/OD) computes **from N-frame means in native counts**, with dark, reference and sample at **the same exposure and gain**, recorded with each reference.
   - **No sensitivity correction in ratios** (it cancels), no per-frame normalisation, and no clipping before the ratio.
   - Uncertainty comes from per-pixel SD over N frames. This fixes the tier-1 bugs #1, #2, #7, #8, #12, #13 and #14 by construction.
2. **Wavelength calibration:**
   - Fit **measured sub-pixel peak centroids** of known lamp lines (NIST Hg I air wavelengths; neon), not synthetic points (#3).
   - Model: a **centred polynomial of degree 2** by default; degree 3 only if leave-one-out improves; the physical grating model once lines/mm are known.
   - Every fit gets a **residual report with a pass/fail gate**, saved with geometry metadata. Session drift is checked on Hg 546 nm.
3. **Intensity:** a spectral-response curve from a **halogen lamp as an approximate blackbody**, used **only for emissive SPD shape**.
   - Saturation flagged per pixel on the raw strip.
   - A one-off linearity check.
   - **Exposure bracketing (HDR)** for dense ND filters.
   - A simple stray-light floor measurement (the full NIST matrix method is a later option).
4. **Modes and traces:**
   - Modes: single, average (finite N), accumulate (per-frame mean + N), peak hold, time series/waterfall, triggered.
   - **Traces are first-class objects:** named, frozen, carrying metadata, combinable (ratio, difference).
   - Export: CSV with a metadata header plus a JSON sidecar.
5. **Use cases** become guided procedures with explicit outputs and pass checks: colour (R/T → XYZ/Lab under a chosen illuminant/observer, ΔE00 vs the CR30), lens (ΔT shape → Δxy, ΔCCT, Duv), ND (OD(λ) with uncertainty, band OD, coloration as Δu′v′ / ΔE00 of transmitted white).
6. **Go port:**
   - pure Go, `CGO_ENABLED=0`, one arm64 binary;
   - V4L2 via `x/sys/unix` ioctls (gated by sensor-mode spikes);
   - **web UI first** (phone/laptop as the touch screen), framebuffer UI optional;
   - its **own Go module**, not inside EasyRobot's gocv-pulling root module, reusing the CR30 driver after moving it out of `internal/`;
   - tests from **golden raw frames**.
7. **Optics:**
   - Keep TOSLINK for visible transmission work.
   - Add **silica fibre (high-OH, 400–600 µm, NA 0.22, SMA905)** for UV/fluorescence, with a redesigned coupler (NA ≤ 0.22), metal SMA bulkheads, baffles, and an order-sorting long-pass filter if the IR-cut filter comes out.
   - Expect 14–124× less throughput (etendue) at the source end.
   - The slit, not the fibre, sets resolution.

## 1. Measurement model

### 1.1 The chain (one per measurement mode)

| Step | What | Why |
|---|---|---|
| 1. Fix acquisition | exposure E and gain G **set explicitly, AE/AG off**, actual E/G read back from frame metadata (#4); lamp at DC or ≥ 20 kHz PWM (#28) | ratios assume the same E·G in numerator and denominator |
| 2. Extract | ROI strip → per-column counts in **native units** (10-bit raw), background from rows outside the strip (or a fixed dark), **no rotation of the full frame** (precomputed sample map, #32) | linear counts; no rescaling before ratios |
| 3. Average | N frames → per-pixel **mean and SD** (Welford, #17); N fixed per capture, reset on any E/G/lamp change (#13) | repeatability; one unit for every reference (#8) |
| 4. References | **Dark D** (lamp off or shutter, same E/G), **White/Reference W** (lamp on, no sample; for R a white standard), each stored as mean + SD + N + E + G + lamp % + time (#12) | refuse or warn on mismatch |
| 5. Ratio | T or R = (S − D)/(W − D), per pixel, **unclipped** (#14) | T > 1 is real for lenses and fluorescence |
| 6. Derived | A = −log₁₀ T (OD); R × R_std(λ) for reflectance against a known standard | no sensitivity curve here (it cancels) |
| 7. Display only | smoothing, normalisation, clipping, log scales | **never** fed back into stored values (#1, #2) |

**Emissive mode** (light-source SPD) is the only place the spectral-response curve K(λ) belongs: SPD_rel = (S − D)/(E·G·K(λ)) (§3).

### 1.2 Uncertainty and repeatability

**Per pixel, from N-frame SDs** (inferred; standard error propagation, independent terms):

$$\frac{\sigma_T}{T}=\sqrt{\frac{\sigma_S^2/N_S+\sigma_{D_S}^2/N_{D}}{(S-D_S)^2}+\frac{\sigma_W^2/N_W+\sigma_{D_W}^2/N_{D}}{(W-D_W)^2}},\qquad \sigma_A=\frac{\sigma_T}{T\ln 10}$$

**Repeatability, as distinct from noise:**
- re-seat the sample (or the fibre) k times;
- report the SD of band-mean T/OD across re-seatings next to the per-frame noise;
- that SD dominates for ND and lens work (alignment).

**Report per measurement:** mean, SE, re-seat SD, and the **dynamic-range flag**: (W − D) at that pixel must be ≥ 50 × σ_D, otherwise the value is greyed out (far-blue and far-red of a white LED).

### 1.3 What "absolute" needs

| Quantity | Absolute? | Needs |
|---|---|---|
| T, OD (ND, lens, cuvettes) | **yes, already** | the same E/G/geometry for W and S; linearity; stray light below the measured T |
| R | relative to the white standard; absolute if R_std(λ) is known | a characterised white (PTFE ≈ 0.97–0.99 in VIS, inferred; or the CR30's calibration tile values if the owner can read them) |
| Emissive SPD shape | relative | K(λ) from a known source (§3) |
| Radiometric (W/m²/nm) | no | a calibrated irradiance standard lamp and fixed input geometry: out of scope |

## 2. Wavelength calibration

### 2.1 Model

| Option | Form | For | Against |
|---|---|---|---|
| Linear | λ = a + b·x | 2 lines enough | grating + camera lens is slightly non-linear across 1280 px (inferred) |
| **Centred polynomial, degree 2** | λ = a + b·u + c·u², u = (x − x̄)/s | robust with 4–6 lines; standard practice | extrapolation beyond the lines drifts |
| Polynomial degree 3 | + d·u³ | absorbs lens distortion | needs ≥ 6 well-spread lines or it overfits |
| **Grating equation** | mλ = d(sin α + sin β), β = β₀ + atan((x − x₀)·p/f) | 3–4 physical parameters, extrapolates sensibly | needs d (lines/mm, owner question) and a good f estimate |
| Inverse Cauchy (today's code) | 1/λ² = poly(x) | for prisms | wrong family for a grating (#21) |

**Recommendation:**
- degree 2 by default;
- degree 3 only if its leave-one-out (LOO) max error is lower;
- the grating model once lines/mm is known, used mainly to sanity-check extrapolation beyond the outermost lines;
- one implementation for all three (#21).

### 2.2 Lines

**Hg I, air wavelengths** (reported, NIST "Strong Lines of Mercury"): 404.6563, 435.8328, 546.0735, 576.9598, 579.0663 nm. Also 365.0153 nm (UV; only if the optics pass it).

| Source | Lines | Notes |
|---|---|---|
| **Hg CFL** | 404.66, 435.83, 546.07, 576.96/579.07 (Hg) + phosphor lines ≈ 487.7, 542.4, 611.6 nm (Tb³⁺/Eu³⁺; reported widely, **not** NIST values; use only as weak anchors with ±0.5 nm `#verify`) | the 577/579 pair also checks resolution (#29) |
| **Neon lamp** (indicator glow) | red cluster 585.25, 588.19, 594.48, 614.31, 640.22, 650.65, 692.95, 703.24 nm (from memory, `#verify` against NIST ASD) | fills 580–705 nm where Hg has nothing |
| **Lasers** | DPSS 532 nm (narrow, good); diode 405/650 nm (±2–10 nm, poor anchors) | lasers only as checks, unless the specific laser is characterised |

Only line sources go into the fit (#27). A broadband source never does.

### 2.3 Peak finding

1. Subtract the background (dark, or a local baseline).
2. Find local maxima above k·σ_noise with a minimum separation.
3. Refine each to sub-pixel by one of:
   - **centroid** over pixels above half maximum (robust, fast);
   - **3-point Gaussian** (a parabola on log intensity at the peak and its neighbours, closed form);
   - least-squares Gaussian fit for blended lines (577/579).
4. Store float pixel positions (#25).
5. Match peaks to lines by the known pattern (Hg 577/579 doublet + 546 brightest + 436/405): exact pattern matching, not Hough voting over synthetic points (#3).

### 2.4 Report and gate

Shown and saved after every fit:
- per line: λ_ref, x, λ_fit, residual;
- RMS;
- LOO max;
- the span covered;
- model and degree;
- Hg 546 FWHM in nm (#29).

**Pass (proposal, inferred from ~0.3 nm/px dispersion):**
- ≥ 4 lines spanning ≥ 60 % of the axis;
- RMS ≤ 0.3 nm;
- max residual ≤ 0.6 nm;
- LOO max ≤ 1.0 nm;
- the axis monotonic over the full sensor (fixing the guard, #9).

A fit that fails can't be saved over a passing one without an explicit override, which is logged.

### 2.5 Storage and recalibration

- **Stored with each calibration:** coefficients, model, lines used, residuals, sensor id, sensor mode (W×H, bit depth, binning), flip/rotation, ROI y-centre and height, fibre/slit profile id, temperature if known, date, app version.
- **Loading refuses** a calibration whose geometry differs: "uncalibrated: geometry changed (1280×800 → 1280×720)". It never silently applies a mismatched one (#11, #26).
- **When to recalibrate:**
  - any geometry or fibre change;
  - a mechanical knock;
  - a **session-start drift check** of more than 0.3 nm on Hg 546 (one-click "verify": measure, compare, offer recalibration).

## 3. Intensity and spectral-response calibration

| Item | Method | Recommendation |
|---|---|---|
| **Spectral response K(λ)** | measure a halogen lamp (DC, warmed up 15 min) of known or assumed CCT (2800–3200 K); K = (S − D)/Planck(λ, T) normalised at 560 nm. A tungsten filament isn't a perfect blackbody (emissivity falls slowly with λ in VIS), so the shape error is a gentle tilt (inferred) | yes, used **only** in emissive mode; tagged with the wavelength-calibration hash and the profile (#26). The built-in sensor curve stays a fallback, labelled as such |
| **Linearity** | exposure sweep on a stable source at fixed G: (S − D)/E should be flat until saturation; also a two-lamp / aperture check | one-off per profile; stored as the usable count range [D + 50σ, 0.9·FS] |
| **Saturation** | per column, count raw strip pixels ≥ FS − margin before averaging; any → that column flagged and the capture gated (references and calibration refuse saturated data) (#18) | yes |
| **Auto-exposure** | drive E from the **peak raw pixel** (target 70–80 % FS), never from the extracted average; locked while references are active | yes |
| **HDR / bracketing** | exposures E₁ < E₂ < E₃ (×4–8 steps), each with its own dark; merge per pixel: S_hdr = Σ wᵢ (Sᵢ − Dᵢ)/Eᵢ over unsaturated i, with wᵢ ∝ (Sᵢ − Dᵢ) (photon-noise weighting) | yes, for OD ≥ 2 (#23); needs linearity first |
| **Stray light** | a quick floor: a long-pass filter (e.g. 500 nm cut-on) in front of the white source; signal below the cut-on is stray light as a fraction of in-band. Full method: the NIST stray-light matrix (Zong et al., Appl. Opt. 45(6), 2006, reported to reduce stray-light errors by 1–2 orders of magnitude using monochromatic lasers) | the floor now (it limits measurable OD); the matrix later if the owner has 3+ lasers across the band |

**Measurable OD** (inferred): with a 10-bit sensor, one exposure covers ~2.5–3 decades above the dark noise. OD 3 needs bracketing **and** stray light below 10⁻³ of in-band. The quick floor tells the owner where the ceiling is.

## 4. Capture and modes; traces

| Mode | Definition | Output |
|---|---|---|
| Live | latest frame, display-only processing | not stored |
| **Single** | one frame | trace (N = 1) |
| **Average** | N frames (explicit N, default 16), auto-freeze at N, reset on E/G/lamp change | trace: mean + SD + N |
| **Accumulate** | running mean + N until stopped (not a raw sum, #8) | trace: mean + SD + N |
| **Peak hold** | per-pixel max over time (flashes, transients); flagged as non-quantitative | trace (max) |
| **Time series / waterfall** | per-frame band means or full spectra at a set interval, each row with timestamp + E/G (#19, #36) | table + waterfall image |
| **Triggered** | capture starts on a threshold crossing in a band (flash, LED pulse) or an external GPIO edge; pre-trigger ring buffer | trace or short series |

**Traces:**
- **What a trace is:** a named, frozen, immutable spectrum. It carries mean, SD, N, E, G, lamp state, calibration hash, profile, references used, time, and the mode.
- **Operations:** overlay (up to ~6, colour-coded), ratio (A/B → T), difference, OD, smoothing for display only.
- **Derived traces** record their parents' ids.
- **Saves** are auto-named with a timestamp and milliseconds, with no modal dialogs (#33, #41).

**Export:**
- **CSV:** one row per pixel; columns `pixel` (sensor pixel, #41), `wavelength_nm`, `counts_mean`, `counts_sd`, `T`, `T_sd`, `A`, `A_sd`; a `#`-prefixed metadata header.
- **A JSON sidecar** with the full metadata and the calibration.
- **Later** the EasyRobot `types/spectrometer` proto as the wire and archive form, extended with the fields above (#35).

## 5. Owner use cases as procedures

### 5.1 Colour: reflected and transmitted (absorbed)

**Procedure (reflectance):**
1. **Geometry:** a fixed 0°/45° or 45°/0° fixture (the light at 45° to the surface, collection at 0°), so specular reflection is excluded.
2. **Dark:** the lamp off, at the same E/G.
3. **White:** a white standard in place (PTFE puck, or the CR30's white tile), N = 32.
4. **Sample:** N = 32, re-seated 3×.
5. **R(λ)** = R_std(λ) · (S − D)/(W − D). R_std = 1 unless a characterised standard is used.
6. **Colour:**
   - XYZ = k Σ R(λ) S_ill(λ) x̄ȳz̄(λ) Δλ, at 5 nm steps from 380 to 780 nm (CIE 15:2018 practice; ASTM E308 gives weighting tables), with k normalising Y_white = 100;
   - illuminant and observer selectable (D65 or D50; 2° or 10°);
   - then Lab, and ΔE00 (CIEDE2000, checked against the Sharma–Wu–Dalal 2005 test data, reported).
7. **Check against the CR30:**
   - the same patches (≥ 10, e.g. a colour checker);
   - the CR30's geometry and mode (SCI/SCE) and illuminant/observer are owner facts `#verify`;
   - target mean ΔE00 ≤ 2, max ≤ 4 (proposal).
   - Systematic offsets point to the geometry, the white standard or the 700–780 nm cut-off (the IR-cut edge at ~700–720 nm truncates the red tail of x̄; observed in the SPEC-1 optics notes).

**Transmitted colour (filters, liquids):** the same with T(λ) and a cuvette or filter holder; the colour of the transmitted illuminant.

### 5.2 How a lens affects a spectrum

**The trap:** a lens changes the **geometry** (focus, NA) as well as the spectrum, so a naive (with lens)/(without lens) ratio mixes coupling changes with absorption.

**Procedure:**
1. **Collimated beam** from the source; an aperture stop fixed before the lens; the lens in the collimated path; the collection fibre far enough (or behind a diffuser) that its coupling doesn't depend on the lens focus.
2. W (no lens), then S (lens in), at the same E/G, N = 32; re-seat 3×.
3. **Outputs:**
   - **T(λ) shape** normalised at 550 nm (absolute level unreliable unless coupling is controlled);
   - the band slope (blue/red ratio);
   - **T applied to D65:** Δxy, ΔCCT and Duv of the transmitted light, plus Δa*b* (#24).
4. **Pass check:** with the lens replaced by a clear flat window, T should be flat within 1 % (shape), which validates the geometry.

### 5.3 ND attenuation and slight coloration

1. W (no filter) at E_w; S (filter) at the **same E/G if OD ≤ 2**, otherwise bracketed HDR with the linearity profile.
2. **OD(λ)** = −log₁₀ T, with σ_OD per pixel (§1.2) and the stray-light ceiling shown as a shaded "unmeasurable above OD x" band.
3. **Outputs:**
   - OD at 450, 550 and 650 nm;
   - **band-mean OD** over 420–680 nm;
   - **flatness**: max − min OD over the band;
   - **coloration**: the chromaticity shift of transmitted D65, Δu′v′ (and ΔE00 at equal Y).
4. **Pass check:** two stacked filters should give OD_A + OD_B within the combined uncertainty (additivity), a cheap self-check of linearity and stray light.

## 6. Pure-Go port shape

| Topic | Options | Recommendation |
|---|---|---|
| **Camera** | (a) pure-Go V4L2 via `golang.org/x/sys/unix` ioctls on the unicam node + sensor subdev (raw Y10); (b) libcamera via cgo; (c) `libcamera-vid` subprocess piping raw frames | **(a)**, gated by SPEC-1's spikes S1–S3 (sensor mode, raw capture, exposure latency) (#31); (c) as the fallback if the subdev controls fight us |
| **UI** | (a) **web UI** served by the binary (HTTP + WebSocket, canvas plot), any phone/laptop as the touch screen; (b) a software rasteriser to `/dev/fb0`/DRM + evdev touch; (c) both | **(a) first:** no rasteriser or touch stack to write; large touch targets come free; the Mac rig uses the same UI. (b) later only if the owner wants a screen on the box (#33). The owner decides |
| **Config** | TOML (today), YAML, JSON | **TOML** for continuity with the Python app's files; a pure-Go TOML library is a download needing approval, or JSON via the EasyRobot marshallers with no new dependency. The owner decides; atomic write (temp + fsync + rename) either way (#38) |
| **Module location** | (a) `EasyRobot/cmd/spectrometer` in the root module (pulls gocv via `EasyRobot/go.mod`, observed by SPEC-1); (b) **its own Go module inside EasyRobot** (as `x/knowledge` is); (c) a new repository | **(b)**: no gocv in the dependency graph, still next to the reused packages. Move the CR30 driver from `cmd/spectrometer/internal/acquirer` to a shared `x/devices/cr30` (fixing its button-mode averaging bug, #35) |
| **Reuse** | CR30 driver, readers/writers, config loader, `types/spectrometer` proto | yes, per #35; drop the gocv code, the contour detector, the Catmull-Rom calibration and the misaligned SG filter |
| **Concurrency** | one producer goroutine tagging each frame with its actual E/G; consumers per mode; redraw on new frames only (#36) | yes |
| **Mac rig** | raw Gray16 frames or extracted spectra over TCP + a control channel (#34) | the same binary in "remote camera" mode later |
| **Tests** | **golden raw frames** recorded once from the rig (dark, white, Hg CFL, neon, halogen, an ND filter, a colour patch) with the expected outputs computed by the fixed Python app (after tier-1 fixes) and checked by hand; Go must match within tolerance (wavelengths ±0.05 nm, T ±0.1 %) | yes; small fixtures committed with the Go module (they are test assets, not evidence), larger captures under `~/projects-mb/_data/spectrometer/` |

## 7. Optics: TOSLINK vs glass fibre, slit and grating, the box

| Property | TOSLINK (PMMA POF) | Silica multimode (SMA905) |
|---|---|---|
| Core / NA | ~1 mm / 0.5 | 200–600 µm / 0.22 (typical spectroscopy patch cords) |
| Etendue vs TOSLINK | 1 | 600 µm: 1/14; 400 µm: 1/31; 200 µm: 1/124 (computed in SPEC-1 optics.md) |
| Transmission | good 500–680 nm; poor in UV; length-dependent loss above ~700–800 nm (owner measured) | **high-OH:** UV–VIS (to ~200 nm), OH bands in the NIR; **low-OH:** VIS–NIR |
| Mechanics | tolerant (1 mm core, printed guides suffice) | needs metal SMA905 bulkheads and centring; printed tolerances too loose for small cores (owner post) |
| Use here | VIS transmission/reflectance with the white LED | UV/fluorescence (the owner's UV work), and wherever stray light from high NA hurts |

**Resolution:**
- The entrance aperture imaged on the sensor sets bandpass: at ~0.34 nm/px, a 1 mm core imaged 1:1 would be ~110 nm wide, unusable.
- The owner resolves Hg lines sharply, so **the spectroscope's slit sets resolution today**, not the fibre (SPEC-1).
- Keep a physical slit narrower than any core and let the fibre fill it. Measure Hg 546 FWHM and the 577/579 split after any change (#29).

**Grating:**
- lines/mm, slit width and the camera's focal length set dispersion and range (owner questions);
- second order overlaps above ~800 nm;
- with the IR-cut filter removed, an **order-sorting long-pass** (e.g. a 450–500 nm cut-on for the 800+ nm range) is needed.

**Box changes:**
1. **SMA905 bulkheads** at the spectroscope input and the illumination output (TOSLINK adapters kept as an insert).
2. **Illumination coupler** redesigned for NA ≤ 0.22 with spot ≤ core (today about NA 0.32–0.38 into 1 mm, inferred in SPEC-1), e.g. an ~11 mm FL lens for a 4.5 mm beam.
3. **Baffles and black flocking** between slit, grating and camera lens; an aperture stop. This lowers stray light, which caps measurable OD (§3).
4. **A camera holder at the measured 20–22°** off the barrel axis.
5. **A filter slot** for order-sorting / long-pass checks.
6. Optional: a **reference channel** (bifurcated fibre to a second ROI) for lamp drift (#48).
7. **The lamp at DC** (a constant-current driver) or ≥ 20 kHz PWM (#28).

## Knowledge map

| Quadrant | Item | Next step, owner |
|---|---|---|
| Known knowns | SPEC-1's 48 items; the chain's bugs; the OV9281 10-bit sensor; grating build; Hg/Ne line lists; stray-light and colorimetry methods | — |
| Known unknowns | Grating lines/mm, slit width, OV9281 module and IR-cut state, sensor modes under unicam | owner answers (O-008 list); spikes S1–S3 |
| Known unknowns | The CR30 model, geometry (SCI/SCE), illuminant/observer and white-tile values | owner |
| Known unknowns | Whether a halogen lamp (DC) and a neon lamp are on hand | owner |
| Unknown knowns | Whether "absorbed colour" means transmission through filters/liquids or something else | owner confirms §5.1 |
| Unknown unknowns | How much stray light the printed box has (it sets the OD ceiling) | the quick floor measurement (§3) on the rig |

## Decisions

| # | Decision | For | Recommendation |
|---|---|---|---|
| 1 | Measurement chain §1.1 for all ratio modes: fixed E/G, N-frame means in native counts, references with snapshots, no sensitivity correction or normalisation or clipping before ratios; uncertainty per pixel and re-seat SD | Leader → product | Yes |
| 2 | Wavelength calibration: measured sub-pixel centroids of Hg/Ne lines, centred polynomial degree 2 (3 if LOO improves; grating model once lines/mm are known), residual report and pass gate (§2.4), geometry-tagged storage, session drift check on Hg 546 | Leader → product | Yes |
| 3 | Spectral response from a DC halogen lamp as a blackbody, used only for emissive SPD; linearity profile; per-pixel saturation gate; peak-pixel auto-exposure; HDR bracketing for OD ≥ 2; a stray-light floor measurement now, the NIST matrix later | Leader → product | Yes |
| 4 | Modes as in §4 with traces as first-class objects; CSV + JSON sidecar export (proto later) | Leader → product, ux | Yes |
| 5 | Use cases as guided procedures (§5) with pass checks: CR30 comparison (mean ΔE00 ≤ 2), clear-window flatness for lenses, ND additivity | owner (targets), product | Yes; the owner confirms the CR30 settings and targets |
| 6 | Go port: pure Go (`CGO_ENABLED=0`), V4L2 via `x/sys/unix` after spikes S1–S3, its own Go module inside EasyRobot, CR30 driver moved to `x/devices/cr30`, golden-frame tests | Leader, owner | Yes |
| 7 | UI: web UI first; framebuffer touch UI only if wanted on the box | **owner** | Web first |
| 8 | Config: TOML (needs a library download) or JSON via the EasyRobot marshallers | **owner** | TOML for continuity, if the download is approved |
| 9 | Optics: keep TOSLINK for VIS; add high-OH 400–600 µm NA 0.22 SMA905 silica for UV/fluorescence; box changes 1–7 (§7) | **owner** (purchases, printing) | Yes |
| 10 | Calibration sources to have on the bench: an Hg CFL (have), a neon indicator lamp, a DC halogen lamp, a 532 nm DPSS laser (optional), a long-pass filter for the stray-light floor | **owner** | Yes |
