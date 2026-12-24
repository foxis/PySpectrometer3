# Calibration analysis — PySpectrometer3 (HEAD `845c232`)

Scope: wavelength calibration, spectral-response (sensitivity / "CRR") calibration, dark/white references, auto exposure/gain as it affects reference validity, tests, and a numerical correctness review. Static reading only. I didn't run the app or its tests. Three stdlib-only replay scripts check the fit model numerically: `cauchy_vs_linear.py`, `production_like.py` and `manual_hg.py`, kept in a local working folder and not in this repo. Their numbers are tagged **[SIM]**. They replay the production arithmetic on ideal data; they are not measurements.

Paths are relative to the repo root. `[INFERENCE]` marks claims I reasoned out but didn't read directly in code.

---

## 0. Top findings (severity first)

| # | Finding | Severity | Evidence |
|---|---|---|---|
| F1 | The sensitivity (S) correction runs *after* dark/white correction, so the transmission/reflectance ratio gets divided by the sensor curve. It is also **renormalised to peak = 1 every frame**. Absolute T (ND attenuation) is destroyed and R/T shape is distorted. S is on by default outside calibration mode. | **High** (breaks ND filter and colour use cases) | `src/pyspectrometer/spectrometer.py:208-220`, `src/pyspectrometer/processing/sensitivity_correction.py:148-180`, `src/pyspectrometer/core/mode_context.py:94`, `src/pyspectrometer/modes/measurement.py:501-511`, `src/pyspectrometer/modes/colorscience.py:352`, `src/pyspectrometer/modes/colorscience.py:847-853` |
| F2 | Auto-calibration never uses the measured line positions as calibration points. It finds a best **straight line** λ=m·px+c, then writes synthetic points `(round((λ_ref−c)/m), λ_ref)` plus anchors at px 0 and N−1. Those are then refit with an inverse-Cauchy model, which cannot represent a straight line: **[SIM] up to ≈27 nm error over a 380–780 nm / 1280 px axis** (≈11 nm over 400–700, ≈2 nm over 450–650). | **High** | `src/pyspectrometer/processing/calibration/hough_matching.py:383-397`, `src/pyspectrometer/processing/auto_calibrator.py:82-83`, `src/pyspectrometer/core/calibration.py:366-367`, `src/pyspectrometer/core/calibration.py:400-403` |
| F3 | The monotonicity guard is effectively off. The default tolerance is 0.5 nm **per pixel step**, which exceeds the dispersion (~0.3 nm/px). A Cauchy curve that turns around is accepted. **[SIM] 4 Hg lines (manual assist) → in-range ≤2.3 nm, but px 1279 maps to ~524 nm instead of 780 nm.** | **High** | `src/pyspectrometer/config.py:456-459`, `src/pyspectrometer/core/calibration.py:417-423` |
| F4 | There is no quality report. The status is hard-coded "OK"/"Cauchy (prism)", `order` is hard-coded 3, and `r_squared` is computed but unused. No residuals, RMS, or extrapolation warning. | **High** (silent bad calibrations) | `src/pyspectrometer/core/calibration.py:32-49`, `src/pyspectrometer/core/calibration.py:371-377`, `src/pyspectrometer/display/renderer.py:1455` |
| F5 | In Acc mode, a dark captured while Acc is on is an **N-frame sum**, but it is subtracted **per frame**, so dark is over-subtracted. White and sample have different, ever-growing frame counts. Accumulators are never reset when a reference is captured. | **High** (Acc + refs) | `src/pyspectrometer/modes/base.py:434-475`, `src/pyspectrometer/modes/measurement.py:186-191`, `src/pyspectrometer/modes/measurement.py:496-505` |
| F6 | Dark/white are not tied to exposure/gain. Nothing invalidates or warns on E/G/AE changes, and the only stored metadata is an acquisition label. | **High** for ND/lens comparisons | `src/pyspectrometer/modes/measurement.py:65-67`, `src/pyspectrometer/modes/measurement.py:186-212`, `src/pyspectrometer/modes/measurement.py:237-241`, `src/pyspectrometer/core/mode_context.py:92-93` |
| F7 | Rotation, Y-centre, horizontal flip, or a frame-width change silently invalidate the pixel→nm map. Rotation is about the **frame centre**, so the extracted row's x-axis shifts by ≈ −sinθ·(y_c−h/2). | **Medium** | `src/pyspectrometer/processing/spectrum_transform.py:177-201`, `src/pyspectrometer/modes/calibration.py:341-353`, `src/pyspectrometer/modes/calibration.py:508-522`, `src/pyspectrometer/spectrometer.py:79-80` |
| F8 | No sub-pixel peak refinement anywhere, and calibration pixels are stored as `int`. | **Medium** | `src/pyspectrometer/processing/peak_detection.py:56-62`, `src/pyspectrometer/processing/peak_detection.py:159-176`, `src/pyspectrometer/config.py:450` |
| F9 | CRR with line references (Hg/FL/LED, which the README recommends) gives full weight to interior pixels where the reference is ≈0. The resulting ratio is noise. | **Medium** | `src/pyspectrometer/processing/sensitivity_curve_fit.py:24-27`, `src/pyspectrometer/processing/sensitivity_curve_fit.py:80-87`, `src/pyspectrometer/processing/sensitivity_curve_fit.py:111-112`, `README.md:54` |
| F10 | Clipping to ≥0 and to ≤1 before averaging or ratioing biases low signals upward and T≈1 downward. T>1 can't be represented. | **Medium** | `src/pyspectrometer/processing/reference_correction.py:9`, `src/pyspectrometer/processing/reference_correction.py:27`, `src/pyspectrometer/processing/reference_correction.py:47`, `src/pyspectrometer/processing/extraction.py:178`, `src/pyspectrometer/processing/extraction.py:193` |

---

## 1. Calibration data flow

```mermaid
flowchart TD
  F[Camera frame uint16 0..65535] --> R["rotate about frame centre<br/>spectrum_transform.apply_forward_transform"]
  R --> X["extract (weighted-sum default)<br/>minus top/bottom strip bias, clip >=0, /65535"]
  X --> A["Calibration mode: accumulate (Avg/Acc/Max)<br/>spectrometer.py:200-205"]
  A --> P["pipeline: normalization, savgol(off), PeakDetector<br/>bootstrap.py:101"]
  P --> LD[ctx.last_data.intensity]
  LD --> CAL{CAL button}
  CAL -->|"markers MkrM/MkrR equal count >=4"| MAN["pairs zip(marker_lines, wl[ref_marker])<br/>modes/calibration.py:410-419"]
  CAL -->|else| AUTO["auto_calibrator.calibrate"]
  AUTO --> EXT["extract_extremums meas (pixels) + ref SPD (300-780 nm, 500 pts)"]
  EXT --> RANSAC["2-anchor RANSAC over (m,c), Gaussian score, L-BFGS refine<br/>hough_matching.py:249-381"]
  RANSAC --> SYN["synthetic points: (round((lambda_ref-c)/m), lambda_ref) + (0,lambda0),(N-1,lambdaN)<br/>hough_matching.py:385-397"]
  AUTO -->|"<4 points"| CORR["correlation fallback, cubic, 5 fixed pixels<br/>auto_calibrator.py:88-154"]
  SYN --> RECAL
  CORR --> RECAL
  MAN --> RECAL["Calibration.recalibrate (in memory)<br/>core/calibration.py:315-341"]
  RECAL --> FIT["inverse-Cauchy 1/lambda^2 = poly2(px)<br/>fallback PCHIP / linear+slope extrapolation"]
  FIT --> WL["wavelengths[0..width-1]"]
  RECAL -->|Save| TOML["[calibration] cal_pixels (int), cal_wavelengths,<br/>rotation_angle, spectrum_y_center, perpendicular_width"]
  TOML -->|startup load| FIT
  WL --> USE["SpectrumData.wavelengths; sensitivity interp; graticule; CSV export"]
  WL --> CRR["CRR: measured/ref ratio -> [sensitivity] custom_wavelengths/values"]
```

The stored artefact is the **point list**, not the model. The full wavelength array is re-derived on every load with the current code (`src/pyspectrometer/core/calibration.py:144-170`).

---

## 2. Wavelength calibration

### 2.1 Entry points

| Path | Code | Notes |
|---|---|---|
| Live CAL (auto) | `src/pyspectrometer/modes/calibration.py:355-396` → preview → `src/pyspectrometer/modes/calibration.py:398-442` | Shows a preview overlay; the fit runs when the preview is dismissed. The preview input is `ctx.last_data.intensity` (post-pipeline, so a "log" normalisation would distort it), or the pre-sensitivity copy when S is on (`src/pyspectrometer/modes/calibration.py:371-379`). **But** on dismiss, the fit input is re-S-corrected and renormalised when S is on (`src/pyspectrometer/modes/calibration.py:406-408`), so the fit does not see the pre-sensitivity data. |
| Live CAL (manual assist, MkrM/MkrR) | `src/pyspectrometer/modes/calibration.py:250-254`, `src/pyspectrometer/modes/calibration.py:410-419` | Used when measured and reference marker counts are equal and ≥4. Max 10 markers (`src/pyspectrometer/display/renderer.py:609`). |
| Reset to linear 300–780 | `src/pyspectrometer/modes/calibration.py:444-452` | 5 points, linear. |
| Save / Load | `src/pyspectrometer/modes/calibration.py:454-472`, `src/pyspectrometer/modes/calibration.py:498-506` | Save writes the wavelength points, then the extraction params (2 writes). Load's `if ctx.calibration.load():` is always truthy because a dataclass is returned, so the "Failed" branch is unreachable (`src/pyspectrometer/core/calibration.py:144`). |
| CLI `fit_csv [--save]` | `src/pyspectrometer/cli.py:133-185` | FL12 only. `--save` writes the points directly and skips `_validate_cal_points` (`src/pyspectrometer/cli.py:176-180`). |
| CSV viewer cal | `src/pyspectrometer/csv_viewer/calibration.py:85-162`, `src/pyspectrometer/csv_viewer/mode.py:349-358`, `src/pyspectrometer/csv_viewer/mode.py:606-614` | Auto points plus right-click manual pairs; can save to the main config. |
| Legacy file IO | `src/pyspectrometer/core/calibration_io.py:19-106` | **Dead code**: no importer anywhere in `src/` (grep). ARCHITECTURE still documents it (`docs/ARCHITECTURE.md:356`, `docs/ARCHITECTURE.md:414`). |

### 2.2 Reference sources and data

| Source button | SPD used for auto-cal | Line list (`peaks`, used by preview / CSV-viewer only) | Notes |
|---|---|---|---|
| Hg | Synthetic: 5 Gaussian lines, FWHM 1.5 nm (`src/pyspectrometer/data/reference_spectra.py:269-284`) | 404.66, 435.84, 546.07, 576.96, 579.07 (`src/pyspectrometer/data/reference_spectra.py:92-98`) | Omits 365.0 / 312.6 / 407.8 nm. `data/low_pressure_mercury_lamp.csv` (13 lines incl. 365.0, 407.8) is used only by the overlay manager (`src/pyspectrometer/core/reference_spectrum.py:111-160`), not by calibration. The 1.5 nm FWHM resolves the 577/579 doublet, which the instrument likely blends `[INFERENCE]`. |
| FL1/2/3/12 | `data/reference/CIE_illum_FLs_1nm.csv` columns 1/2/3/12 (`src/pyspectrometer/data/reference_loader.py:18-24`) | `FL_LINES` 404.66…629 (`src/pyspectrometer/data/reference_spectra.py:101-111`) | The 1 nm table has lines at integer nm (e.g. FL12 max at 546, 610, 614 nm, read from the CSV). Phosphor peaks (Tb/Eu) are lamp-specific; only the Hg lines are physical constants. |
| D65 | `data/reference/CIE_D65_6500K_daylight.csv` | Fraunhofer-ish markers (`src/pyspectrometer/data/reference_spectra.py:114-120`) | A continuum; unsuitable for wavelength cal. |
| A, Xe | Planck 2856 K / 6000 K (`src/pyspectrometer/data/reference_spectra.py:242-252`, `src/pyspectrometer/data/reference_spectra.py:310-315`) | Broad "UI markers" (`src/pyspectrometer/data/reference_spectra.py:122-138`) | No features, but still offered for wavelength CAL (`src/pyspectrometer/modes/calibration.py:79-91`). `CIE_std_illum_A_1nm.csv` is not mapped in `_FILE_SOURCE_MAP`. |
| LED1–3 | colour-science `LED-B1..B3` (`src/pyspectrometer/data/reference_spectra.py:78-88`, `src/pyspectrometer/data/reference_spectra.py:317-319`) | 450/550/630 (`src/pyspectrometer/data/reference_spectra.py:141-145`) | Broad phosphor; a weak wavelength reference. |

- All references are interpolated with `np.interp` edge-hold. FL data starts at 380 nm, so 300–380 nm is a flat plateau (`src/pyspectrometer/data/reference_loader.py:89-96`, `src/pyspectrometer/data/reference_spectra.py:29-34`).
- CSV search dirs are relative to the **CWD** (`src/pyspectrometer/data/reference_paths.py:18-34`, `src/pyspectrometer/config.py:484-486`). Running from another directory silently falls back to colour-science.
- `modes/calibration.py:429` calls `get_reference_spectrum` without the context `file_loader`; line 693 passes it. Inconsistent.

### 2.3 Peak detection

- Peaks: `scipy.signal.find_peaks` with prominence 0.5 % of range, `distance=8` (`src/pyspectrometer/processing/peak_detection.py:140-176`). Dips: prominence 8 %, valley-only filter (`src/pyspectrometer/processing/peak_detection.py:179-224`). The two are merged, ranked by **prominence/width ("sharpness")**, and the top N are kept (`src/pyspectrometer/processing/peak_detection.py:258-306`). Auto-cal uses N=30 (`src/pyspectrometer/processing/auto_calibrator.py:24`).
- **Sub-pixel refinement: none.** Indices are integer scipy outputs. There is no centroid, parabolic, or Gaussian fit in any peak path; grep for centroid/parabol/subpixel finds only the Gaussian *extraction* method (`src/pyspectrometer/processing/extraction.py:300-363`).
- **Saturation**: not checked. Flat-topped saturated lines go through the weighted-sum fallback to `max` (`src/pyspectrometer/processing/extraction.py:290-296`). `find_peaks` picks the plateau midpoint `[INFERENCE: scipy behaviour]`. `ctx.last_raw_extraction_max` is available (`src/pyspectrometer/spectrometer.py:188`) but calibration never consults it.
- The old "peaks drawn at x=0" bug (`docs/CALIBRATION_PEAK_X0_INVESTIGATION.md:5`) **is fixed**: `index=idx` (`src/pyspectrometer/processing/peak_detection.py:292-305`). That doc's line numbers and the "calibration uses correlation" statement are stale.

### 2.4 Peak↔reference matching (`calibrate_spectrum_anchors`)

Despite the file name `hough_matching.py`, there is no Hough accumulator. The `score_grid` is a 1×1 mock (`src/pyspectrometer/processing/calibration/hough_matching.py:435-438`). The algorithm:
1. Take the top-K=18 most prominent features from each side. For every same-type pair (i,j)×(a,b), derive m=Δλ/Δpx and c. Keep only **0.15 ≤ m ≤ 0.70 nm/px** and **200 ≤ c ≤ 500 nm** (`src/pyspectrometer/processing/calibration/hough_matching.py:258-261`, `src/pyspectrometer/processing/calibration/hough_matching.py:312-330`). Positive slope only, so a mirrored spectrum needs the "Mir" flip.
2. Score every candidate with a Gaussian-in-nm score: best match + coverage + local triplet structure − penalty. Reference features outside the proposed range are masked (`src/pyspectrometer/processing/calibration/hough_matching.py:138-246`).
3. Refine the top 20 with L-BFGS-B at σ=4 nm, then the top 5 at σ=2.5 nm (`src/pyspectrometer/processing/calibration/hough_matching.py:344-381`).
4. **Cal points are synthesised from the line**, one per reference feature in range, plus anchors at px 0 and N−1 (`src/pyspectrometer/processing/calibration/hough_matching.py:385-397`). The docstring says this "avoids local kinks" (`src/pyspectrometer/processing/calibration/hough_matching.py:385-386`). The consequence: measured pixel positions never enter the fit, so nonlinearity (prism, grating, lens distortion) cannot be captured.
5. A linear-vs-Cauchy choice is made (`src/pyspectrometer/processing/calibration/hough_matching.py:405-416`), but `auto_calibrator` returns only `cal_points` (`src/pyspectrometer/processing/auto_calibrator.py:82-83`), and `core.Calibration` always tries Cauchy first (`src/pyspectrometer/core/calibration.py:366-367`). The choice is discarded.
6. Fallback when there are fewer than 4 points: cubic correlation optimisation with c0 bounded to 250–450 nm and fixed points at 0, n/4, n/2, 3n/4, n−1 (`src/pyspectrometer/processing/auto_calibrator.py:88-154`).

### 2.5 Fit model (README claims "4-point minimum — 3rd order polynomial", `README.md:47`)

**The claim is false.** The production model is an inverse Cauchy, `1/λ²[µm⁻²] = poly_deg(px)` with `deg = min(2, n−1)` (`src/pyspectrometer/core/calibration.py:390-416`), evaluated over the full pixel range. Fallbacks:
- Cal points not strictly monotonic → `np.interp` without extrapolation (`src/pyspectrometer/core/calibration.py:360-365`).
- Cauchy goes non-positive or non-monotonic → PCHIP inside the range plus linear slope extrapolation outside it, or linear-only (`src/pyspectrometer/core/calibration.py:446-478`).

`order` is reported as 3 regardless (`src/pyspectrometer/core/calibration.py:372`), and the label "Cauchy (prism)" is shown even when PCHIP or linear was used (`src/pyspectrometer/core/calibration.py:44-49`). A second, divergent Cauchy implementation lives in `src/pyspectrometer/processing/calibration/cauchy_fit.py:16-57`. It uses strict monotonicity, plus a 200–1100 nm sanity check, and rejects decreasing axes.

Conditioning: `np.polyfit` deg 2 over px ≤ 1279 is fine in double precision (polyfit column-scales internally `[INFERENCE: numpy implementation]`). The model choice is the problem, not conditioning:

| [SIM] case (ideal linear dispersion, 1280 px) | max \|λ error\| | Script |
|---|---|---|
| Auto-cal style: FL-like features + anchors, 380–780 nm | 26.8 nm (accepted: min step −0.035 nm/px < 0.5 tol) | `production_like.py` |
| same, 400–700 nm | 10.8 nm | `production_like.py` |
| same, 450–650 nm | 2.3 nm | `production_like.py` |
| Manual 4 Hg lines (405–577), no anchors | ≤2.3 nm in range; **−256 nm at px 1279** (accepted) | `manual_hg.py` |

Cauchy is a reasonable *prism* model (`docs/ARCHITECTURE.md:30`). For a **grating**, which the owner is considering, λ(px) is near-linear with a small quadratic/cubic term, and a polynomial in px is the right family `[INFERENCE: grating equation]`. For a prism, the linear RANSAC model in 2.4 is the wrong family instead. Either way, the auto-cal chain is internally inconsistent.

### 2.6 Storage and load

TOML keys under `[calibration]` (`src/pyspectrometer/config.py:210-219`, loaded at `src/pyspectrometer/config.py:282-297`, defaults at `src/pyspectrometer/config.py:441-464`):
- `cal_pixels` (list[int]) and `cal_wavelengths` (list[float])
- `rotation_angle`, `spectrum_y_center`, `perpendicular_width`
- `monotonicity_threshold_nm` (default **0.5**; the adjacent comment says 0.1, `src/pyspectrometer/config.py:456-459`)
- `default_pixels` / `default_wavelengths` = (0, 640, 1280) / (300, 540, 780)

Other storage facts:
- The default config ships with **3** points, but load needs ≥4. A fresh install therefore always hits the `has_errors` path, a 3-point exact Cauchy, and `order=0`, which shows "UNCALIBRATED" (`src/pyspectrometer/core/calibration.py:156-160`, `src/pyspectrometer/core/calibration.py:372`).
- The default file is `~/.config/itohio/spectral/config.toml` (`src/pyspectrometer/config.py:13-15`, `src/pyspectrometer/config.py:50-51`).
- `[extraction]` holds a **second** `rotation_angle`/`spectrum_y_center` (`src/pyspectrometer/config.py:245-247`). The extractor is built from `[extraction]` (`src/pyspectrometer/processing/extractor_params.py:53-60`), then overwritten from `[calibration]` at run (`src/pyspectrometer/spectrometer.py:709-712`). That's two sources of truth.
- **Not stored**: model type, coefficients, residuals, frame width/height/binning, flip state, reference source, lines used, date, temperature.
- Calibration width comes from `config.camera.frame_width` (`src/pyspectrometer/spectrometer.py:79-80`) and is never synced to the real frame width. Mismatches are silently truncated (`src/pyspectrometer/spectrometer.py:222-226`).

### 2.7 Validation present vs missing

| Check | Present? | Evidence |
|---|---|---|
| ≥4 points, ≥100 nm span | Yes (save/recalibrate) | `src/pyspectrometer/core/calibration.py:511-524` |
| Cal points monotonic | Yes (falls back to interp) | `src/pyspectrometer/core/calibration.py:360-365` |
| Fitted axis monotonic | Nominally; tolerance 0.5 nm/px defeats it (F3) | `src/pyspectrometer/core/calibration.py:417-441` |
| Residual per point / RMS | **No** (`r_squared` computed on the fitted points, unused) | `src/pyspectrometer/core/calibration.py:374-377` |
| Extrapolation warning (outside min/max cal px) | **No** | `src/pyspectrometer/core/calibration.py:408-416` |
| Held-out line check, drift/temperature, stray light, resolution (FWHM) spec | **No** | — |
| Saturation of calibration frame | **No** | §2.3 |

### 2.8 Manual point entry

- **Live (MkrM/MkrR).**
  - Markers are integer data indices, kept in **insertion order** (`src/pyspectrometer/display/renderer.py:609-614`).
  - Pairing is `zip(marker_lines, reference_marker_lines)` *before* sorting (`src/pyspectrometer/modes/calibration.py:414-417`), so placing the markers in different orders pairs the wrong lines.
  - The reference wavelength is `wl[p]` on the **current** axis (`src/pyspectrometer/modes/calibration.py:415`). It is quantised to the current pixel grid and can't fall outside the current calibrated range.
  - Snap targets come from `find_peaks` on the reference resampled to the current axis (`src/pyspectrometer/modes/calibration.py:163-174`).
  - A numeric line list (type 546.07) is never offered.
- **CSV viewer.**
  - Manual pairs are merged with the synthetic auto points. A manual pair supersedes auto points only within ±5 px (`src/pyspectrometer/csv_viewer/calibration.py:139-146`).
  - The CSV `Pixel` column is the **row index after `min_wavelength` trimming** (`src/pyspectrometer/export/csv_exporter.py:457-458`, `src/pyspectrometer/export/csv_exporter.py:519-520`), and that trim defaults to 300 nm in measurement/waterfall (`src/pyspectrometer/config.py:488`, `src/pyspectrometer/spectrometer.py:156-160`).
  - So a CSV-viewer calibration built from a measurement CSV and saved to the main config (`src/pyspectrometer/csv_viewer/mode.py:606-614`) is offset by the trimmed pixel count `[INFERENCE]`.
- **Preview ≠ fit.** The preview draws matches from its own scorer (`src/pyspectrometer/display/calibration_preview.py:60-139`, ±35 nm tolerance with linearity/intensity/width weights), not from `calibrate_spectrum_anchors`. What the user approves is not what gets fitted.

### 2.9 Geometry interaction (rotation, auto-centre, flip, resolution)

- Extraction rotates the whole frame about `(w/2, h/2)` with `cv2.warpAffine`, `BORDER_REPLICATE` (`src/pyspectrometer/processing/spectrum_transform.py:177-201`), then samples rows around `spectrum_y_center` (`src/pyspectrometer/processing/extraction.py:273-298`).
- For the extracted row y_c, source x ≈ cx + cosθ·(x−cx) − sinθ·(y_c−h/2) `[INFERENCE: OpenCV rotation-matrix algebra]`. Changing θ or y_c therefore shifts and scales the pixel axis. Example: θ=5° with y_c−h/2=100 px gives 8.7 px ≈ 2.6 nm at 0.3 nm/px.
- LVL (`src/pyspectrometer/modes/calibration.py:341-353`) changes the angle and centre immediately. Save then writes new geometry next to old wavelength points (`src/pyspectrometer/modes/calibration.py:463-467`). There's no prompt to re-calibrate. **Recalibration is required after every LVL** `[INFERENCE]`.
- "Mir" flips the camera and persists the flip, but leaves the calibration untouched (`src/pyspectrometer/modes/calibration.py:508-522`). The axis becomes mirrored. The core fit accepts decreasing axes (`src/pyspectrometer/core/calibration.py:360-362`); auto-cal requires a positive slope (§2.4).
- Changing resolution or binning silently invalidates calibration, since no frame geometry is stored (§2.6).

---

## 3. Intensity / spectral-response calibration

### 3.1 Datasheet curve

- The default is `data/sensor_sensitivity/OV9281_spectral_sensitivity_extracted.csv`, with `silicon_CMOS_spectral_sensitivity.csv` as fallback (`src/pyspectrometer/processing/sensitivity_correction.py:12-14`, `src/pyspectrometer/processing/sensitivity_correction.py:33-64`).
- The OV9281 curve is **digitised from a chart image** by `scripts/extract_sensor_curve.py:1-13` (image `data/sensor_sensitivity/mipi_sensors_spectral_curve.png`). It covers 400–1000 nm, with a 400→425 nm gap in the CSV.
- Outside its range it is clamped to the edge values (`src/pyspectrometer/processing/sensitivity_correction.py:100-124`), so below 400 nm the sensitivity is assumed flat at 0.40.

### 3.2 CRR (user curve)

| Step | Code |
|---|---|
| Input: `ctx.last_intensity_pre_sensitivity` (bias-removed, accumulated if Avg/Acc, no dark frame) vs reference resampled to the current λ axis | `src/pyspectrometer/modes/calibration.py:296-330` |
| raw = m/r; valid = r > 8 % · max(r) | `src/pyspectrometer/processing/sensitivity_curve_fit.py:84-87` |
| Savitzky–Golay (window 21 **pixels**, poly 3) on the *whole* raw ratio, including invalid pixels | `src/pyspectrometer/processing/sensitivity_curve_fit.py:92-103` |
| Scale = median(cmos/smoothed) over valid pixels | `src/pyspectrometer/processing/sensitivity_curve_fit.py:105-109` |
| Weights = 1 from the **first to the last** valid index (interior gaps included), linear fade over ±35 nm, blend with datasheet | `src/pyspectrometer/processing/sensitivity_curve_fit.py:13-53`, `src/pyspectrometer/processing/sensitivity_curve_fit.py:111-113` |
| Store per-pixel `custom_wavelengths`/`custom_values` (~1280 floats) and `calibration_reference` in `[sensitivity]` | `src/pyspectrometer/core/calibration.py:253-274`, `src/pyspectrometer/config.py:259-264`, `src/pyspectrometer/config.py:466-474` |
| Apply: divide by curve/peak, then renormalise the output to its own peak (= 1) | `src/pyspectrometer/processing/sensitivity_correction.py:148-180` |

Issues:
- **F9.** With FL/Hg/LED references, interior pixels between lines have r≈0, giving raw = m/1e-12 (`src/pyspectrometer/processing/sensitivity_curve_fit.py:80-84`), yet they keep weight 1. The README tells users to pick fluorescent/LED (`README.md:54`). Only smooth references (A, a real tungsten lamp) are well-posed.
- The ±35 nm blend matches the README (`README.md:54`) and `fade_nm=35.0` (`src/pyspectrometer/processing/sensitivity_curve_fit.py:65`). The blend joins an *instrument* response (optics + grating + sensor) to a *sensor-only* datasheet curve, so a shape step at the edges is expected `[INFERENCE]`.
- The curve is keyed by wavelength. A later wavelength recalibration or an optics/fibre change makes it stale with no detection: no hash, date, or geometry is stored (`src/pyspectrometer/config.py:466-474`).
- **F1.** Peak renormalisation (`src/pyspectrometer/processing/sensitivity_correction.py:176-178`) discards absolute scale on every frame. It is applied globally after mode processing (`src/pyspectrometer/spectrometer.py:217-220`), so ratios are divided by the curve again even though S/W already cancels it. Colour XYZ is computed from `processed.intensity` (`src/pyspectrometer/modes/colorscience.py:352`, `src/pyspectrometer/modes/colorscience.py:847-853`), which is post-S.

### 3.3 Sensor bias removal (commit `2668ccd`)

- Per column, bias = mean(top 8 rows) + mean(bottom 8 rows), halved, computed on the **rotated** frame and subtracted in raw counts before scaling (`src/pyspectrometer/processing/extraction.py:130-148`, `src/pyspectrometer/processing/extraction.py:176-178`). Strip height comes from config (`src/pyspectrometer/config.py:536-537`).
- Plus: it tracks exposure/gain automatically, because it uses the same frame.
- Risks:
  - If the slit/fibre image or stray light reaches the top/bottom rows, signal is subtracted.
  - After rotation, `BORDER_REPLICATE` corners copy edge pixels (`src/pyspectrometer/processing/spectrum_transform.py:199-201`).
  - The result is clipped at 0 (`src/pyspectrometer/processing/extraction.py:178`).
  - There's no per-pixel dark, so hot pixels are not handled outside MEDIAN extraction.
- The weighted-sum extractor returns an intensity-**weighted mean** of the strip, not a sum (`src/pyspectrometer/processing/extraction.py:286-298`). It is linear in global scale, but switches discontinuously to `max` when the background-subtracted strip is ≈0 (`src/pyspectrometer/processing/extraction.py:290-296`). That matters for photometric linearity `[INFERENCE]`. Extraction itself is covered by the capture analysis.

---

## 4. Dark / white references

| Aspect | Behaviour | Evidence |
|---|---|---|
| Capture value | `ctx.last_intensity_accumulated` (post-accumulation, pre-correction), else last raw | `src/pyspectrometer/modes/base.py:467-475`, `src/pyspectrometer/spectrometer.py:211-215` |
| Storage | In-memory session arrays per mode; not persisted. Exported as CSV columns | `src/pyspectrometer/modes/measurement.py:52-67`, `src/pyspectrometer/export/csv_exporter.py:465-531` |
| Metadata | Only `dark_acq`/`white_acq` labels (LIVE / AVG N / ACC N / PEAK). Gain/exposure written are those **at save time** | `src/pyspectrometer/modes/base.py:388-403`, `src/pyspectrometer/modes/measurement.py:186-212`, `src/pyspectrometer/modes/measurement.py:237-241` |
| Formula (live/avg) | (S−D)/(W−D), with D-subtraction clipped ≥0 and the ratio clipped to [0,1] | `src/pyspectrometer/processing/reference_correction.py:6-47` |
| Formula (acc) | Per-frame `max(frame−D,0)` summed; then S_acc/(W−D) clipped [0,1] | `src/pyspectrometer/modes/base.py:450-465`, `src/pyspectrometer/modes/measurement.py:501-503` |
| Absorbance view | −log10(T)/4 clipped [0,1], i.e. OD capped at 4 | `src/pyspectrometer/modes/measurement.py:507-511` |
| Invalidation on E/G/AE/geometry change | **None** | grep: no listener; AE only touches the camera (`src/pyspectrometer/processing/auto_controls.py:103-156`) |
| Saturation check on W | **None** | — |

Acc-mode defects (F5), introduced/kept by `a3694d8` ("subtract dark per-frame"):
1. Dark captured in Acc is the N_d-frame sum (`src/pyspectrometer/modes/measurement.py:186-191` via `src/pyspectrometer/modes/base.py:473-474`) but is subtracted from **each** frame (`src/pyspectrometer/modes/base.py:452-453`), giving ≈N_d× over-subtraction.
2. White captured in Acc already has D removed per frame, yet `apply_white_correction(result, white, dark)` subtracts D again (`src/pyspectrometer/modes/measurement.py:502-503`, `src/pyspectrometer/processing/reference_correction.py:23-24`).
3. S_acc and W_acc hold different frame counts. The sum keeps growing because nothing resets it on reference capture; reset happens only via the toggles (`src/pyspectrometer/modes/base.py:410-432`). The ratio scales with N_s/N_w and is clipped at 1.
4. Acc forces normalisation to "max" (`src/pyspectrometer/modes/base.py:362-370`), which removes absolute T anyway.

Avg is a **cumulative** mean since the toggle (`src/pyspectrometer/modes/base.py:455-464`). Swapping white for sample without re-toggling mixes the two scenes.

Colour-science mode applies the same formulas (`src/pyspectrometer/modes/colorscience.py:233-304`). Illumination scales by the scalar max(W−D) (`src/pyspectrometer/modes/colorscience.py:266-283`).

---

## 5. Auto exposure / gain vs calibration validity

- AE/AG are off by default (`src/pyspectrometer/core/mode_context.py:92-93`). Proportional control, target band **0.80–0.90**, skip 4 frames after each change (`src/pyspectrometer/processing/auto_controls.py:16-28`). Driven by the raw extraction max (`src/pyspectrometer/spectrometer.py:756-761`).
- Wavelength cal is unaffected by E/G except through SNR and saturation.
- Dark/white/CRR implicitly assume a fixed E×G. If AE or AG acts after a reference is captured, T is scaled by (E·G)_sample/(E·G)_white with no warning.
- `SpectrumData.standardized_intensity()` exists (`src/pyspectrometer/core/spectrum.py:103-106`) but nothing calls it (grep), so cross-setting comparisons aren't used anywhere. `docs/SPECTRUM_INTENSITY_GAIN_EXPOSURE.md:99-101` says the fields exist; true (`src/pyspectrometer/spectrometer.py:242-250`).
- Dead: `BaseMode.calculate_auto_gain_adjustment` (`src/pyspectrometer/modes/base.py:477-504`) has no caller, and `CalibrationMode` sets the unused `state.auto_gain_enabled = True` (`src/pyspectrometer/modes/calibration.py:97`).

---

## 6. Tests covering calibration

| Test | Verifies | Gap |
|---|---|---|
| `src/pyspectrometer/tests/test_calibration.py:102-294` | `_correlation_fallback` on synthetic Hg/FL12, then a **polyfit deg 3** written in the test. Tolerances 8–18 nm | Doesn't exercise the production path (`calibrate_spectrum_anchors` → `core.Calibration` Cauchy). The tolerances are far looser than a usable spec. |
| `src/pyspectrometer/tests/test_calibration.py:297-327` | Full `calibrate()` on real CSVs | Skips: `output/` is absent in the repo (checked). |
| `src/pyspectrometer/tests/test_calibration.py:330-414` | Mode auto-cal plus `Calibration.recalibrate` | Skips (CSV `data/Spectrum-20260309--010902.csv` is absent). If the file existed it would **raise TypeError**: `Calibration(width=width)` omits the required `config` (`src/pyspectrometer/tests/test_calibration.py:387` vs `src/pyspectrometer/core/calibration.py:67-75`). |
| `src/pyspectrometer/tests/test_peak_detection.py:62-96` | Peaks detected within 3–5 px | No sub-pixel accuracy, saturation, or dip tests. |
| `src/pyspectrometer/tests/test_sensitivity_correction_e2e.py:100-125` | CRR fitted on A×CMOS restores D65 shape (Pearson/NRMSE) | Smooth reference only. No line-reference test, no test of S applied to T/R, no wavelength-error sensitivity. |
| `src/pyspectrometer/tests/test_sensitivity_curve_fit.py:8-20` | Plateau ratio | — |
| `src/pyspectrometer/tests/test_extraction_frame_black.py:8-84` | Bias strip subtraction | No rotated-frame or signal-in-strip case. |

Missing entirely:
- Core Cauchy/PCHIP fallback selection, the monotonicity tolerance, and extrapolation.
- Save/load round-trip, and geometry invalidation.
- Dark/white in Acc/Avg.
- Manual-assist pairing order.
- Hough slope bounds or mirrored input.

---

## 7. Repo doc claims vs code

| Claim | Status |
|---|---|
| "4-point minimum — 3rd order polynomial" (`README.md:47`) | **False**: Cauchy deg ≤ 2 (`src/pyspectrometer/core/calibration.py:401`). |
| "auto peak-matching and polynomial fit" (`README.md:31`) | Partially. The matching outputs synthetic points from a linear model (§2.4). |
| Triplet descriptors / bootstrap matcher / `calibrate_peaks` (`experiments/calibration_matching_and_fitting.md:3`, `experiments/calibration_matching_and_fitting.md:50-140`) | **Stale**: those modules were deleted in `a45b0cb` (git log). Extremum ranking is by prominence/width, not abs height (`src/pyspectrometer/processing/peak_detection.py:281-286` vs `experiments/calibration_matching_and_fitting.md:47`). Dip prominence is 8 %, not 2.5 % (`src/pyspectrometer/processing/peak_detection.py:183`). |
| "Our approach: triplet descriptors" (`docs/SPECTRUM_MATCHING_RESEARCH.md:74`) | Stale. The current code is 2-anchor RANSAC with no Hough binning (§2.4). The doc's RANSAC "count inliers, fit polynomial to inliers" recommendation (`docs/SPECTRUM_MATCHING_RESEARCH.md:26-37`) is **not** what was implemented. |
| `experiments/test_calibration_fits.py` plots polyfit deg 3, with residuals from deg−1 "so they are non-trivial" (`experiments/test_calibration_fits.py:216-217`, `experiments/test_calibration_fits.py:272-275`) | Doesn't reflect production (Cauchy). The deg−1 residual trick hides the fact that the anchors output lies exactly on a line. |
| x=0 peak bug (`docs/CALIBRATION_PEAK_X0_INVESTIGATION.md:5-50`) | Fixed (`src/pyspectrometer/processing/peak_detection.py:292-305`). |
| AE band 0.80–0.95, skip 1 frame, "sustain 2 readings", reset filter on change (`docs/AUTO_EXPOSURE_ALGORITHM.md:17`, `docs/AUTO_EXPOSURE_ALGORITHM.md:35-41`) | Code: 0.80–0.90, skip 4, no sustain, no EMA reset (`src/pyspectrometer/processing/auto_controls.py:17-28`, `src/pyspectrometer/processing/auto_controls.py:110-117`). |
| intensity = raw/1023; sensitivity "calibration mode only"; gain/exposure not stored (`docs/SPECTRUM_INTENSITY_GAIN_EXPOSURE.md:30-33`) | Code: /65535 (`src/pyspectrometer/spectrometer.py:184`), S applied in all modes (`src/pyspectrometer/spectrometer.py:219-220`), gain/exposure stored (`src/pyspectrometer/spectrometer.py:247-248`). The doc contradicts itself (lines 33 vs 99). |
| "ratios cancel input scale" (`docs/SPECTRUM_INTENSITY_GAIN_EXPOSURE.md:70`) | Only if E×G are equal and S is off (F1, F6). |
| Monotonicity "Set to 0.1 nm" (`src/pyspectrometer/config.py:456-458`) | Value is 0.5 (`src/pyspectrometer/config.py:459`). |

---

## 8. Correctness review and recommended workflow

Numerical / indexing notes (observations):
- **Extrapolation.** Cauchy is evaluated over 0..width−1 with no bound and no warning (`src/pyspectrometer/core/calibration.py:408-416`). The linear fallback extrapolates using the slope of the first/last segment (`src/pyspectrometer/core/calibration.py:467-478`).
- **Graticule.** Tick placement uses `searchsorted`, which assumes an increasing axis (`src/pyspectrometer/core/calibration.py:527-541`). It misbehaves on mirrored or non-monotonic axes `[INFERENCE]`.
- **Integer quantisation.** `round(px_f)` in synthetic points (`src/pyspectrometer/processing/calibration/hough_matching.py:391`), integer markers (`src/pyspectrometer/display/renderer.py:609-614`), and `list[int]` storage (`src/pyspectrometer/config.py:450`) give ±0.5 px ≈ ±0.15 nm at 0.3 nm/px. That's small compared with F2/F3, but it caps achievable accuracy.
- **Reference sampling.** Auto-cal resamples the reference to 500 points over 300–780 nm, a 0.96 nm step (`src/pyspectrometer/processing/auto_calibrator.py:50-51`). Reference feature positions are therefore quantised to about 1 nm. CIE FL lines also sit at integer nm in the source table.
- **Units.** λ is in nm throughout and Cauchy uses µm internally (`src/pyspectrometer/core/calibration.py:399-400`, `src/pyspectrometer/core/calibration.py:416`). Intensity is a 0–1 fraction of 65535 (`src/pyspectrometer/processing/extraction.py:182-193`). Consistent.
- **Off-by-one.** Default pixels include 1280 for a 1280-wide sensor, whose last index is 1279 (`src/pyspectrometer/config.py:450`, `src/pyspectrometer/config.py:462`). It's harmless, since only a fit point is affected, but sloppy.

**[RECOMMENDATION]** A proper workflow, ordered by value:
1. **Separate matching from fitting.**
   - Match reference lines to *measured* peaks (keep RANSAC to find m,c, then accept only inliers within ~3σ of the predicted pixel).
   - Refine each inlier peak to sub-pixel (centroid or Gaussian on ±3 px).
   - Fit a model chosen by optics: polynomial deg 2–3 in centred/scaled px for a grating, Cauchy for a prism. Store `model`, `coeffs`, `x_scale`.
2. **Report residuals.** Show a per-line table (λ_ref, px, λ_fit, Δnm) with RMS and max. Do a leave-one-out (held-out line) check. Refuse to save if RMS exceeds a threshold (e.g. 0.5 nm) or if fewer than 4 inliers span less than 60 % of the sensor.
3. **Use only physical lines for wavelength cal.** That means Hg (CFL), Ne, and lasers. Remove A/Xe/D65/LED from the wavelength-cal list (they stay valid for CRR).
4. **Bound extrapolation.**
   - Mark the calibrated range [px_min, px_max] and flag or grey out data outside it.
   - Make the monotonicity check strict: every step must have the same sign and be > 0.25× the median step.
5. **Calibration record.** Store sensor geometry (W×H, binning, flip, rotation, y_c, strip width), date, reference/lines used, residuals, and temperature if available. On load, refuse or warn when the geometry differs.
6. **Drift / temperature check.** Add a quick "verify" action: measure one known line (Hg 546.07), report Δnm, and log it with timestamp/temperature.
7. **Photometric references.**
   - Store dark/white with E, G, frame count, and timestamp.
   - Auto-invalidate or warn when E/G changes, or lock AE/AG while refs are set.
   - Reset Avg/Acc on reference capture.
   - Store dark as a *per-frame mean* even in Acc.
   - Don't clip before averaging or ratioing.
   - Never apply S to ratio quantities; apply it to S and W both, or not at all.
   - Remove the peak renormalisation from `apply`.
8. **Linearity and stray light.**
   - Exposure-sweep linearity test using `counts_to_flux_proxy` (`src/pyspectrometer/processing/sensor_units.py:19-34`).
   - Stray-light test with a long-pass/short-pass filter edge.
   - Report resolution as FWHM of a narrow line, using `peak_widths_nm` (`src/pyspectrometer/processing/peak_detection.py:341-385`).
9. **Accuracy spec.** State wavelength accuracy (e.g. ±0.5 nm RMS over calibrated range), resolution (FWHM nm), and photometric repeatability (%T σ). Tests should assert these, not 8–18 nm.

Go-port notes (calibration-relevant; **[RECOMMENDATION]**):
- Avoid whole-frame rotation (an OpenCV dependency). Sample along the fitted spectrum line with bilinear interpolation, and calibrate in that line coordinate, so geometry and λ live in one record.
- Port only one fit implementation.
- Persist the model, not the points.

---

## Improvement candidates

| # | candidate | evidence (path:line) | value (H/M/L) | effort (S/M/L) | notes |
|---|---|---|---|---|---|
| 1 | Don't apply S correction to dark/white-corrected ratios; drop per-frame peak renormalisation in `apply` | `src/pyspectrometer/spectrometer.py:217-220`; `src/pyspectrometer/processing/sensitivity_correction.py:163-180`; `src/pyspectrometer/core/mode_context.py:94`; `src/pyspectrometer/modes/colorscience.py:352` | H | S | **Bug, High**: breaks ND attenuation, lens-transmission and reflectance colour use cases. |
| 2 | Build auto-cal points from measured (sub-pixel) peak positions of RANSAC inliers, not synthetic points on the best line | `src/pyspectrometer/processing/calibration/hough_matching.py:385-397`; `src/pyspectrometer/processing/auto_calibrator.py:82-83` | H | M | **Bug, High**: [SIM] up to ~27 nm error at 380–780 nm span. |
| 3 | Fit model selectable by optics (grating: centred polynomial deg 2–3; prism: Cauchy); single implementation | `src/pyspectrometer/core/calibration.py:390-444`; `src/pyspectrometer/processing/calibration/cauchy_fit.py:16-57` | H | M | README's "3rd order" is false today; two divergent Cauchy copies. |
| 4 | Fix monotonicity guard (sign consistency, tolerance relative to median step) and flag/limit extrapolation outside the cal-point range | `src/pyspectrometer/config.py:456-459`; `src/pyspectrometer/core/calibration.py:408-441` | H | S | **Bug, High**: [SIM] reversed axis accepted (px 1279 → ~524 nm). |
| 5 | Residual table, RMS, leave-one-out, save gate; honest status (model used, n points, RMS) | `src/pyspectrometer/core/calibration.py:32-49`; `src/pyspectrometer/core/calibration.py:371-377`; `src/pyspectrometer/display/renderer.py:1455` | H | S | `order=3` and the "Cauchy (prism)" label are hard-coded. |
| 6 | Acc mode: store dark as per-frame mean; no double dark subtraction; reset accumulators on ref capture; normalise by frame count | `src/pyspectrometer/modes/base.py:434-475`; `src/pyspectrometer/modes/measurement.py:186-191`; `src/pyspectrometer/modes/measurement.py:496-505`; `src/pyspectrometer/processing/reference_correction.py:23-24` | H | M | **Bug, High** when Acc is used with refs. |
| 7 | Avg as a rolling/explicit-N mean; reset on ref capture and E/G change | `src/pyspectrometer/modes/base.py:410-420`; `src/pyspectrometer/modes/base.py:455-464` | H | S | Mixed-scene averages. **Medium–High.** |
| 8 | Record E, G, frame count, time with dark/white/CRR; warn or invalidate on change; optionally lock AE/AG while refs are set | `src/pyspectrometer/modes/measurement.py:65-67`; `src/pyspectrometer/modes/measurement.py:237-241`; `src/pyspectrometer/core/mode_context.py:92-93` | H | M | Core of the ND filter workflow. |
| 9 | Remove clipping before averaging/ratio (keep only for display) | `src/pyspectrometer/processing/reference_correction.py:9`; `src/pyspectrometer/processing/reference_correction.py:27`; `src/pyspectrometer/processing/reference_correction.py:47`; `src/pyspectrometer/processing/extraction.py:178`; `src/pyspectrometer/processing/extraction.py:193` | M | S | Bias at low signal and at T≈1; lens case may need T>1. |
| 10 | Store calibration geometry (W×H, binning, flip, rotation, y_c); warn on mismatch; prompt re-cal after LVL/Mir | `src/pyspectrometer/modes/calibration.py:341-353`; `src/pyspectrometer/modes/calibration.py:508-522`; `src/pyspectrometer/spectrometer.py:79-80`; `src/pyspectrometer/spectrometer.py:222-226` | M | M | **Risk, Medium**: silent wavelength shift. |
| 11 | Sub-pixel peak refinement; store cal pixels as float | `src/pyspectrometer/processing/peak_detection.py:56-62`; `src/pyspectrometer/config.py:450`; `src/pyspectrometer/processing/calibration/hough_matching.py:391` | M | S | Needed for sub-nm accuracy. |
| 12 | CRR: weight only pixels with r above threshold (no interior gap fill); restrict CRR to smooth references or a measured lamp file | `src/pyspectrometer/processing/sensitivity_curve_fit.py:24-27`; `src/pyspectrometer/processing/sensitivity_curve_fit.py:80-112`; `README.md:54` | M | S | **Bug, Medium** with FL/Hg/LED refs. |
| 13 | Tag the CRR curve with wavelength-cal hash, geometry and date; invalidate on re-cal | `src/pyspectrometer/core/calibration.py:253-274`; `src/pyspectrometer/config.py:466-474` | M | S | Stale curve risk. |
| 14 | Manual assist: pair markers by sorted order or explicit pairing; allow numeric line entry; take reference λ from the line list, not `wl[p]` | `src/pyspectrometer/modes/calibration.py:410-419`; `src/pyspectrometer/display/renderer.py:609-614` | M | S | **Bug, Medium**: insertion-order pairing. |
| 15 | Offer only line sources (Hg, Ne, lasers) for wavelength cal; use the full Hg list (incl. 365.0, 407.8) from `data/low_pressure_mercury_lamp.csv` | `src/pyspectrometer/modes/calibration.py:79-91`; `src/pyspectrometer/data/reference_spectra.py:92-98`; `src/pyspectrometer/core/reference_spectrum.py:111-160` | M | S | A/Xe/D65 have no features. |
| 16 | Make the preview show the matches the fit actually uses | `src/pyspectrometer/display/calibration_preview.py:60-139`; `src/pyspectrometer/modes/calibration.py:385-396` | M | S | What's approved ≠ what's fitted. |
| 17 | Parameterise RANSAC bounds (slope, λ₀, sign) from sensor width / prior calibration | `src/pyspectrometer/processing/calibration/hough_matching.py:258-261`; `src/pyspectrometer/processing/auto_calibrator.py:100-107` | M | S | Second rig (Mac) and mirrored setups. |
| 18 | Check saturation (raw max ≥ ~0.98) before CAL/CRR/white capture | `src/pyspectrometer/spectrometer.py:188`; `src/pyspectrometer/processing/extraction.py:290-296` | M | S | Saturated lines bias centroids; saturated W inflates T. |
| 19 | Tests: production auto-cal path on synthetic grating and prism data with ≤0.5 nm spec; monotonicity/extrapolation; Acc/Avg refs; S-on-ratio; fix `Calibration(width=...)` TypeError | `src/pyspectrometer/tests/test_calibration.py:102-294`; `src/pyspectrometer/tests/test_calibration.py:387` | M | M | The current tests exercise the fallback only. |
| 20 | CSV `Pixel` column should hold the sensor pixel index, not the post-trim row index | `src/pyspectrometer/export/csv_exporter.py:457-458`; `src/pyspectrometer/export/csv_exporter.py:519-520`; `src/pyspectrometer/config.py:488` | L | S | **Bug, Low**: offsets CSV-viewer calibrations. |
| 21 | CSV viewer: manual pairs replace, don't mix with, synthetic auto points | `src/pyspectrometer/csv_viewer/calibration.py:139-146` | L | S | |
| 22 | Single source of truth for rotation/y-centre (`[calibration]` vs `[extraction]`) | `src/pyspectrometer/config.py:213-215`; `src/pyspectrometer/config.py:245-247`; `src/pyspectrometer/spectrometer.py:709-712` | L | S | |
| 23 | Resolve reference dirs relative to the package/config, not CWD | `src/pyspectrometer/data/reference_paths.py:18-34`; `src/pyspectrometer/config.py:484-486` | L | S | Silent reference switch. |
| 24 | Bias strip: validate the strip is signal-free (or use a dark frame); avoid replicate borders | `src/pyspectrometer/processing/extraction.py:130-148`; `src/pyspectrometer/processing/spectrum_transform.py:199-201` | L | S | Matters for tall slit images / fibre spots. |
| 25 | Run CAL on pre-normalisation intensity | `src/pyspectrometer/modes/calibration.py:371-379`; `src/pyspectrometer/bootstrap.py:101` | L | S | Log normalisation distorts peak heights. |
| 26 | Delete dead code (CalibrationFileIO, `calculate_auto_gain_adjustment`, unused `r_squared`/`coefficients`) | `src/pyspectrometer/core/calibration_io.py:19-106`; `src/pyspectrometer/modes/base.py:477-504`; `src/pyspectrometer/modes/calibration.py:97`; `src/pyspectrometer/core/calibration.py:379` | L | S | |
| 27 | Update stale docs (README fit order, experiments triplet doc, matching research, AE doc, intensity doc, config comment) | `README.md:47`; `experiments/calibration_matching_and_fitting.md:3`; `docs/AUTO_EXPOSURE_ALGORITHM.md:17`; `docs/SPECTRUM_INTENSITY_GAIN_EXPOSURE.md:30-33`; `src/pyspectrometer/config.py:456-458` | L | S | |
| 28 | Add verify/drift action (single Hg line Δnm log) and a stored accuracy spec | — (absent) | M | S | **[RECOMMENDATION]** |

---

## Open questions for the owner

1. Optics: **grating (lines/mm, transmission/reflection, blaze) or prism (glass type)?** This decides the fit model (§2.5).
2. Slit width, or fibre core diameter and NA: TOSLINK POF is typically ~1 mm core `[INFERENCE]`. What spectral resolution (FWHM) do you see on Hg 546 nm?
3. Which lamps do you have: an Hg CFL (which brand/phosphor), Ne indicator bulb, lasers (405/532/650 nm), a tungsten lamp for CRR?
4. Intended wavelength range, and roughly which pixel columns the spectrum spans on the OV9281 (full 1280, or part of it)?
5. OV9281 module variant: IR-cut filter or not? Readout bit depth (10-bit RAW?) and any binning/cropping in use?
6. Pi OS / libcamera / picamera2 versions on the Zero 2 W (for frame-metadata E/G availability per frame).
7. Is the spectrum horizontal on the sensor, and how tall is the slit/fibre image in rows? This matters for the top/bottom bias strip (§3.3).
8. Required accuracy: is ±1 nm wavelength enough for your colour/lens/ND tasks? What %T repeatability do you need for the ND filters (what OD range)?
9. Will the Mac rig use the same calibration format, and the same camera/sensor (affects RANSAC bounds and the sensitivity datasheet)?
10. Operating temperature range of the 3D-printed box (drift of the PLA/PETG mount `[INFERENCE]`).
