# Prior art: the EasyRobot Go spectrometer attempt

Scope: a read-only static review of `EasyRobot/cmd/spectrometer` and the pure-Go helpers it uses, written to inform a pure-Go (no OpenCV/gocv) port of PySpectrometer3 to a Raspberry Pi Zero 2 W. Nothing was built or run. Paths prefixed `EasyRobot/` are relative to the root of the [EasyRobot](https://github.com/itohio/EasyRobot) repository. Unprefixed paths are relative to the PySpectrometer3 repo root. `[INFERENCE]` marks claims I did not read directly in code.

## 1. Timeline (local git)

| commit | date | author | what |
|---|---|---|---|
| `0634578` | 2025-11-19 | FoxIS | `x/devices/spectrometer.go` (39 lines): device interface |
| `427a4af` | 2025-11-21 | FoxIS | `config.proto`, `measurement.proto` + generated `*.pb.go` (+3282 lines) |
| `83f34fa` | 2025-11-21 | FoxIS | SPEC/PLAN/REVIEW/WORK, the per-module SPEC/PLAN files, `obtainer/`, config loader/saver, render stubs, `main.go` (+6927) |
| `20e28ca` | 2025-11-21 | FoxIS | moved to cobra; added `resolver.go`, `validator.go`, `renderer.go`, `measure.go` (+1735) |
| `eda6040` | 2025-11-21 | FoxIS | renamed `obtainer` → `acquirer`; first `calibrate/camera.go`; `patches.go` |
| `3ff5399` | 2025-11-23 | FoxIS | added `SpectrumWindow.flipped` to the proto |
| `61b5902` | 2025-11-24 | FoxIS | refactor: strip detection, `calibrate/extract.go`, `targets.go`, dual-window display (+1262) |
| `c6ec572` | 2025-12-01 | FoxIS | "new tasks": small edits to calibrate/render/measure. **Last code commit.** |
| `592a97e` | 2026-11-09 | Andrius Mikonis | knowledge-vault note `docs/algorithms/spectrometer-wavelength-calibration.md` (docs only) |

All the code was written in 12 days (2025-11-19 → 2025-12-01). The PySpectrometer3 rewrite started on 2026-03-08, about 3 months after the Go attempt stopped.

## 2. What was planned (SPEC/PLAN)

- **Goal** (`EasyRobot/cmd/spectrometer/SPEC.md:3-27`): a "professional-grade" grating spectrometer CLI. Planned features: live capture, interactive calibration, polynomial wavelength mapping, single/averaged/transient modes, waterfall, gocv trackbar GUI, dark/reference correction, masking, CCT/XYZ/LAB, and illuminant overlays.
- **Planned layout** (`SPEC.md:34-91`): `calibrate/ measure/{emissivity,transmission,reflectance,raman,fluorescence}.go cameras/ freerun/` plus `internal/{extract,calibrate,render,correction,colorimetry,measure,config}`.
- **Two source kinds** (`SPEC.md:120-178`):
  - a camera (pixels → OBB window → row-average → filter → correct → calibrate);
  - a "sensor" (AS734x bands → reconstruction → correct).
- **Measurement types** (`SPEC.md:565-724`): emissivity, transmission `T = I_sample/I_ref` (`:584-616`), reflectance (`:618-649`), Raman (`:651-682`), and fluorescence with flash-decay fitting (`:684-724`). The planned hardware illuminants were D65/R/G/B/RGB/UV LEDs (`config.proto:217-225`).
- **Phases** (`PLAN.md:11-274`):
  - Phase 0: CR30 colorimeter support (built first, "⭐ FIRST PHASE");
  - Phase 1: config;
  - Phase 2: extraction and calibration;
  - Phase 3: correction;
  - Phase 4: visualisation and gocv controls;
  - Phase 5: measurement and freerun;
  - Phase 6: colorimetry.
- **Calibration workflow as specified** (`SPEC.md:483-563`):
  1. variance-based window detection (`:493-499`, `:1341-1351`);
  2. SG-filtered peak detection;
  3. greedy peak↔line matching;
  4. 2nd-order fit for 3 points, 3rd-order for 4+, with R²;
  5. validation overlay;
  6. config export.
- **REVIEW.md** is a separation-of-concerns review of the *plans*, not of code (`REVIEW.md:1-13`). Its findings:
  - Reuse `colorscience.SPD.Peaks/Calibrate/ComputeCRI` instead of re-implementing them (`:17-48`, `:141-165`).
  - Add Savitzky-Golay, Gaussian and median filters to `x/math/filter` (`:50-66`, `:103-126`, `:440-542`).
  - Move GUI controls (trackbars/buttons) into `x/marshaller/gocv` (`:68-83`, `:130-139`, `:544-601`; `internal/controls/MIGRATE.md:1-20`).
  - Effect: the design became more dependent on gocv (HighGUI trackbars), not less.
- **WORK.md** is the progress log:
  - It claims "Overall Progress 60%" with "Blockers: None currently" (`WORK.md:1053-1057`).
  - Phase 0 is marked 100% (`:327-333`) and calibrate 80% (`:379-414`).
  - Wavelength calibration and R² are still open (`:412-413`).
  - Exposure controls are "BLOCKED: requires trackbar infrastructure" (`:874`, `:1002`).
  - `:625-748` is a self-review list of 11 calibration issues; #1-#5 are ticked as fixed (`:911-940`).
  - The docs never mention a Raspberry Pi, cross-compiling or cgo (grep over `cmd/spectrometer/`). The only Pi mention is sample camera-list output (`SPEC.md:464`).

## 3. What was actually built

There are 3,859 Go lines in `cmd/spectrometer`, **no `_test.go` files**, and 6,555 lines of Markdown. Line counts come from `wc -l`.

| path | lines | status | notes |
|---|---|---|---|
| `EasyRobot/cmd/spectrometer/main.go` | 266 | implemented | cobra root and 10 subcommands (`:47-57`). Six are stubs that return "not implemented yet": `measure-emissivity/-transmission/-reflectance/-raman/-fluorescence` and `freerun` (`:178-248`). `detectFormat` (`:251-266`) is dead code. |
| `…/cameras/cameras.go` | 14 | implemented | delegates to `source.ListCameras()` (gocv) |
| `…/ports/ports.go` | 28 | implemented | `devices.ListSerialPorts()` exists only for linux/windows (see §6) |
| `…/measure/measure.go` | 655 | implemented (CR30 only) | single, averaged and button modes; CSV/JSON/PB export; patch ΔE76 |
| `…/measure/patches.go` | 156 | implemented | loads patch files in YAML/JSON/PB; reference spectrum parsed then discarded (`:116-120`) |
| `…/internal/acquirer/acquirer.go` | 102 | implemented | `Acquirer` interface and registry |
| `…/internal/acquirer/cr30.go` | 278 | implemented | CR30 colorimeter wrapper (§5) |
| `…/internal/calibrate/camera.go` | 845 | partial | live ROI detection and fix/flip UX only. **No wavelength calibration.** |
| `…/internal/calibrate/extract.go` | 96 | partial | rotate/flip/mean-of-rows; x-axis is the pixel index (`:85-90`) |
| `…/internal/calibrate/targets.go` | 46 | implemented | Hg/Ar/Ne line tables (values questionable, §7) |
| `…/internal/config/loader.go` | 95 | implemented | proto/JSON/YAML |
| `…/internal/config/saver.go` | 98 | implemented | proto/JSON/YAML |
| `…/internal/config/resolver.go` | 217 | implemented, **no callers** | reference-spectrum path/inline resolver with cache |
| `…/internal/config/validator.go` | 421 | implemented, **no callers** | range and consistency checks on the config proto |
| `…/internal/render/renderer.go` | 464 | implemented (gocv) | plot, peaks, target lines. `RenderColorimetry/ColorSwatch/PatchComparison` (`:283-408`) have no callers. |
| `…/internal/render/colorimetry.go` | 57 | implemented | text formatting |
| `…/internal/render/patch.go` | 21 | implemented | `Patch` struct and ΔE76 |
| `…/internal/extract/` | SPEC 171 + PLAN 74 | **spec only** | Extractor/WindowDetector/Averager interfaces take `gocv.Mat` (`internal/extract/SPEC.md:19-40`) |
| `…/internal/correction/` | SPEC 141 + PLAN 64 | **spec only** | dark, reference, mask, normalise, linearise |
| `…/internal/colorimetry/` | SPEC 195 + PLAN 84 | **spec only** | wrappers over `x/math/colorscience` |
| `…/internal/controls/` | SPEC 129 + PLAN 80 + MIGRATE 60 | **spec only** | gocv trackbars; flagged "TO BE MOVED" |
| `…/internal/measure/` | SPEC 175 + PLAN 86 | **spec only** | single/averaged/transient/continuous plus export. The top-level `measure/` is CR30-only. |
| `…/freerun/`, `…/calibrate/calibrate.go` (planned `SPEC.md:39-52`) | — | **absent** | — |
| `EasyRobot/x/devices/spectrometer.go` | 39 | implemented | `Spectrometer` interface (`NumWavelengths/Wavelengths/Measure/WaitMeasurement`, `:17-38`), implemented by `x/devices/cr30` (`x/devices/cr30/device.go:19`). SPEC expected this package to do LED illuminant control instead (`SPEC.md:110`). |
| `EasyRobot/proto/types/spectrometer/{config,measurement}.proto` | 226 + 96 | implemented | generated `types/spectrometer/config.pb.go` (2107), `measurement.pb.go` (863) |

### Compile status `[INFERENCE]`, from static reading only

- **Linux/Windows with OpenCV 4.12 installed:** probably compiles. All the referenced APIs exist (for example `x/marshaller/gocv/sink.go:113`, `options.go:301-342`, `x/math/tensor/gocv/accessor.go:24`, `x/math/math.go:108`), and `go 1.25` (`EasyRobot/go.mod:3`) supports the `range int` loops used.
- **macOS: does not compile.**
  - `x/devices/serial_stub.go` (build tag `!linux && !windows`) is empty.
  - So `devices.NewSerialWithConfig` (called at `internal/acquirer/cr30.go:67`) and `devices.ListSerialPorts` (called at `ports/ports.go:13`) are undefined on darwin. They exist only in `x/devices/serial_linux.go:33,225` and `serial_windows.go:31,163`.
  - This matters for the planned Mac-hosted fibre rig.

### What actually works end to end `[INFERENCE]`

- `spectrometer measure` against a CR30 colorimeter over serial.
- `spectrometer calibrate camera`: shows a live camera view plus a raw (pixel-indexed) intensity plot, and saves an ROI (`SpectrumWindow`) to config.
- No camera measurement, dark/white correction, wavelength calibration or colorimetry exists for the camera path.

## 4. Camera path: what the code does

| step | code | behaviour |
|---|---|---|
| capture | `calibrate/camera.go:257-266`, `:412`; `EasyRobot/cmd/display/source/camera.go:159-163` | gocv `VideoCapture` via `x/marshaller/gocv`. 8-bit BGR Mat (`GetUCharAt`, `extract.go:79`), so no 10-bit raw. |
| strip detection | `camera.go:543-772` | BGR→gray, `AdaptiveThreshold(11,10)`, 3×3 close, `FindContours`, `MinAreaRect`. Score = area × aspect × width-bonus × angle-penalty (`:631-640`). The best box is then **stretched to the full image width** (`:706-709`). SPEC asked for variance analysis instead (`SPEC.md:1341-1351`). |
| UX | `camera.go:302-361` | left-click or `f` fixes the box; `r` unfixes; right-click or `x` flips; ESC quits. Red = detected, green = fixed (`:782-786`). |
| persistence | `camera.go:122-143`, `:438-455` | stores the AABB centre/size plus `rotation_deg`/`flipped`, saved once (`atomic.Bool`). |
| extraction | `extract.go:15-96` | `Region(bbox)`, optional `WarpAffine` by −angle, `Flip`, gray, **mean of all rows**. x = pixel index. |
| display | `camera.go:483-503`; `render/renderer.go:50-280` | gocv drawing in an 800×600 window. Peak markers come from `spd.Peaks(0,0)` (every local max, `renderer.go:231`). Target-line overlay. |

## 5. CR30 acquirer

- **Device:** "CR30 colorimeter" (`EasyRobot/x/devices/cr30/DESIGN.md:1-5`). Protocol: 60-byte packets with checksum (`DESIGN.md:31-40`) over serial at 19200 baud (`internal/acquirer/cr30.go:19`, `main.go:169`).
- **Output:** 31 float32 values, 400-700 nm in 10 nm steps (`x/devices/cr30/device.go:86`, `:206-207`, `:344-356`). This is a commercial handheld reflectance colorimeter `[INFERENCE: model/vendor not in code]`. It is a ground-truth instrument, not a spectrometer.
- **Interface** (`acquirer.go:19-53`):
  - `Measure(ctx, dst Matrix)` writes 2×N rows (wavelength, value) into a caller buffer.
  - `Start(ctx, cb)` / `Stop` run a button-press listener goroutine.
  - Factory registry keyed by string, with `map[string]interface{}` config (`:65-90`).
- **Patch workflow** (`measure/measure.go:451-518`):
  - Measure each patch, then `ComputeXYZ` with defaults (D65, 10° observer; `x/math/colorscience/colorscience.go:26-31`).
  - LAB uses `WhitePointD65_10`.
  - ΔE76 against the reference LAB (`patches.go:128-156`).

**Value for the port:** the CR30 gives a colour reference to validate the reflected-colour use case against. The driver is pure Go.

**Bugs found:**
- **Button-mode averaging is wrong.** The listener reuses one preallocated matrix (`cr30.go:185`). Each callback SPD aliases that matrix's rows (`cr30.go:196-200`), and `measureWithButton` stores those aliases (`measure.go:187-188`). So N readings average to N copies of the last one, and the goroutine writes race with the main-thread reads `[INFERENCE: not run]`.
- `Connect` runs twice: inside the factory (`cr30.go:88`) and again in `measure.Run` (`measure.go:70`).
- If `Stop` times out (`cr30.go:250-251`), `listenerCancel` is never cleared (the reset is at `:255`, after the early return), so `Start` can never run again.
- `break` inside `select` (`measure.go:191-192`) only exits the `select`.

## 6. gocv dependency map

| path:line | gocv use | pure-Go replacement for the port |
|---|---|---|
| `EasyRobot/go.mod:16` | `gocv.io/x/gocv v0.42.0` | — |
| `EasyRobot/x/math/tensor/gocv/INSTALL_GOCV.md:9-11,18-26` | requires OpenCV **4.12.0** built from source (`make install`) | the cost that blocked the Pi `[INFERENCE]` |
| `cmd/spectrometer/main.go:13-14` | imports `display/destination`, `display/source` (both gocv) | — |
| `cmd/spectrometer/cameras/cameras.go:6,12` | `source.ListCameras()` → `x/marshaller/gocv` (`EasyRobot/cmd/display/source/factory.go:11,144-149,211-212`) | V4L2/libcamera enumeration |
| `EasyRobot/cmd/display/source/camera.go:10,159-163` | `gocv.WithVideoDeviceEx` capture | V4L2 or a libcamera helper process (CaptureAnalyst's area) |
| `EasyRobot/cmd/display/source/generator.go:13-14,193`; `images.go:9`; `video.go:8` | Mat sources | `image` package |
| `EasyRobot/cmd/display/destination/display.go:8-10,128-135`; `tensor.go:7-8`; `video.go:11` | HighGUI windows, events, VideoWriter | Pi: DRM/fbdev on the DPI LCD plus evdev touch. Mac: a web UI or any GUI toolkit `[INFERENCE]`. |
| `calibrate/camera.go:18,20,22` | imports `x/marshaller/gocv`, `tensor/gocv`, `gocv.io` | — |
| `calibrate/camera.go:364,374-402` | `cv.Window` close callback; two `NewDisplaySinkFromOptions` windows | own UI loop |
| `calibrate/camera.go:483` | `cv.NewMatWithSize(600,800,CV8UC3)` | `image.RGBA` |
| `calibrate/camera.go:512-531,817-845` | Mat↔tensor (`MatClone`, `FromMat(WithAdoptedMat)`) | plain `[]uint16` buffers |
| `calibrate/camera.go:549-579` | `CvtColor`, `AdaptiveThreshold`, `GetStructuringElement`, `MorphologyEx`, `FindContours`, `MinAreaRect` | drop. Port PySpectrometer3's gradient-based `detect_angle` (`src/pyspectrometer/processing/extraction.py:391`) as loops. |
| `calibrate/camera.go:789,802,808` | `Rectangle`, `PutText` | `image/draw` plus a bitmap font |
| `calibrate/extract.go:10,24,32,42,45,51,58,79` | `Region`, `GetRotationMatrix2D`, `WarpAffine`, `Clone`, `Flip`, `CvtColor`, `GetUCharAt` | bilinear sampling along the rotated axis (≈30 lines) |
| `render/renderer.go:13,19-31` | the `Renderer` interface takes `gocv.Mat` | `draw.Image` |
| `render/renderer.go:111,115,128,136,164,241,245,268,273,306,312,337,341,369,383,387,391,400,405` | `Line`, `PutText`, `Rectangle` | `image/draw` plus a Bresenham line |
| `measure/measure.go:14`; `measure/patches.go:12` | import `internal/render` | **this makes the CR30-only serial path link OpenCV through cgo** |
| `SPEC.md:16,1792-1797`; `internal/extract/SPEC.md:19-40`; `internal/correction/SPEC.md:19-25`; `REVIEW.md:544-601` | the specs make gocv Mat/trackbars part of the module contracts | — |

**Why it blocked:**
- What gocv was actually used for:
  - capture;
  - HighGUI windows/events;
  - 2-D drawing;
  - one contour-based detector that a full-width spectrometer strip does not need.
- None of these need OpenCV.
- The `cmd/spectrometer` binary links gocv via `internal/render` (`internal/render/renderer.go:13`), `cmd/display/{source,destination}` (imported from `main.go:13-16`), `internal/calibrate` and `internal/config/validator.go:14`. There are no build tags, so even the serial CR30 path needs OpenCV 4.12 and cgo. `internal/acquirer` itself is clean (`acquirer.go:3-11`, `cr30.go:3-16`).
- On a Pi Zero 2 W (512 MB RAM), building OpenCV from source natively takes hours with swap, and cross-compiling a cgo OpenCV is awkward `[INFERENCE: not in repo docs; matches the owner's report]`.
- The pure-Go pieces have no cgo: no `import "C"` in `x/math/{mat,vec,colorscience,filter}`, `x/marshaller/{json,yaml,proto,csv}`, `x/devices/cr30`.
- `x/marshaller/v4l` is linux-only (`//go:build linux`, `x/marshaller/v4l/device.go:1`) and uses `github.com/vladimirvivien/go4vl` (`x/marshaller/v4l/README.md:260-261`). go4vl itself uses cgo for the V4L2 headers (verified by V-SPEC-1: 19 files with `import "C"` in go4vl v0.3.0, e.g. `v4l2/format.go:19`).

## 7. Algorithms (EasyRobot helpers vs PySpectrometer2 vs PySpectrometer3)

**PySpectrometer2 algorithms as recorded** (`SPEC.md:1765-1790`):
- fixed crop `y = H/2 − 40`, 80 px tall;
- **3-row average**;
- peak hold;
- SG filter with window 17, order 7, applied when peak hold is off;
- polyfit: order 2 for 3 points, order 3 for 4+, with R²;
- first-difference peak finder with min-distance and a relative threshold;
- 320 px graph, 10/50 nm graticule, wavelength→RGB.

The Go code ported none of the PySpectrometer2 calibration maths. It deferred to `x/math/colorscience` instead.

| algorithm | EasyRobot implementation | issue | PySpectrometer3 equivalent |
|---|---|---|---|
| pixel→λ | `x/math/colorscience/spd.go:232-374` `SPD.Calibrate`: Catmull-Rom spline through the points, linear extrapolation | Interpolates exactly, so centroid noise propagates. Indices are truncated to int (no sub-pixel). Tangents ignore index spacing. No R². Already documented in `EasyRobot/docs/algorithms/spectrometer-wavelength-calibration.md:27-36`. The spline docs contradict the proto's "polynomial" (`config.proto:90-97`). | `src/pyspectrometer/core/calibration.py:343-390`: Cauchy fit (1/λ² = poly(px)), falling back to a polynomial |
| peaks | `x/math/colorscience/analysis.go:34-80` `Peaks`: strict local max, "prominence" = height above the mean of the two neighbours | Not true prominence. Strict `>` misses flat-topped peaks, which are exactly what **saturated** lines produce. | `src/pyspectrometer/processing/peak_detection.py`, `processing/calibration/detect_peaks.py` |
| auto line ID | `analysis.go:149-300` `DetectCalibrationPoints`: correlation against a reference SPD | never called by the spectrometer | `processing/calibration/hough_matching.py`, `processing/auto_calibrator.py` |
| SG filter | `EasyRobot/x/math/filter/savgol/savgol.go:56-108` | The streaming `Process` looks wrong `[INFERENCE: static trace, not executed]`. The window read starts at `index−half` in a ring whose oldest sample sits at `index`, so coefficients go to a time-rotated window. `index < halfWindow` returns the raw sample on every ring wrap (`:72-74`). `initialized` is set before it is tested (`:59-66`). WORK.md admits it is untested (`WORK.md:620-621`). | `src/pyspectrometer/processing/filters.py` |
| extraction | `calibrate/extract.go:76-83`: mean over all ROI rows of 8-bit gray | Includes background rows and the WarpAffine black fill (the canvas is enlarged without re-centring the translation, `extract.go:31-42`) `[INFERENCE]`. No bias removal. | `src/pyspectrometer/processing/extraction.py:21-27,57-150`: MEDIAN / WEIGHTED_SUM / GAUSSIAN / MAX, per-column bias from top/bottom strips |
| XYZ | `x/math/colorscience/colorscience.go:164-265` `ComputeXYZ` | Always multiplies by the illuminant and normalises Y to 100 (reflective mode only). **No emissive mode**, so a light source or lens-transmitted light would be weighted by D65 twice. Only A, D50 and D65 illuminants plus the 2°/10° CMFs are bundled (`x/math/colorscience/data/`). | `src/pyspectrometer/colorscience/xyz.py` |
| dark/white | `colorscience.go:290-340` `Calibrate`: `(m−d)/(l−d)`, 0 when the denominator is 0 | Correct form. It matches PySpectrometer3 `src/pyspectrometer/export/csv_exporter.py:67-81`. No clamp or epsilon policy. | `src/pyspectrometer/modes/measurement.py:49-72,599-608` |
| reference modes | `internal/correction/SPEC.md:71-74`: lists "subtract" for transmission/reflectance | conceptual error: transmission is a ratio | — |
| ΔE | `x/math/colorscience/color_types.go:133,140,176` | ΔE76, ΔE94 and ΔE2000 are all present. Only ΔE76 is used (`render/patch.go:20`). | `src/pyspectrometer/colorscience/` |
| line tables | `calibrate/targets.go:13-31` | Hg 405.4 and 436.6 are ~0.7 nm off NIST 404.66/435.83. Ar list mixes Ar-ion laser lines (514.5) and weak blue lines and omits the strong 696-812 nm Ar I lines. Ne list omits 640.2/703.2 `[INFERENCE: NIST values from memory]`. | `src/pyspectrometer/data/reference_spectra.py:92-109` (404.66, 435.84, …) |
| auto-exposure | only a "suggested enhancement" (`SPEC.md:1543`) | blocked on trackbars (`WORK.md:874`) | `src/pyspectrometer/processing/auto_controls.py:55,164` |

## 8. Config and measurement schema as a data model

| message (`EasyRobot/proto/types/spectrometer/…`) | useful fields | gaps for the owner's use cases (ND filter, lens, colour) |
|---|---|---|
| `SpectrometerConfiguration` `config.proto:12-26` | source, linearization, window, calibration, range, display, dark, reference, processing, peaks, mask, illuminant, reference library | no versioning field; display settings mixed with physics config |
| `CameraSettings` `:45-53` | id, size, format, fps, `optional gain`, `optional exposure_us` | no bit depth, black level, sensor model or mono flag (OV9281 is 10-bit mono `[INFERENCE]`) |
| `Linearization` `:66-68` | intensity polynomial | Applies to response linearity, which is not spectral sensitivity. PySpectrometer3 has a sensitivity curve (`src/pyspectrometer/processing/sensitivity_correction.py`). |
| `SpectrumWindow` `:71-76` | int centre/size, `rotation_deg`, `flipped` | Int pixels. Stores an AABB, not the strip's own size (`camera.go:122-143`). No perpendicular width or extraction method (PySpectrometer3 stores rotation angle, y-centre and perpendicular width: `src/pyspectrometer/core/calibration.py:291-305`). |
| `WavelengthCalibration` `:92-97`, `CalibrationPoint` `:100-103` | polynomial, points, `r_squared`, method string | `pixel` is **int32** (no sub-pixel). Coefficients are a float32 `types.math.Vector` (`EasyRobot/proto/types/math/vectors.proto:37-39`): a cubic term at px≈1280 gets large relative error `[INFERENCE]`. No timestamp, lamp ID, per-point residuals or model enum (Cauchy). |
| `DarkFrameCorrection` `:143-146`, `ReferenceSpectrum` `:149-153` | enabled + path; ref `mode` string | No exposure/gain recorded *with* the dark/white frames. ND attenuation needs sample and reference normalised by exposure × gain. |
| `ReferenceSpectrumEntry` `:157-165` | inline matrix or path plus format | fine; resolver exists but is unused |
| `IlluminantSettings` `:209-225` | LED type/intensity enum | fits `src/pyspectrometer/hardware/led.py` |
| `SpectrumMeasurement` `measurement.proto:13-25` | embedded config snapshot, metadata, 2×N spectrum, colorimetry, type, illuminant, `dark_spectrum`, `reference_spectrum` | **Good basis.** Missing: per-pixel std/uncertainty, saturation flag/count, units (raw counts vs normalised), reference metadata. |
| `MeasurementMetadata` `:28-40` | timestamp, source, config path, mode, `frame_count`, `exposure_us`, `gain` | exactly the exposure metadata ND/lens work needs; extend it to dark/white |
| `ColorimetryData` `:62-67` | CCT, XYZ, LAB, RGB | no observer, illuminant, white point, Duv or ΔE |
| `ColorPatch(es)` `:81-95` | name, XYZ, LAB, optional spectrum | useful for colour-checker validation |

Also note `spdToMeasurement` (`measure/measure.go:367-404`) fills only timestamp, `source_type="sensor"` and `MODE_SINGLE`. Even averaged runs are labelled single and `frame_count` is never set.

## 9. EasyRobot ↔ PySpectrometer3 feature map

| capability | EasyRobot | PySpectrometer3 |
|---|---|---|
| capture | gocv via `cmd/display/source` | `src/pyspectrometer/capture/{opencv,picamera}.py` |
| ROI / angle | contour detection plus click-to-fix (`calibrate/camera.go:543-772`) | gradient `detect_angle` (`processing/extraction.py:391`) plus a calibration preview (`display/calibration_preview.py`) |
| extraction | mean of rows (`calibrate/extract.go`) | 4 methods plus bias removal (`processing/extraction.py`) |
| wavelength calibration | none in the app (spline helper unused) | Cauchy/poly (`core/calibration.py`), auto line matching (`processing/calibration/*`) |
| peaks | `SPD.Peaks` (display only) | `processing/peak_detection.py`, `display/peaks.py`, `display/peak_width.py` |
| dark/white, T/A | spec only plus the proto | `modes/measurement.py`, `export/csv_exporter.py:61-84` |
| sensitivity correction | none (only an intensity linearisation proto) | `processing/sensitivity_correction.py`, `sensitivity_curve_fit.py` |
| AE/AG | none | `processing/auto_controls.py` |
| colorimetry | `x/math/colorscience` plus patch ΔE76 (CR30 only) | `modes/colorscience.py`, `colorscience/*.py` |
| waterfall | spec only | `modes/waterfall.py`, `display/waterfall.py` |
| Raman / fluorescence | stub subcommands; fluorescence-decay proto | `modes/raman.py`, `processing/raman.py` (no fluorescence) |
| LEDs | proto enum only | `hardware/led.py` |
| config | proto (YAML/JSON/PB) | TOML (`config.py`, `core/calibration_io.py`) |
| export | CSV/JSON/PB, 2×N | rich CSV with dark/white/sensitivity columns, graph PNG (`export/`) |
| external colorimeter | CR30 serial driver | none |
| offline viewer | none | `csv_viewer/` |

## 10. Keep / adapt / drop for the pure-Go PySpectrometer3 port

| item | verdict | why |
|---|---|---|
| `x/devices/cr30` + `acquirer/cr30.go` (`x/devices/cr30/device.go`, `internal/acquirer/cr30.go`) | **keep** (fix aliasing) | pure Go; colour ground truth for the reflected-colour use case |
| `Acquirer`/`Spectrometer` interface (`acquirer.go:19-53`, `x/devices/spectrometer.go:17-38`) | **adapt** | Good "destination buffer" idea. Extend for a camera source (exposure/gain/frame metadata). Replace `map[string]interface{}` config with typed structs. |
| `measurement.proto` / `config.proto` | **adapt** | Use it as the starting schema. Add sub-pixel/float64 calibration, model enum, dark/white metadata, units, saturation and uncertainty. Decide TOML vs proto (PySpectrometer3 is TOML). |
| marshallers `x/marshaller/{json,yaml,proto,csv}` | **keep** | pure Go; already used by the loader/saver |
| `config/loader.go`, `saver.go`, `resolver.go` | **keep/adapt** | small and pure Go; wire up the resolver |
| `config/validator.go` | **adapt** | imports `x/marshaller/gocv` (`internal/config/validator.go:14`); rewrite `checkCameraIDExists` (`:393-398`, calls `gocv.NewUnmarshaller()`) to enumerate cameras without gocv |
| `colorscience.ComputeXYZ`, `ToLAB`, ΔE2000, CCT | **adapt** | add an emissive (no-illuminant) mode; prefer float64; check against colour-science / PySpectrometer3 output |
| `colorscience.Calibrate(dark, light)` | **keep** | correct T/R form |
| `SPD.Calibrate` (Catmull-Rom) | **drop as default** | port PySpectrometer3 Cauchy/poly with sub-pixel centroids and residuals |
| `SPD.Peaks`, `DetectCalibrationPoints` | **drop** | port PySpectrometer3 peak detection and Hough matching instead |
| `x/math/filter/savgol` | **drop or fix plus test** | likely broken streaming path (§7) |
| `calibrate/targets.go` | **drop** | use `src/pyspectrometer/data/reference_spectra.py` values |
| ROI fix/flip UX and `BoundingBoxState` (`camera.go:25-120`) | **adapt** | the idea fits a touch screen: tap to fix, tap to flip. Store float centre, strip length/width and angle; no AABB round-trip. |
| contour strip detector (`camera.go:543-772`) | **drop** | OpenCV-specific; PySpectrometer3's gradient method suits a full-width strip |
| gocv render/display/source/destination, `tensor/gocv` | **drop** | the reason the attempt stalled |
| cobra CLI layout (`main.go`) | **keep** | a headless CLI is useful on the Pi and Mac |
| per-type stub subcommands (`main.go:178-248`), fluorescence-decay proto | **drop** | no implementation; PySpectrometer3 uses modes |
| SPEC/PLAN/REVIEW/WORK documents | **drop** (archive) | they describe a gocv-centric design; WORK.md progress % claims are not backed by code |

## Improvement candidates

| # | candidate | evidence (path:line) | value (H/M/L) | effort (S/M/L) | notes |
|---|---|---|---|---|---|
| 1 | Build the port as pure Go with no cgo at all; keep camera, UI and maths in separate packages so the maths/IO core compiles on darwin, linux/arm64 and with `CGO_ENABLED=0` | `EasyRobot/go.mod:16`; `measure/measure.go:14` (render → gocv); `INSTALL_GOCV.md:9-11` | H | M | The root cause of the stall: the serial-only CR30 path still linked OpenCV. |
| 2 | Add darwin serial support, or use a cross-platform serial library, before planning the Mac rig on EasyRobot code | `EasyRobot/x/devices/serial_stub.go` (empty); `serial_linux.go:33,225`; `internal/acquirer/cr30.go:67`; `ports/ports.go:13` | H | S | Bug (High for Mac): `cmd/spectrometer` cannot compile on macOS `[INFERENCE]`. |
| 3 | Fix CR30 button-mode averaging: copy each reading out of `listenerMatrix` | `internal/acquirer/cr30.go:185-200`; `measure/measure.go:154-188` | M | S | Bug (Medium): silent wrong averages plus a data race `[INFERENCE]`. |
| 4 | Use the PySpectrometer3 calibration model (Cauchy/poly, sub-pixel, residuals, R²) instead of Catmull-Rom; store coefficients as float64 | `x/math/colorscience/spd.go:232-374`; `config.proto:92-103`; `vectors.proto:37-39`; `src/pyspectrometer/core/calibration.py:343-390` | H | M | int32 pixels and float32 coefficients lose precision. |
| 5 | Add an emissive XYZ mode (no illuminant multiplication, absolute or relative Y) | `x/math/colorscience/colorscience.go:209-262` | H | S | Needed for light-source and lens-spectrum use cases. The current path is reflectance-only. |
| 6 | Record exposure/gain/frame count with dark and white frames as well as the sample; normalise by exposure × gain when computing T | `measurement.proto:20-21,38-39`; `config.proto:143-153` | H | S | ND attenuation needs exposure-normalised ratios when the reference and the sample can't use the same exposure. |
| 7 | Replace the full-width AABB window with an oriented strip (float centre, length, perpendicular width, angle) | `calibrate/camera.go:122-225,706-709`; `config.proto:71-76` | M | S | Bug (Low/Med): the saved AABB grows on each load/save cycle when angle ≠ 0 (rotated-corner AABB of an AABB) `[INFERENCE]`. |
| 8 | Extract from 10-bit raw mono buffers with bilinear sampling along the strip axis plus a bias strip; avoid 8-bit BGR | `calibrate/extract.go:55-83`; `src/pyspectrometer/processing/extraction.py:57-150` | H | M | WarpAffine canvas/translation mismatch adds black fill to the row mean `[INFERENCE]`. |
| 9 | Don't reuse `x/math/filter/savgol` without tests; port PySpectrometer3 filters with golden vectors from the Python output | `EasyRobot/x/math/filter/savgol/savgol.go:56-84`; `WORK.md:620-621` | M | S | Likely bug (Medium if reused): a rotated window and raw passthrough on each ring wrap `[INFERENCE]`. |
| 10 | Peak finder must handle plateaus (saturated lines) and use true prominence | `x/math/colorscience/analysis.go:49-62` | M | S | Strict `>` drops flat-topped peaks. |
| 11 | Replace the line tables with NIST values from `reference_spectra.py` | `calibrate/targets.go:13-31`; `src/pyspectrometer/data/reference_spectra.py:92-109` | M | S | Hg 405.4/436.6 are ~0.7 nm off; the Ar set is mixed `[INFERENCE]`. |
| 12 | Avoid adopted-Mat double close if any gocv-era code is reused for a Mac prototype | `calibrate/camera.go:464,507`; `EasyRobot/x/marshaller/gocv/display_writer.go:652-660` | L | S | Bug (Medium; moot after dropping gocv): the tensor adopts `mat`, the display releases it, then `mat.Close()` runs again `[INFERENCE]`. |
| 13 | Fill measurement metadata properly (mode, frame_count, source) | `measure/measure.go:391-395` | M | S | Averaged runs are labelled `MODE_SINGLE`; `source_type` is hard-coded. |
| 14 | Use ΔE2000 (already implemented) for colour comparisons | `render/patch.go:20`; `x/math/colorscience/color_types.go:176` | M | S | ΔE76 is perceptually poor. |
| 15 | Treat the CR30 as the validation reference: measure the same patches with the CR30 and the camera spectrometer and report ΔE | `measure/measure.go:451-518`; `measurement.proto:81-95` | M | M | Gives an objective accuracy check for the reflected-colour use case. |
| 16 | Remove the reference "subtract" mode for transmission/reflectance from any carried-over spec | `internal/correction/SPEC.md:71-74` | L | S | conceptual error |
| 17 | Minor CR30/CLI fixes: double `Connect`, unrecoverable `Stop` timeout, dead code | `cr30.go:88,250-255`; `measure.go:70,191-192`; `main.go:251-266`; `camera.go:813-815` | L | S | — |

## Open questions for the owner

1. CR30: which vendor/model is it? Does it output reflectance factor 0-1 or %, and under which internal illuminant/geometry? The code reads raw float32 (`x/devices/cr30/device.go:344-356`). The scale affects LAB/ΔE.
2. Is the Mac fibre rig expected to reuse EasyRobot `x/devices` (darwin serial is missing), or is the port a standalone module?
3. Should the port's config/measurement format be TOML (PySpectrometer3), proto (EasyRobot), or both? Is cross-compatibility with existing PySpectrometer3 CSV/TOML files required?
4. Is the AS734x "sensor" source (`config.proto:38-42,56-62`) still wanted, or is the camera the only spectral source?
5. Are the planned LED illuminants (D65/R/G/B/UV; `config.proto:217-225`) part of the 3D-printed box, and which GPIO/driver does it use (PySpectrometer3 has `hardware/led.py`)?
6. Why did the Go attempt stop: OpenCV build on the Pi only, or also missing raw 10-bit/exposure control through gocv `VideoCapture` for the OV9281?
