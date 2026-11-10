# Capture pipeline, trace modes and export — static analysis

Scope: PySpectrometer3 @ `845c232`. Everything here comes from reading the code; nothing was run. Paths are relative to the repo root. `[INFERENCE]` marks a claim that does not come straight from code I read, such as libcamera/OpenCV driver behaviour or sensor facts.

Related docs: calibration, dark/white and sensitivity in depth → calibration analysis; colour science → use-case doc. This doc covers only what those features capture and output.

---

## 1. Capture backends

### 1.1 Contract (`src/pyspectrometer/capture/base.py`)

| Item | Behaviour | Evidence |
|---|---|---|
| Frame format | Every backend returns 2-D `uint16`, linearly scaled to 0..65535 (`CAPTURE_UINT16_MAX`) | `src/pyspectrometer/capture/base.py:7-8,76-83` |
| Scaling | `x * 65535/in_max`, `rint`, clip. Linear, so downstream divides by 65535 | `src/pyspectrometer/capture/base.py:11-19` |
| Mirror | `np.fliplr` after scaling, when `flip_horizontal` is set | `src/pyspectrometer/capture/base.py:22-24`, `src/pyspectrometer/capture/picamera.py:281-282`, `src/pyspectrometer/capture/opencv.py:396-397` |
| ABC | `width/height/gain/is_running/start/stop/capture`. **`exposure` is not in the ABC**: callers use `getattr(camera,"exposure",…)` | `src/pyspectrometer/capture/base.py:27-83`, `src/pyspectrometer/core/mode_context.py:121-126` |

**Commit `df5465b` ("camera always capture uint16")** moved every backend to 0..65535. The README still says "Pipeline expects 0–1023" (`README.md:86`), and extraction docstrings still talk about "0-1023 for 10-bit" (`src/pyspectrometer/processing/extraction.py:215-222,246,276,303`). Both are stale. The live code always divides by 65535 (`src/pyspectrometer/spectrometer.py:184-185`).

### 1.2 Picamera2 backend (`src/pyspectrometer/capture/picamera.py`) — Pi / OV9281

| Aspect | Behaviour | Evidence |
|---|---|---|
| Mode selection (mono) | Picks the sensor mode with `bit_depth >= requested` (10 or 16) that is closest in size to the request, preferring more pixels on ties. Then **raw stream** plus a full-size YUV420 main stream | `:145-193` |
| Frame size changes | Raw path overwrites `_width/_height` with the sensor-mode size | `:186` |
| Fallback | Tries `Y16 → Y10 → Y8 → YUV420`, then RGB888 colour (8-bit). `--color` forces RGB888 | `:195-232`, `src/pyspectrometer/__main__.py:291` |
| RAW10 unpack | Vectorised MIPI CSI-2 unpack (4 px / 5 B). Packing is detected from row stride. A `uint16` frame is used as-is and cropped | `:285-418` |
| Output scale | `in_max = 2^actual_bit_depth − 1` → 0..65535 | `:279-280` |
| Frame timing | `FrameDurationLimits = (1e6/fps, 10 s)`, fps default 30 | `:116-119`, `src/pyspectrometer/config.py:353` |
| Gain | `AnalogueGain`, clamped to `config.gain_min..gain_max` (0..50 by default). Set at start | `:49-54,136`, `src/pyspectrometer/config.py:350-352` |
| Exposure | `ExposureTime` µs, min 100, no upper cap. **Only sent when the setter is called.** `start()` never sets `ExposureTime` and never sets `AeEnable` | `:61-66,135-136` |
| Buffering | `capture_array()` blocks, one frame per call. Default Picamera2 buffer count is used `[INFERENCE]` | `:258-262` |
| Logging | Prints sensor modes and the chosen config at start | `:107-133` |

Risks:
- **The reported exposure can be fiction.** `_exposure=10000` is only a default (`:27`). The UI shows 10000 µs at start (`src/pyspectrometer/modes/base.py:208`) but never writes it to the camera. Until someone moves the E slider or turns on AE, libcamera AGC/AEC is still free-running `[INFERENCE: libcamera fixes only controls that were explicitly set]`. CSV `Exposure` metadata comes from the same property (`src/pyspectrometer/modes/measurement.py:238`). Actual exposure/gain is never read back from request metadata (no `capture_metadata` anywhere — grep).
- **Size mismatch.** `--width` defaults to 1280, which forces height 720 (`src/pyspectrometer/__main__.py:103-106`, `src/pyspectrometer/config.py:616-618`). The raw path then switches to the closest sensor mode (OV9281 is 1280×800 `[INFERENCE]`). `__main__` prints "uncalibrated" when sizes differ (`src/pyspectrometer/__main__.py:339-344`). However, `load_calibration=False` is passed to `Spectrometer` and never used (`src/pyspectrometer/spectrometer.py:67`, unconditional `self._calibration.load()` at `:709`), so a calibration made at a different geometry is applied silently.
- A YUV420 main stream at full raw size is configured alongside the raw stream, even though only raw is read (`:187-189`). On a Pi Zero 2 W this is wasted ISP/memory bandwidth `[INFERENCE]`.
- Y8/YUV420 fallback: `capture_array()` for YUV420 returns an (H·1.5)×W plane, which is not cropped (`:262-277`) `[INFERENCE on Picamera2 shape]`. This only matters if no ≥10-bit mode exists.

### 1.3 OpenCV backend (`src/pyspectrometer/capture/opencv.py`) — webcam / V4L / RTSP / HTTP MJPEG

| Aspect | Behaviour | Evidence |
|---|---|---|
| Source | int index, `v4l:/dev/videoN`, or any URL. A non-int source counts as a *stream* | `:38-47,104` |
| Open | Windows local: DSHOW then MSMF. Everything else: `cv2.VideoCapture(src)` with the default backend | `:189-214` |
| Format | `BUFFERSIZE=1`, W/H/FPS, tries FOURCC `GREY, Y800, Y16, YUY2, YUYV, NV12`, `CONVERT_RGB=0` | `:216-234` |
| Grey extraction | Native-shaped 2-D frame; Y16; flat YUY2 (Y = even bytes); BGR→gray; 2-ch | `:338-369` |
| Scale | `in_max = 65535` for uint16, else 255 | `:394-395` |
| `bit_depth` property | Hard-coded `8`, even for Y16 | `:148-150` |
| Exposure | Converted to **integer `round(log2(seconds))`** clamped to [−13, −1], so only power-of-2 steps (… 0.5, 1, 2, 4 … ms) | `:16-19,62-64,137-142` |
| Manual exposure | On first exposure set, tries `AUTO_EXPOSURE` values `1, 0.25, 0` | `:323-334` |
| Gain | Probed (+5 then read back). Only applied if the probe worked | `:272-286,126-131` |
| Thread safety (f51cc3e) | `set()` calls are queued and applied inside `capture()` to avoid MSMF deadlock | `:108-110,290-307,378` |
| Windows | Opens the **blocking** driver settings dialog at every start | `:174-175,311-319` |
| Streams | Exposure is never set (`_is_stream`). The gain probe is skipped | `:140,238,274` |
| Black-frame rejection | Up to 5 reads. A frame with **mean < 1.0 (8-bit)** is discarded; sleeps `max(50 ms, 1.5×exposure)` between reads, then raises | `:21-26,400-411,379-381` |
| Listing | Probes indices 0..9 → "Index i (backend)". `--list-cameras` | `:67-80`, `src/pyspectrometer/__main__.py:228-231`, `src/pyspectrometer/cli.py:325-333` |

Risks (these matter for the Mac rig):
- The log2-seconds convention is DSHOW/MSMF-specific. On V4L2, `CAP_PROP_EXPOSURE` usually maps to `exposure_time_absolute` in 100 µs units, and AVFoundation on macOS generally ignores it `[INFERENCE]`. **Exposure control from the Mac is therefore very likely non-functional**, yet the UI slider and CSV metadata still report the requested value.
- **Dark frames get rejected.** With the lens capped, an 8-bit webcam frame has mean < 1, so 5 retries fail and `RuntimeError` is raised (`:408-411`). The capture thread swallows the exception and loops (`src/pyspectrometer/spectrometer.py:178-181`), so no frame ever arrives. Taking a dark reference can be impossible.

### 1.4 Remote mode: `scripts/stream_camera.py`

| Aspect | Behaviour | Evidence |
|---|---|---|
| Server | `http.server` + ThreadingMixIn. `/index.html` and `/stream.mjpg` (multipart JPEG) | `scripts/stream_camera.py:37-122` |
| Capture | Picamera2 `Capture`, width 640 (→400) or 1280 (→720 requested) | `:158-161,253-259` |
| Optional AE/AG on the Pi | `--ae/--ag`, driven by `ExtractionMethod.MAX` with `max(max_in_roi, max_in_frame)` | `:178-228` |
| Encoding | `uint16 → uint8` (`*255/65535`) → BGR → `cv2.imencode(".jpg")` at default quality | `:230-233`, `src/pyspectrometer/utils/display.py:6-24` |
| Client | `python -m pyspectrometer --camera http://<pi>:8000/stream.mjpg` → OpenCV backend, `_is_stream=True` | `:9-10`, `src/pyspectrometer/capture/opencv.py:104` |

Consequences: the remote path is **8-bit, lossy JPEG with chroma upsampled to BGR**, which loses the 10-bit dynamic range and linearity at low counts. There is no control channel, so exposure/gain set on the client are no-ops (`src/pyspectrometer/capture/opencv.py:140`). Client-side AE/AG "adjust" a value that never reaches the Pi, and the client's metadata records the wrong exposure. FFMPEG-backed MJPEG has its own buffering that `BUFFERSIZE=1` does not control `[INFERENCE]`. Not suitable for quantitative work. A Mac rig with a local USB camera uses §1.3 instead.

### 1.5 Capture threading and latency (`src/pyspectrometer/spectrometer.py`)

- A background thread calls `camera.capture()` in a loop into a `Queue(maxsize=1)` and drops the stale frame when full (`:168-181,724-728`). The main loop polls `get_nowait()` (`:737-740`).
- **When AE or AG is on, the main thread also calls `camera.capture()` directly** (`:733-735`) while the background thread keeps running. Two threads then call `capture()` on the same device and steal frames from each other. `cv2.VideoCapture` is not thread-safe `[INFERENCE]`. The "frame matches the exposure we set" premise (`:734`) also ignores the multi-frame control latency in libcamera; the controller itself skips 4 frames (`src/pyspectrometer/processing/auto_controls.py:27-28`).
- The main loop redraws every iteration, new frame or not, with only `cv2.waitKey(1)` in between (`:778-786`). This busy-loops the CPU, which is significant on a Pi Zero 2 W `[INFERENCE]`.
- Capture progress is `elapsed / exposure` since the last frame and drives the Rec/Play pie (`:771-776`, `src/pyspectrometer/display/renderer.py:1435-1438`).

---

## 2. Frame → spectrum (`src/pyspectrometer/processing/extraction.py`, `spectrum_transform.py`, `extractor_params.py`)

Per frame, `SpectrumExtractor.extract(frame, max_val=65535)` runs these steps (`extraction.py:150-206`):

1. **Rotate.** `warpAffine` about the frame centre by `rotation_angle`, `INTER_LINEAR`, `BORDER_REPLICATE`. Skipped if |angle| < 0.01° (`spectrum_transform.py:177-201`). This is a full-frame warp every frame.
2. **Gray float32.** BGR→gray, or the mono frame cast to float32 (`extraction.py:208-229`).
3. **Strip extraction** over rows `[y_c − w/2, y_c + w/2]`, w = perpendicular width (5..100, default 20) (`extraction.py:107-108,243-363`):

| Method | Algorithm | Note |
|---|---|---|
| `WEIGHTED_SUM` (default) | Per-column bg = 10th percentile. `w_i = max(roi−bg,0)/Σ`. Result = `Σ roi·w_i` (a **weighted mean** that includes bg, not a sum). Falls back to `max(roi)` where Σ≈0 | `:273-298`. Docstring claims "best S/N" (`:66`); a weighted mean gives no √N gain over the plain mean `[INFERENCE]`. The `max` fallback in flat/dark columns lifts the noise floor |
| `MEDIAN` | `np.median` over rows | `:243-258` |
| `GAUSSIAN` | `scipy.curve_fit` per column (`maxfev=50`), warm-started from the *previous column's* centre/σ; returns amplitude | `:300-363`. 1280 fits per frame — not viable on a Pi `[INFERENCE]` |
| `MAX` | Max over rows | `:260-271`; used by the stream AE |

4. **Frame black level.** Per column, mean of the top 8 and bottom 8 rows of the rotated frame, averaged, then subtracted and clipped at 0 (`:130-148,176-178`; config `frame_black_strip_height=8`, `src/pyspectrometer/config.py:537`). This always runs and cannot be turned off. Stray light or glare in the top/bottom rows is subtracted as "black".
5. **Normalise** `/65535` → 0..1+. Also `max_in_roi` (strip, after black subtraction) and `max_in_frame` (raw gray) (`:182-193`).
6. **Preview crop.** Band of `crop_height = display.preview_height` around `y_c`, converted to uint8 BGR (`:372-389`, `extractor_params.py:61`).

**Auto-level / auto-centre Y** (calibration `LVL` button, `src/pyspectrometer/modes/calibration.py:346-349`): Sobel gradient magnitude → adaptive mask (5× top/bottom noise, then p95, then p99 fallbacks) → magnitude-weighted PCA of the strong points → principal axis angle folded into ±45°. The image is rotated by that angle and the row with the largest Σ|∂x| becomes `y_c` (`spectrum_transform.py:19-53,74-163`). It produces a 3-panel visualisation (`extraction.py:422-514`). Correction = −orientation (`spectrum_transform.py:166-174`).

**Saturation detection:** none in the UI (no "saturat"/"clip" anywhere under `src/pyspectrometer/display/` — grep). Saturation only feeds AE through `max_in_roi`, which is computed from the extraction method's value. With `WEIGHTED_SUM` that value is below the peak pixel, so individual pixels can clip while AE still sits in its 0.80–0.90 band (`src/pyspectrometer/processing/auto_controls.py:17-18`).

**Parameters at runtime:** `ExtractorBuildParams.from_config` is the only mapping (`extractor_params.py:36-64`). At run start the calibration overrides rotation, `y_c` and width (`src/pyspectrometer/spectrometer.py:709-712`). Only `LVL` (angle/`y_c`) changes them from the GUI. There is **no GUI control for extraction method or perpendicular width**, and the keyboard bindings for them are dead (§6.3). `spectrum_y_center=0` means "auto" (`extractor_params.py:53`), so row 0 cannot be selected. Minor.

---

## 3. Processing pipeline and order of operations

The pipeline object is `[NormalizationProcessor, SavitzkyGolayFilter(enabled=False), PeakDetector]` (`src/pyspectrometer/bootstrap.py:78-102`). `ProcessingPipeline.run` applies the enabled processors in order (`src/pyspectrometer/processing/pipeline.py:81-93`).

**Actual per-frame order, verified in code:**

| # | Step | Where | Notes |
|---|---|---|---|
| 1 | Extract (rotate, strip method, −frame-black, /65535) | `src/pyspectrometer/spectrometer.py:184-188` | §2 |
| 2 | **Freeze**: replace with `frozen_intensity` | `:190-191` | Each mode chooses a different stored array (§4.2) |
| 3 | **Peak hold (Max)**: running `np.maximum` | `:193-198` | Applied *before* accumulation and dark |
| 4 | Calibration mode: `accumulate_spectrum` only | `:200-205` | No dark/white in calibration |
| 4' | Other modes: `mode.process_spectrum` = avg/acc → dark → white → (ABS) | `:206-215` | `src/pyspectrometer/modes/measurement.py:483-513` |
| 5 | Snapshot `last_intensity_pre_sensitivity` | `:217` | **This is what CSV "Measured" stores by default** |
| 6 | **Sensitivity** `apply()`: ÷ peak-normalised curve, then **÷ own max (peak → 1.0)** | `:219-220`, `src/pyspectrometer/processing/sensitivity_correction.py:148-180` | On by default (`src/pyspectrometer/core/mode_context.py:94`), off in calibration (`src/pyspectrometer/spectrometer.py:151-152`) |
| 7 | **Normalization** none / max / log (60 dB), using the visible viewport for the peak | `src/pyspectrometer/processing/normalization.py:75-102` | Added in 1f34ea6, log mode in 845c232 |
| 8 | Savitzky–Golay (17/7) — **disabled, no UI enables it**. When on, it clips to [0,1] | `src/pyspectrometer/bootstrap.py:89`, `src/pyspectrometer/processing/filters.py:133-158` | Only the CSV viewer and bootstrap mention `enabled`; both set it False (grep) |
| 9 | PeakDetector (+ click-to-include region merge) | `src/pyspectrometer/spectrometer.py:255-282` | |
| 10 | Mode `transform_spectrum_data` (Raman → cm⁻¹) | `:746` | |

Consequences for the owner's use cases:
- **With `S` on (the default), every displayed or PDF/SVG "corrected" trace is peak-normalised to 1** (`sensitivity_correction.py:176-178`). The docstring says "renormalise to the *input* peak" (`:153-157`), but the code divides by the corrected max. Absolute intensity, and therefore ND attenuation, is lost on screen even with `Nrm=none`. Worse, with a white reference, step 6 is applied to a transmittance ratio: a flat T=0.1 ND filter becomes `(0.1/sens)/max → peak 1.0`. The sensor response already cancels in (S−D)/(W−D), so dividing by it again is wrong.
- The Y axis has been locked to [−0.05, 1.0] since 845c232, and autoscale is never re-enabled (`src/pyspectrometer/display/renderer.py:38-39,230,408-418`; no `_y_autoscale = True` anywhere). Acc sums with `Nrm=none` would go off-scale, so Acc forces `max`/`log` (`src/pyspectrometer/modes/base.py:355,362-370`).
- Dark/white correction clips to [0,1] (`src/pyspectrometer/processing/reference_correction.py:27,47`), so T > 1 (noise, or a sample brighter than the white) cannot be represented.

---

## 4. Trace capture features

### 4.1 Integration: Avg / Acc / Max (`src/pyspectrometer/modes/base.py`)

| Feature | Semantics | Evidence | Issues |
|---|---|---|---|
| Avg | Running mean since toggle-on: `sum/N`, unbounded N | `:410-420,434-465` | No target N and no auto-stop. Not reset on exposure/gain/AE change or when refs are set |
| Acc | Running raw sum, unbounded. In Acc, dark is subtracted per frame *before* adding | `:422-432,452-453` | Units scale with N — see the dark/white interaction below |
| Max (peak hold) | `np.maximum` over frames, applied pre-accumulation | `src/pyspectrometer/spectrometer.py:193-198`, `src/pyspectrometer/modes/base.py:249-258` | Records `PEAK` as the acq label (`:395-396`) |
| Acq label | `LIVE` / `AVG n` / `ACC n` / `PEAK` stored with each reference and with the measured trace | `src/pyspectrometer/modes/base.py:388-403` | Good for provenance |

**Acc × dark/white is not unit-consistent (Measurement, Waterfall, Color Science):**
- A dark captured in Acc mode is `Σ_Nd raw` (`_get_raw` → accumulated, `src/pyspectrometer/modes/base.py:467-475`). It is then subtracted from *each* frame, which drives everything to 0.
- A white captured in Acc mode is `Σ_Nw (W−D)`. Correction is then `Σ_N(S−D) / (W_acc − D)` (`src/pyspectrometer/processing/reference_correction.py:12-27`), so D is subtracted twice and the ratio grows ∝ N/Nw while the measurement keeps accumulating, until it clips at 1.
- **Raman Acc** returns `clip(sum, 0, 1)` (`src/pyspectrometer/modes/raman.py:221-222`). Once N·peak > 1 the trace saturates; normalisation runs later and cannot recover it.

### 4.2 Freeze / playback

| Mode | Button (action) | Frozen array | Problem |
|---|---|---|---|
| Measurement | `Rec` (`capture`) | `last_intensity_accumulated` (post-acc; pre-dark, except in Acc with a dark set, where the dark is already subtracted per frame) | Frozen data still goes through `process_spectrum`. In **Acc** it is re-added every new frame, so the sum grows and the dark is subtracted again (`src/pyspectrometer/modes/measurement.py:130-160`, `src/pyspectrometer/spectrometer.py:206-210`) |
| Waterfall | `Play` (`capture`) | same as Measurement | `last_raw_intensity` becomes the frozen array, so frozen rows keep being appended to the CSV buffer and REC (`src/pyspectrometer/spectrometer.py:207,749-755`) |
| Raman | `Play` (`freeze`) | `last_data.intensity`, i.e. **post-sensitivity, post-normalisation** | Dark and sensitivity are applied a second time (`src/pyspectrometer/modes/raman.py:122-131`) |
| Color Science | `Play` (`freeze`) | `last_raw_intensity` (single frame, pre-avg) | Throws away the averaging (`src/pyspectrometer/modes/colorscience.py:444-459`) |
| Calibration | `Play` (`freeze`) | `last_intensity_pre_sensitivity` | OK (`src/pyspectrometer/modes/calibration.py:524-533,614-630`) |

AE/AG are suspended while frozen (`src/pyspectrometer/core/mode_context.py:112-113`). The waterfall display stops updating while frozen (`src/pyspectrometer/display/renderer.py:1023-1024`).

### 4.3 References, overlays, absorption

- **Dark/White** (Drk/Wht toggles): set from the current post-accumulation raw; pressing again clears (`src/pyspectrometer/modes/measurement.py:176-212`). References are never invalidated by exposure/gain changes (the only resets are the toggles — grep `dark_spectrum = None`). `SpectrumData.standardized_intensity()` exists for E×G normalisation but is never called (`src/pyspectrometer/core/spectrum.py:103-119`; grep).
- **ABS** (needs white): `A = −log10(max(T, 1e-10))`, displayed as `clip(A/4, 0, 1)`, so OD range is 0–4 (`src/pyspectrometer/modes/measurement.py:507-511`; same in Color Science `colorscience.py:299-302` and the viewer `src/pyspectrometer/csv_viewer/mode.py:156-159`). The A/4 value replaces the trace and flows into the CSV "Measured" column (§5.2).
- **Ovrl** (raw overlay): dark/white/measured on a shared max (`src/pyspectrometer/modes/overlay_utils.py:6-35`). **Bug — crash:** `ctx.last_intensity_accumulated or ctx.last_raw_intensity` (`src/pyspectrometer/modes/measurement.py:524`, added a3694d8f 2026-05-23) evaluates an ndarray as a bool and raises `ValueError` on the first frame once Ovrl is on. `last_intensity_accumulated` is always an array after the first frame (`src/pyspectrometer/spectrometer.py:212-215`). The main loop has no handler (`src/pyspectrometer/spectrometer.py:777-788`), so the app exits. The same line is in Color Science's Overlay (`src/pyspectrometer/modes/colorscience.py:338`); Waterfall has no overlay button.
- **Load+** reads a CSV via `csv_viewer.loader`; **Cap+** snapshots the current accumulated trace; **ClrOv** clears both (`src/pyspectrometer/modes/measurement.py:290-340`). Overlays are re-corrected with their own (or the session's) dark/white, then sensitivity (`src/pyspectrometer/core/spectrum_overlay.py:99-154`). Because Measurement's CSV "Measured" is already corrected (§5.2), **Load+ of a Measurement CSV saved with refs applies dark/white twice**. With the embedded sensitivity column, overlays are also normalised to peak 1 (`spectrum_overlay.py:76-91`).
- **Reference SPD overlay** (library/file): `reference_manager.get_interpolated` → `display.state.reference_spectrum` (`src/pyspectrometer/modes/base.py:171-175`). Measurement clears it at start (`src/pyspectrometer/modes/measurement.py:411-412`).
- **`docs/SPECTRUM_TRACE_MODEL.md` vs code:** the doc is a *proposal* (SpectrumTrace, AcquisitionMeta, MarkerController, draw_trace_layers). **None of it is implemented** (0 grep hits under `src/`). The allocation hotspot it describes (per-point Python list for polylines) is still there (`src/pyspectrometer/display/overlay_utils.py:48-56`).

### 4.4 Peaks, markers, cursors

| Control | Action | Evidence |
|---|---|---|
| Pks | Toggle peak labels/lines. When peaks are off, a graph click places markers | `src/pyspectrometer/modes/base.py:305-312`, `src/pyspectrometer/modes/measurement.py:379-381` |
| Snp | Snap markers to peaks | `src/pyspectrometer/modes/measurement.py:113-117` |
| Pkd | Show FWHM under labels | `:107-111`; widths via `peak_widths_nm` (`src/pyspectrometer/export/csv_exporter.py:51`) |
| Clr | Clear markers and the click-include region | `:124-128` |
| Click (peaks on, default) | Adds a "peak include region" around the click (half-width from config) | `src/pyspectrometer/display/renderer.py:509-533`, `src/pyspectrometer/spectrometer.py:255-282` |
| Drag with ZX/ZY visible + zoomed | Pan | `src/pyspectrometer/display/renderer.py:492-497` |
| Right-click | Only used by the CSV viewer | `src/pyspectrometer/display/renderer.py:542-545`, `src/pyspectrometer/csv_viewer/mode.py:136` |
| Metadata | Up to 10 markers (λ, I); `Markers_dL_nm`/`dI` for the first two; peaks with FWHM | `src/pyspectrometer/export/csv_exporter.py:18-57` |

There is no hover-free cursor readout for touch: cursor tracking needs `EVENT_MOUSEMOVE` (`src/pyspectrometer/display/renderer.py:436-438`).

---

## 5. Modes

### 5.1 Per-mode summary

| Mode | Purpose | process_spectrum | Outputs | Evidence |
|---|---|---|---|---|
| **Measurement** | General SPD, refl/trans/abs, overlays | avg/acc → (S−D)/(W−D) (Acc: per-frame D, then ÷(W−D)) → ABS | CSV (Measured/Dark/White/Overlay_*/Sensitivity), SVG/EPS, PDF | `src/pyspectrometer/modes/measurement.py:483-513,265-288` |
| **Waterfall** | Time series; subclass of Measurement | same as Measurement | Snapshot CSV (rows = **single-frame raw**, buffer 3×graph_height), REC streaming CSV, PNG | `src/pyspectrometer/modes/waterfall.py:25-166`, `src/pyspectrometer/spectrometer.py:749-755` |
| **Raman** | λ → cm⁻¹ (`(1/λL − 1/λ)·1e7`), dark only | avg/acc → −D; Acc → clip(0,1) (bug) | CSV with "Wavenumber" column | `src/pyspectrometer/modes/raman.py:208-239`, `src/pyspectrometer/processing/raman.py:24-29`, `src/pyspectrometer/export/csv_exporter.py:440` |
| **Color Science** | Refl/Trans/Illum colourimetry, swatches | avg/acc → Refl/Trans (S−D)/(W−D) or Illum ÷max(W−D) | CSV (+swatch columns, raw measured), PDF (per swatch). **SVG button is dead** (§5.3) | `src/pyspectrometer/modes/colorscience.py:233-304,685-704` |
| **Calibration** | λ calibration, LVL, sensitivity CRR | accumulate only | Calibration CSV (`pixel,intensity,reference_*,calibrated_*`), save/load cal to config | `src/pyspectrometer/modes/calibration.py:474-496,614-630`, `src/pyspectrometer/export/csv_exporter.py:533-585` |
| **CSV viewer** (`--csv`) | Offline view, CalcSens, offline cal | (I−D)/(W−D) on loaded columns + ABS | CSV export, PDF | `src/pyspectrometer/csv_viewer/mode.py:138-161,193-239`, `src/pyspectrometer/csv_viewer/spectrometer.py:73-122` |

State machines are flat: independent booleans for freeze, hold, `integration_mode ∈ {none, avg, acc}` (Avg and Acc mutually exclusive), dark/white set, ABS (requires white; auto-cleared when white is cleared, `src/pyspectrometer/modes/measurement.py:369-374`), Ovrl, and `Nrm ∈ {none, max, log}` (Acc ⇒ {max, log}).

### 5.2 Modes × features

| Feature | Calibration | Measurement | Waterfall | Raman | Color Sci | CSV viewer |
|---|---|---|---|---|---|---|
| Avg | ✓ | ✓ | ✓ | ✓ | ✓ | – |
| Acc | ✓ | ✓ (unit bug w/ refs) | ✓ (same) | ✓ (**clips at 1**) | ✓ (same) | – |
| Peak hold (Max) | ✓ | ✓ | ✓ | ✓ | ✓ | – |
| Freeze | ✓ | ✓ (Acc regrows) | ✓ (rows keep recording) | ✓ (double-corrected) | ✓ (drops avg) | static |
| Dark | – | ✓ | ✓ | ✓ | ✓ | from CSV |
| White | – | ✓ | ✓ | – (`Ref` = overlay only) | ✓ (Illum: scalar level) | from CSV |
| ABS | – | ✓ | ✓ | – | ✓ (Refl/Trans) | ✓ |
| Sensitivity (S) | default **off** | default on | default on | default on | default on | ✓ |
| Normalization (Nrm) | ✓ | ✓ | ✓ | ✓ | ✓ | – (not in pipeline, `csv_viewer/spectrometer.py:118`) |
| Lamp/LED | – | ✓ | ✓ | ✓ (button present) | ✓ | – |
| AE/AG | ✓ | ✓ | ✓ | ✓ | ✓ | – |
| CSV | cal format | ✓ | snapshot + REC | ✓ | ✓ +swatches | ✓ |
| SVG/EPS | – | ✓ | – | – | button → "only measurement" | – |
| PDF | – | ✓ | – | – | ✓ (swatches) | ✓ |
| PNG | if waterfall window | if `--waterfall` | ✓ | if `--waterfall` | if `--waterfall` | – |

PNG is written only when a waterfall image exists (`src/pyspectrometer/spectrometer.py:391-393,437-439`). README's "`s` Save spectrum (PNG + CSV)" (`README.md:185`) is therefore only conditionally true, and the key itself is dead (§6.3).

### 5.3 Dead or unfinished controls

| Control | Mode | Evidence |
|---|---|---|
| `Ref` (`show_reference`), `Load` (`load`) | Waterfall | Declared at `src/pyspectrometer/modes/waterfall.py:207,216`; no `register_callback` anywhere (grep), so `handle_action` returns False |
| `Load` | Raman | Prints "not implemented" (`src/pyspectrometer/modes/raman.py:164-166`) |
| `Load` | Color Science | Prints "not implemented" (`src/pyspectrometer/modes/colorscience.py:712-713`) |
| `SVG` | Color Science | Routes to `_export_vector_graph`, which refuses non-measurement modes (`src/pyspectrometer/spectrometer.py:469-473`). `_export_colorscience_vector` (`:531-596`) is never called |
| I2C light control | all | Claimed in `README.md:32` and `docs/ARCHITECTURE.md:38,166,200`; **no I2C/smbus code anywhere** (grep) |
| Raman "zero cm⁻¹ auto-detect" | Raman | Claimed in `README.md:34`; nothing like it in `src/pyspectrometer/modes/raman.py` |
| Savitzky–Golay | all | Disabled at build, no UI toggle (`src/pyspectrometer/bootstrap.py:89`) |
| Extraction method / perp width at runtime | all | Only via the dead keyboard handler (§6.3) |
| `calculate_auto_gain_adjustment`, `ModeState.auto_gain_*` (0–255 targets) | – | Never called (`src/pyspectrometer/modes/base.py:40-41,477-504`; grep) |

---

## 6. UI / controls

### 6.1 Control bar layout
Two rows of buttons defined per mode by `get_buttons()`: Measurement `src/pyspectrometer/modes/measurement.py:424-481`, Waterfall `src/pyspectrometer/modes/waterfall.py:178-221`, Raman `src/pyspectrometer/modes/raman.py:66-109`, Color Science `src/pyspectrometer/modes/colorscience.py:112-170`, Calibration `src/pyspectrometer/modes/calibration.py:559-612`, viewer `src/pyspectrometer/csv_viewer/mode.py:193-239`. Clicks go through `mode.handle_action` (`src/pyspectrometer/gui/control_bar.py:353-367`).

Waveshare preset: window 640, control bar height 60 (`src/pyspectrometer/config.py:628-649`). `ControlBarConfig` shrinks rows to fit (`src/pyspectrometer/gui/control_bar.py:46-57`), which works out to about 22 px rows/icon buttons. At ~229 ppi on a 3.5" 640×480 panel that is roughly 2.5 mm per button, far below a comfortable finger target `[INFERENCE: ppi from panel spec]`. Measurement packs ~16 + 20 controls into the two rows.

### 6.2 Sliders
| Slider | Range | Evidence | Mismatch |
|---|---|---|---|
| G (gain) | 1–16, log | `src/pyspectrometer/gui/sliders.py:331-343` | Config allows 0–50 and defaults to 10 (`src/pyspectrometer/config.py:350-352`); AG uses 1–16 (`src/pyspectrometer/processing/auto_controls.py:174-175`) |
| E (exposure) | 100 µs – **30 s**, log, ticks 1/10/33/100/500/1000 ms | `src/pyspectrometer/gui/sliders.py:348-368` | Picamera2 frame limit is 10 s (`src/pyspectrometer/capture/picamera.py:118`); AE max is 1 s (`src/pyspectrometer/processing/auto_controls.py:66`) |
| LED | 0–100 % duty | `src/pyspectrometer/gui/sliders.py:370-383` | Shown only when Lamp is on (`src/pyspectrometer/modes/base.py:219-247`) |
| ZX / ZY | 1–20× zoom | `src/pyspectrometer/display/renderer.py:240-258` | |

### 6.3 Keyboard — **all shortcuts are dead**
- The main loop forwards `cv2.waitKey` to `DisplayManager.handle_key` → `ControlBar.handle_key`, which only fires if `button.callback is not None` (`src/pyspectrometer/spectrometer.py:784-786`, `src/pyspectrometer/display/renderer.py:1420-1422`, `src/pyspectrometer/gui/control_bar.py:402-411`).
- Buttons are created with `callback=None` (`src/pyspectrometer/gui/control_bar.py:165-171`, `src/pyspectrometer/gui/buttons.py:219-256`). `ControlBar.register_callback` is reachable only via `DisplayManager.register_callback` (`src/pyspectrometer/display/renderer.py:1398`), which **has no callers** (grep). Callbacks live on the mode (`src/pyspectrometer/modes/base.py:372-386`), not the buttons.
- The same applies to the CSV viewer (`src/pyspectrometer/csv_viewer/spectrometer.py:168-170`).
- `src/pyspectrometer/input/keyboard.py` (`KeyboardHandler`, 21 bindings `:45-67`) is never instantiated (grep).
- So README's shortcut table (`README.md:180-191`), the `s/g/p/h/v/z/n/w` hints in `ButtonDefinition`, and "'a' to close" (`src/pyspectrometer/display/renderer.py:1012`) do nothing. Touch and mouse are the only input. Closing the window is detected (`src/pyspectrometer/spectrometer.py:297-309`).

### 6.4 Dialogs
Save, PDF and SVG open **blocking tkinter dialogs** (label prompt, file chooser) on each use (`src/pyspectrometer/utils/dialog.py:4-75`, `src/pyspectrometer/spectrometer.py:343-344,478-486`). On a keyboard-less touchscreen the label prompt needs an on-screen keyboard `[INFERENCE]`, and the loop is blocked while it is open.

---

## 7. Hardware control (`src/pyspectrometer/hardware/led.py`)

| Aspect | Behaviour | Evidence |
|---|---|---|
| Support gate | Linux and `/proc/device-tree/model` contains "raspberry pi" + "zero". Otherwise a no-op in the GUI | `:46-68,220-224` |
| Pin / PWM | BCM 22, 3 kHz by default, configurable (`hardware.led_pin`, `led_pwm_frequency_hz`) | `:18-19,87-94`, `src/pyspectrometer/config.py:510-512` |
| GUI lamp | `gpiozero.PWMLED` persistent, `value = duty` | `:220-239`, `src/pyspectrometer/modes/base.py:227-247` |
| CLI | `led-on/off` latch the line via lgpio. `led-pwm` holds PWM and drives LOW on exit | `:156-195,242-331` |
| Boot state | `gpio=22=op,dl` in config.txt | `README.md:276-279` |
| I2C | Not implemented | grep |

Risks:
- GPIO22 is not a hardware-PWM pin (those are 12/13/18/19) `[INFERENCE]`, so the 3 kHz PWM is software-timed with jitter. At short exposures (≤ a few PWM periods of 333 µs) frame-to-frame lamp energy varies, and that noise goes straight into reflectance/transmittance ratios `[INFERENCE]`.
- `_close_board_pwm` is not registered with atexit (only `hold_pwm` is, `:31-43`). The module's own note says `PWMLED.close()` can leave the pad at the duty average (`:4-6`), so quitting with the lamp on may leave it partly lit `[INFERENCE]`.
- PWM % and log10 are recorded in metadata (`src/pyspectrometer/modes/measurement.py:225-236`), but lamp warm-up/stability is not tracked.

---

## 8. Export

### 8.1 Files and naming
- Root: `config.export.output_dir`, default `output` relative to the CWD (`src/pyspectrometer/config.py:481`, `src/pyspectrometer/bootstrap.py:105-110`).
- Path pattern: `<root>/<YYYY-MM-DD>/<prefix>-<HHMMSS>[-<slug>].csv` (`src/pyspectrometer/export/csv_exporter.py:655-666`). Second resolution: **two saves with the same label in the same second overwrite**.
- Prefixes: `spectrum/raman/colors/waterfall/calibration` (`src/pyspectrometer/spectrometer.py:316-322`); `Waterfall-Rec` (`src/pyspectrometer/modes/waterfall.py:132`); graph SVG via `graph-…` default (`src/pyspectrometer/spectrometer.py:479`); PDFs `spectrum|colors-….pdf` (`:608,649`).
- **Wavelength floor:** `export.min_wavelength=300 nm` trims CSV/PDF/SVG in Measurement and Waterfall only (`src/pyspectrometer/spectrometer.py:156-160,361-369`, `src/pyspectrometer/config.py:488`).

### 8.2 CSV layouts (`src/pyspectrometer/export/csv_exporter.py`)
| Layout | Columns | Evidence |
|---|---|---|
| Standard | `Pixel, Wavelength|Wavenumber, Intensity[, Sensitivity]` | `:430-463` |
| With refs/extras | `Pixel, λ, Measured[, Dark][, White][, <extras>…][, Sensitivity]`; extras interpolated to the grid | `:465-531` |
| Calibration | `pixel,intensity,reference_wavelength,reference_intensity,calibrated_wavelength,calibrated_intensity[,sensitivity]` (λ and intensity each duplicated) | `:533-585` |
| Waterfall snapshot | `# Dark:` / `# White:` comment arrays; `Row, <λ…>`. **The `sensitivity_intensity` argument is accepted but never written** | `:587-624` |
| Waterfall REC | Same plus a `# Sensitivity:` line; one row per frame; **no per-row timestamp, no flush until close** | `:669-737` |

Header comments are `# key: value` with empty values skipped (`:318-323`). Metadata recorded:

| Field | Measurement | Waterfall snap/REC | Raman | Color Sci | Calibration |
|---|---|---|---|---|---|
| Mode, Date, Note | ✓ | ✓ (Rows) | ✓ | ✓ | ✓ |
| Gain, Exposure (requested values, §1.2) | ✓ | **✗** | ✓ | ✓ | ✓ |
| Measured/Dark/White acq (AVG n…) | ✓ | Dark/White only | Measured/Dark | ✓ | ✗ |
| Lamp, PWM % / log10 | ✓ | ✗ | ✗ | ✓ | ✗ |
| Markers, Peaks (FWHM) | ✓ | ✓ | ✓ | ✓ | ✗ |
| Absorbance/Fraction-absorbed mean/max | ✓ (if white) | ✓ (last row) | – | – | – |
| Sensitivity applied/curve/source | ✓ | ✓ | ✓ | ✓ | ✓ |
| Laser nm | – | – | ✓ | – | – |
| XYZ/LAB/xy/CCT/CRI, swatches | – | – | – | ✓ | – |

Evidence: `src/pyspectrometer/modes/measurement.py:223-263`, `src/pyspectrometer/modes/waterfall.py:85-114,134-146`, `src/pyspectrometer/modes/raman.py:139-155`, `src/pyspectrometer/modes/colorscience.py:626-683`, `src/pyspectrometer/modes/calibration.py:484-491`, `src/pyspectrometer/export/csv_exporter.py:60-88,266-315`.

**Never recorded anywhere:**
- calibration polynomial / cal points
- extraction method, perpendicular width, rotation, `y_c`, frame-black strip
- frame size, bit depth, backend/source, camera model
- normalization mode, SG state, **ABS flag**
- exposure/gain *at the time each reference was captured*
- app version / git commit
- per-row timestamps (despite README "stream to CSV with timestamps", `README.md:33`)

The `Pixel` column plus the date is the only route back to recalibration.

### 8.3 What "Measured" actually contains — reproducibility bug
The `export()` and `_save_snapshot` docstrings say all SPD columns are raw: no dark subtraction, no normalisation (`src/pyspectrometer/export/csv_exporter.py:378-379`, `src/pyspectrometer/spectrometer.py:337`). In practice:
- **Measurement** does not pass `measured_raw_intensity` (`src/pyspectrometer/modes/measurement.py:274-280`), so `Measured = last_intensity_pre_sensitivity` (`src/pyspectrometer/spectrometer.py:356-360`). That is the **dark/white-corrected** value, clipped to [0,1]; with ABS on it is **A/4**. The raw `Dark`/`White` columns sit next to an already-corrected `Measured`. The viewer and Load+ then apply (M−D)/(W−D) again (`src/pyspectrometer/csv_viewer/mode.py:150-154`, `src/pyspectrometer/core/spectrum_overlay.py:125`).
- Raman and Color Science do pass the raw post-accumulation value (`src/pyspectrometer/modes/raman.py:156-161`, `src/pyspectrometer/modes/colorscience.py:693-700`). So the column means something different depending on the mode.
- The PDF page titled "Measured (pre-sensitivity correction)" is the same corrected array. "Measured (sensitivity-corrected)" is `data.intensity` *after* normalisation and peak-normalising sensitivity (`src/pyspectrometer/spectrometer.py:655-692`, `src/pyspectrometer/export/graph_export.py:365-367`).
- The waterfall display and the waterfall CSV disagree. The display renders the processed trace and adds a row on **every render loop** (`src/pyspectrometer/display/renderer.py:1020-1025`, loop at `src/pyspectrometer/spectrometer.py:778-782`). The CSV gets the single-frame raw trace **once per new frame** (`src/pyspectrometer/spectrometer.py:749-755`). The time axis on screen is therefore loop-rate, not frame-rate.
- The waterfall display update is a per-pixel Python loop plus a full-buffer `np.insert` on every call (`src/pyspectrometer/display/waterfall.py:60-77`). That is costly on a Pi `[INFERENCE]`.

### 8.4 Graph export (`src/pyspectrometer/export/graph_export.py`)
- **SVG/EPS** of the current viewport (format chosen by suffix), with path simplification off and up to 8 metadata items in the footer (`:181-279`). Measurement only.
- **Measurement PDF**: metadata + sensitivity meta page, sensitivity, dark, white, "measured pre", "measured corrected", corrected + peaks, Load+ overlays, peak-normalised comparison (`:316-425`).
- **Color Science PDF**: metadata + one page per swatch, 400–700 nm (`:445-540`).
- Matplotlib with the Agg backend (`:14-20`).
- There is **no PNG graph export**; the only PNG is the waterfall image (`src/pyspectrometer/spectrometer.py:391-393`).

---

## 9. Data-flow diagram

```mermaid
flowchart LR
  subgraph Capture
    PC[Picamera2 raw R10 → unpack] --> U16[uint16 0..65535]
    OC[OpenCV idx/V4L/URL 8-bit or Y16] --> U16
    ST[Pi stream_camera.py JPEG 8-bit] -.HTTP MJPEG.-> OC
  end
  U16 --> Q[Queue maxsize=1<br/>or blocking capture when AE/AG]
  Q --> EX[Extract: warpAffine rotate → strip method<br/>WSUM/MED/GAUSS/MAX → −top/bottom black → ÷65535]
  EX --> FZ{Freeze?}
  FZ --> MX{Max hold}
  MX --> MODE[mode.process_spectrum<br/>Avg/Acc → −Dark → ÷(W−D) → ABS A/4]
  MODE --> PRE[(last_intensity_pre_sensitivity)]
  PRE --> SENS[Sensitivity ÷curve, peak→1]
  SENS --> NRM[Normalization none/max/log]
  NRM --> SG[SavGol — disabled]
  SG --> PK[Peaks + include region]
  PK --> TX[transform: Raman cm⁻¹]
  TX --> DISP[Render graph / waterfall / preview]
  PRE --> CSV[CSV Measured col<br/>Measurement]
  MODE -. raw post-acc .-> CSVR[CSV Measured col<br/>Raman / ColorSci]
  EX -. single-frame raw .-> WF[Waterfall buffer / REC CSV]
  TX --> PDF[PDF / SVG 'corrected']
  DISP --> PNG[Waterfall PNG]
```

---

## Improvement candidates

| # | candidate | evidence (path:line) | value (H/M/L) | effort (S/M/L) | notes |
|---|---|---|---|---|---|
| 1 | **Bug (High, crash):** Ovrl in Measurement / Overlay in Color Science raises `ValueError` from the ndarray truth test and exits the app on the first frame | `src/pyspectrometer/modes/measurement.py:524`, `src/pyspectrometer/modes/colorscience.py:338` | H | S | Use `x if x is not None else y` |
| 2 | **Bug (High, data):** Measurement CSV "Measured" is the dark/white-corrected value (A/4 with ABS on); viewer and Load+ re-correct it; docstrings claim raw | `src/pyspectrometer/modes/measurement.py:274-280`, `src/pyspectrometer/spectrometer.py:356-360`, `src/pyspectrometer/export/csv_exporter.py:378-379`, `src/pyspectrometer/csv_viewer/mode.py:150-154` | H | S | Pass `_last_measured_pre_correction` like Raman/ColorSci; add an ABS flag |
| 3 | **Bug (High, ND/lens use case):** sensitivity `apply` renormalises to peak 1 and is applied to transmittance ratios | `src/pyspectrometer/processing/sensitivity_correction.py:148-180`, `src/pyspectrometer/spectrometer.py:219-220` | H | M | Keep amplitude; skip sensitivity when a white ref is active (it cancels) |
| 4 | **Bug (High):** Acc mode mixes units: dark captured in Acc = Σ, white ratio grows ∝ N/Nw, D subtracted twice; Raman Acc clips sum at 1 | `src/pyspectrometer/modes/base.py:434-475`, `src/pyspectrometer/processing/reference_correction.py:12-27`, `src/pyspectrometer/modes/raman.py:221-222` | H | M | Store refs as per-frame mean plus N; compute T from means |
| 5 | **Bug (High):** keyboard shortcuts never fire (no button callbacks registered); `KeyboardHandler` unused | `src/pyspectrometer/gui/control_bar.py:402-411`, `src/pyspectrometer/display/renderer.py:1398`, `src/pyspectrometer/input/keyboard.py:70` | M | S | Make `handle_key` dispatch through `mode.handle_action`; delete dead `input/` |
| 6 | **Risk (High):** exposure/gain metadata is the requested value; Picamera2 exposure never set at start (AEC may run); no request-metadata readback | `src/pyspectrometer/capture/picamera.py:27,135-136`, `src/pyspectrometer/modes/base.py:208`, `src/pyspectrometer/modes/measurement.py:237-238` | H | S | Set `AeEnable=False` plus explicit `ExposureTime` at start; log `capture_metadata()` values |
| 7 | **Risk (High, Mac rig):** OpenCV exposure uses the Windows log2 convention, likely wrong on V4L2/AVFoundation; black-frame rejection makes dark capture impossible on 8-bit cams | `src/pyspectrometer/capture/opencv.py:62-64,137-142,400-411`, `src/pyspectrometer/spectrometer.py:178-181` | H | M | Per-backend exposure mapping; make rejection opt-in |
| 8 | **Bug (Medium):** two threads call `camera.capture()` concurrently when AE/AG is on | `src/pyspectrometer/spectrometer.py:168-181,733-735` | M | S | Pause the capture thread, or tag frames with settings |
| 9 | **Bug (Medium):** `load_calibration` ignored; geometry mismatch still applies the old calibration (only harmful for width changes; a height-only change keeps x → λ valid); CLI `--width` default overrides the config size (720 vs OV9281 800), and `save_config` persists it | `src/pyspectrometer/spectrometer.py:67,709`, `src/pyspectrometer/__main__.py:103-106,339-344`, `src/pyspectrometer/config.py:186-188,616-618` | M | S | Honour the flag; default width None |
| 10 | Refs never invalidated or rescaled on E/G change; unused `standardized_intensity` | `src/pyspectrometer/modes/measurement.py:176-212`, `src/pyspectrometer/core/spectrum.py:103-119` | H | S | Warn/clear, or E×G-normalise refs (ND filter workflow) |
| 11 | Missing: finite N-frame capture (avg N then stop/freeze), guided Dark → White → Sample sequence, T/A columns and OD-over-band summary | `src/pyspectrometer/modes/base.py:410-465` | H | M | Core of the owner's ND/lens/colour use cases |
| 12 | Freeze inconsistencies: Acc regrows; Raman double-corrects; ColorSci drops averaging; Waterfall keeps recording frozen rows | `src/pyspectrometer/modes/measurement.py:141-147`, `src/pyspectrometer/modes/raman.py:126-127`, `src/pyspectrometer/modes/colorscience.py:449-451`, `src/pyspectrometer/spectrometer.py:206-210,749-755` | M | S | Freeze should bypass `process_spectrum` accumulation |
| 13 | No saturation indicator; AE metric is the extraction value, not the peak pixel | `src/pyspectrometer/processing/extraction.py:187-190`, `src/pyspectrometer/processing/auto_controls.py:17-18` | H | S | Per-column clipped-pixel count on raw strip; red band on graph |
| 14 | Metadata gaps: cal coeffs, extraction params, frame size/bit depth/backend, Nrm/SG/ABS state, refs' E/G, git hash, waterfall row timestamps | `src/pyspectrometer/modes/measurement.py:231-243`, `src/pyspectrometer/modes/waterfall.py:85-91`, `src/pyspectrometer/export/csv_exporter.py:669-731` | H | S | Needed for reproducibility |
| 15 | Waterfall: display adds rows per render loop (≠ frames); batch export drops sensitivity; REC has no flush/timestamps | `src/pyspectrometer/display/renderer.py:1020-1025`, `src/pyspectrometer/export/csv_exporter.py:587-624,722-731` | M | S | |
| 16 | Dead controls: Waterfall Ref/Load, Raman Load, ColorSci Load/SVG (`_export_colorscience_vector` unwired) | `src/pyspectrometer/modes/waterfall.py:207,216`, `src/pyspectrometer/modes/raman.py:164-166`, `src/pyspectrometer/modes/colorscience.py:712-713`, `src/pyspectrometer/spectrometer.py:469-473,531` | M | S | Wire up or remove |
| 17 | Docs drift: README 0–1023, I2C, keyboard table, waterfall timestamps, Raman auto-zero; SPECTRUM_TRACE_MODEL unimplemented | `README.md:32-34,86,180-191`, `docs/ARCHITECTURE.md:38`, `docs/SPECTRUM_TRACE_MODEL.md:1-176` | M | S | |
| 18 | Remote stream is 8-bit lossy JPEG with no control channel | `scripts/stream_camera.py:230-233`, `src/pyspectrometer/capture/opencv.py:140` | M | M | For a Go port: raw 16-bit frames or extracted spectra over TCP plus a control RPC |
| 19 | CPU on Pi Zero: full-frame warpAffine per frame, busy redraw loop, per-pixel Python waterfall, per-point polyline lists, Gaussian per-column `curve_fit` | `src/pyspectrometer/processing/spectrum_transform.py:190-201`, `src/pyspectrometer/spectrometer.py:778-786`, `src/pyspectrometer/display/waterfall.py:60-77`, `src/pyspectrometer/display/overlay_utils.py:48-56`, `src/pyspectrometer/processing/extraction.py:323-360` | M | M | Go port: rotate only the strip (precomputed sample map); redraw only on new frame |
| 20 | `WEIGHTED_SUM` is a weighted mean with a `max` fallback, not a sum; "best S/N" is unproven; frame-black strips can subtract stray light | `src/pyspectrometer/processing/extraction.py:273-298,137-148,176-178` | M | S | Offer a true bg-subtracted sum over the slit profile; make black strips optional |
| 21 | No GUI for extraction method, perpendicular width, SG; SG clips [0,1] if enabled | `src/pyspectrometer/bootstrap.py:89`, `src/pyspectrometer/processing/filters.py:154-157` | L | S | |
| 22 | Range mismatches: gain slider 1–16 vs config 0–50; exposure slider 30 s vs 10 s driver limit vs AE 1 s | `src/pyspectrometer/gui/sliders.py:331-368`, `src/pyspectrometer/config.py:350-352`, `src/pyspectrometer/capture/picamera.py:118`, `src/pyspectrometer/processing/auto_controls.py:66` | L | S | |
| 23 | Touch usability: ~22 px buttons on 3.5"; blocking tkinter label/file dialogs on every save; right-click and hover-dependent features | `src/pyspectrometer/gui/control_bar.py:46-57`, `src/pyspectrometer/config.py:639`, `src/pyspectrometer/utils/dialog.py:4-75`, `src/pyspectrometer/display/renderer.py:436-438,542-545` | M | M | Auto-label saves; larger pages of controls |
| 24 | Lamp: software PWM on GPIO22 (jitter vs short exposure); board PWM not closed at exit | `src/pyspectrometer/hardware/led.py:18-19,220-239,31-43` | M | S | Use a HW PWM pin or a constant-current DC driver for reflectance work |
| 25 | Filename has second resolution → overwrite risk | `src/pyspectrometer/export/csv_exporter.py:661-666` | L | S | Add ms or a counter |
| 26 | Dead code: `ModeState.auto_gain_*`, `calculate_auto_gain_adjustment`, `ModeType` lacks WATERFALL | `src/pyspectrometer/modes/base.py:19-41,477-504`, `src/pyspectrometer/modes/waterfall.py:32-34` | L | S | |

## Open questions for the owner

1. Which camera module exactly (Arducam OV9281 vs generic), and which sensor modes does it report? Does 1280×800 vs the configured 1280×720 match your saved calibration?
2. Pi OS version (Bookworm or Trixie) and libcamera/Picamera2 versions. These decide whether the raw stream arrives packed (`R10_CSI2P`) and what AEC does when only `AnalogueGain` is set.
3. Mac rig camera: model, whether it is UVC, whether it exposes manual exposure on macOS, and whether it delivers 8-bit only (MJPEG/YUYV) or 10/16-bit.
4. Is the GPIO22 LED driven directly or through a constant-current driver? Which LED (white phosphor or broadband)? Is the I2C expander planned or abandoned?
5. Grating lines/mm or prism, slit width, fibre core and NA for the TOSLINK input. These set the useful perpendicular width and whether `GAUSSIAN` or `WEIGHTED_SUM` is appropriate.
6. For the ND/lens measurements: is the target an absolute transmittance spectrum (needs per-frame-mean refs at fixed E/G), or only a relative shape?
7. Was the keyboard ever expected to work on the Pi (USB keyboard), or is touch the only input in practice?
