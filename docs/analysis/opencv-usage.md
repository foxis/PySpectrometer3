# OpenCV and heavy-dependency usage → pure-Go port shape

Static analysis of PySpectrometer3 at `845c232`, plus the gocv-based Go attempt in `EasyRobot/`. Nothing was built, installed or run. Paths without a prefix are relative to the PySpectrometer3 repo root. `EasyRobot/...` paths are relative to `/Users/andrius/projects-mb/`. `~/go/pkg/mod/...` means the local, offline Go module cache, which was read but not fetched. `[INFERENCE]` marks anything not read in code. Library names marked `[INFERENCE: unverified, no network]` are suggestions only and have not been checked.

## 1. Method and script output

| item | value |
|---|---|
| attribute/import inventory (all tracked deps) | `/Users/andrius/projects-mb/_scratch/spectrometer/OpenCVAnalyst/inventory.py` → `src.tsv` (src/), `other.tsv` (scripts/, experiments/, raman/) |
| `cv2` call-site inventory (`ast.Call` on `cv2.<fn>`, constants listed separately) | `/Users/andrius/projects-mb/_scratch/spectrometer/OpenCVAnalyst/cv2_calls.py` → `cv2_src.txt`, `cv2_other.txt` |
| numpy counts excluding `src/pyspectrometer/tests/` | `numpy_nontest.txt` (same dir) |
| EasyRobot gocv symbol counts | `easyrobot_gocv.tsv` (same dir) |
| **src/ result** | **261 `cv2` calls, 30 distinct functions**, 183 constant references (39 distinct), 23 files import `cv2` |
| scripts/experiments result | 7 calls, 6 functions, 3 files (§2.4) |
| scope | 110 `.py` files under `src/`. Of these, 18 are tests (no `cv2` calls). There are about 23.0k non-test lines |

Limits: method calls on `VideoCapture` instances (`cap.set/get/read/isOpened/release`) are counted as `CAP_PROP_*` constants, not as calls. One string-based lookup, `getattr(cv2, "WINDOW_GUI_NORMAL", 0x10)` at `src/pyspectrometer/display/renderer.py:343`, is not counted. numpy methods called on arrays (`arr.mean()`) are not counted. Only `np.<name>` references are.

## 2. `cv2` inventory (src/)

Paths below are relative to `src/pyspectrometer/`. A form like `file:a,b` means lines a and b. `file×N` means N sites; the full lists are in `cv2_src.txt`.

### 2.1 By category

| category | function | count | locations | used for |
|---|---|---|---|---|
| camera capture | `VideoCapture` | 4 | `capture/opencv.py:71,194,206,212` | Probes indices 0–9 for `--list-cameras` (`capture/opencv.py:67-80`). Opens an int index, a v4l path or an RTSP/HTTP URL (`:189-202`). On Windows, tries DSHOW first, then MSMF (`:204-214`). |
| camera capture | `VideoWriter_fourcc` | 2 | `capture/opencv.py:225,227` | FOURCC negotiation loop over GREY, Y800, `Y16 `, YUY2, YUYV, NV12 (`:224-232`). |
| camera capture | `CAP_PROP_*` / `CAP_<backend>` constants | 32 + 11 | all in `capture/opencv.py` (GAIN×7, EXPOSURE×6, AUTO_EXPOSURE×4, FOURCC×4, FPS/WIDTH/HEIGHT/BACKEND×2 each, BUFFERSIZE, CONVERT_RGB, SETTINGS) | Sets buffer size 1, size, FPS and `CONVERT_RGB=0` (`:216-234`). Exposure is sent as log2(seconds) (`:62-64,137-142,240`). Gain is probed by write/readback (`:272-286`). The manual-AE value is chosen by trial (`:323-334`). The Windows driver dialog uses `CAP_PROP_SETTINGS` (`:311-319`). |
| image encode | `imwrite` | 4 | `export/base.py:73,80`; `spectrometer.py:393,439` | Writes the spectrum and waterfall images (BGR uint8) as PNG next to the CSV. |
| colour conversion | `cvtColor` | 10 | BGR2GRAY: `capture/opencv.py:360`, `processing/extraction.py:226`, `processing/spectrum_transform.py:96`. RGB2GRAY: `capture/picamera.py:277`. GRAY2BGR: `display/renderer.py:60,969`, `processing/extraction.py:387,427,458,473` | Turns colour frames into luma. Expands mono uint8 to 3-channel for display composition. |
| geometric | `getRotationMatrix2D` | 4 | `processing/spectrum_transform.py:143,187,226,251` | Builds the 2×3 rotation about the frame centre for the tilt correction. |
| geometric | `warpAffine` | 2 | `processing/spectrum_transform.py:144,199` | Full-frame rotation with `INTER_LINEAR` + `BORDER_REPLICATE`. Line `:199` runs **on every frame** through `extraction.py:170-171` → `:125-128` when \|angle\| ≥ 0.01° (`spectrum_transform.py:196`). |
| geometric | `transform` | 1 | `processing/spectrum_transform.py:253` | Maps the four crop-box corners back to the original image so the overlay can be drawn (`display/renderer.py:1270,1286`). |
| geometric | `resize` | 8 | `display/renderer.py:58,796,921,936,981,1616,1663,1684` | Letterbox-fits previews and squashes the graph and preview strips. `INTER_AREA` at 5 sites; the default bilinear at `:796,921,936`. |
| filtering / analysis | `Sobel` | 3 | `processing/spectrum_transform.py:106,107,147` | x/y gradients in `CV_64F`, ksize 3–31 picked automatically (`:101-104`). Used for auto-level (tilt by PCA on strong gradients, `:110-149`). Runs on demand, not per frame. |
| filtering / analysis | `findContours`, `fitEllipse` | 1 + 1 | `processing/extraction.py:434,443` | Draws ellipses only in the auto-level **visualisation** branch (`:423-465`). Not used for any result. |
| compositing | `addWeighted` | 4 | `colorscience/swatches.py:283`, `display/peaks.py:259`, `display/renderer.py:1360`, `display/waterfall.py:68` | Alpha-blends label backgrounds. Waterfall contrast. |
| drawing | `line` | 72 | `gui/icons.py`×42, `display/renderer.py`×6, `display/graticule.py`×5, `colorscience/chromaticity.py`×5, `display/calibration_preview.py`×4, `csv_viewer/calibration.py`×3, `display/spectrum.py`×3, plus `colorscience/swatches.py:331`, `display/peaks.py:290`, `gui/sliders.py:180`, `processing/extraction.py:479` | Graticule, spectrum trace segments, markers, icon strokes. |
| drawing | `putText` | 39 | chromaticity×7, swatches×6, renderer×6, extraction×5, sliders×4, graticule×3, csv_viewer/calibration×3, calibration_preview×2, peaks×2, buttons×1 | All text, in Hershey fonts. Constants: `FONT_HERSHEY_SIMPLEX`×29, `FONT_HERSHEY_PLAIN`×2. |
| drawing | `rectangle` | 28 | icons×12, sliders×7, swatches×4, buttons×3, renderer×1, extraction×1 | Buttons, slider tracks, swatches, label backgrounds. |
| drawing | `circle` | 18 | icons×9, chromaticity×4, csv_viewer/calibration×3, buttons×2 | Icons, chromaticity points, calibration points. |
| drawing | `getTextSize` | 15 | peaks×4, renderer×3, sliders×3, buttons×2, swatches, graticule, control_bar | Text layout measurement. Every layout depends on Hershey metrics. |
| drawing | `arrowedLine` | 10 | `gui/icons.py:66,195,196,203,204,241,256,391,392,407` | Icon glyphs. |
| drawing | `polylines` | 7 | `colorscience/swatches.py:177,335`, `display/calibration_preview.py:212`, `display/overlay_utils.py:57,97`, `display/renderer.py:1280`, `gui/icons.py:33` | Spectrum and overlay traces (`overlay_utils` carries the reference/sensitivity overlays), crop box. |
| drawing | `ellipse` | 4 | `gui/buttons.py:137`, `gui/icons.py:348,378`, `processing/extraction.py:463` | Rounded buttons, icons, auto-level debug. |
| drawing | `fillPoly` | 1 | `colorscience/chromaticity.py:214` | Mask for the CIE gamut fill. The fill itself is done in numpy (`:210-232`). |
| drawing | `LINE_AA` constant | 70 refs | 13 files | Anti-aliased strokes everywhere. A Go port needs AA lines/text to look the same. |
| window / UI | `imshow` | 4 | `display/renderer.py:1058,1061,1062,1065` | Shows the composed 640×400 BGR canvas (spectrum and/or waterfall window). |
| window / UI | `namedWindow`, `resizeWindow`, `moveWindow` | 4 + 3 + 3 | `display/renderer.py:349-369` | `WINDOW_NORMAL \| WINDOW_GUI_NORMAL`; window size = layout size (`:343-345`). |
| window / UI | `setWindowProperty` | 1 | `display/renderer.py:361` | Fullscreen (`WND_PROP_FULLSCREEN`). |
| window / UI | `setMouseCallback` | 2 | `display/renderer.py:352,371` | All pointer/touch input goes to `_handle_mouse`. It assumes pixel-perfect coordinates (`:425-436`). Events used: MOUSEMOVE, LBUTTONDOWN/UP, RBUTTONDOWN (`:436,474,524,542`). |
| window / UI | `waitKey` | 3 | `spectrometer.py:784`, `input/keyboard.py:124`, `csv_viewer/spectrometer.py:168` | Keyboard input and the highgui event pump (1 ms per loop). |
| window / UI | `getWindowProperty` | 2 | `spectrometer.py:305`, `csv_viewer/spectrometer.py:262` | Detects that the window was closed (`WND_PROP_VISIBLE`). |
| window / UI | `destroyAllWindows` | 1 | `display/renderer.py:1699` | Shutdown. |
| other | `cv2.error` (exception type) | 2 refs | `processing/extraction.py:450,464` | Guards `fitEllipse`/`ellipse` in the debug visualisation. |

Category totals (calls): capture 6 · encode 4 · colour 10 · geometric 15 · filtering/analysis 5 · compositing 4 · **drawing 194** · window/UI 23 = **261**.

### 2.2 By file (calls)

`gui/icons.py` 76 · `display/renderer.py` 46 · `colorscience/chromaticity.py` 17 · `colorscience/swatches.py` 15 · `gui/sliders.py` 15 · `processing/extraction.py` 15 · `processing/spectrum_transform.py` 11 · `display/graticule.py` 9 · `gui/buttons.py` 9 · `csv_viewer/calibration.py` 9 · `display/peaks.py` 8 · `capture/opencv.py` 7 · `display/calibration_preview.py` 7 · `spectrometer.py` 4 · `display/spectrum.py` 3 · `display/overlay_utils.py`, `export/base.py`, `csv_viewer/spectrometer.py` 2 each · `capture/picamera.py`, `display/waterfall.py`, `gui/control_bar.py`, `input/keyboard.py` 1 each · `display/markers.py` 0 (it only references the constant `FONT_HERSHEY_SIMPLEX` at `:44`).

### 2.3 What OpenCV actually does at runtime

| path | cv2 work | frequency |
|---|---|---|
| Pi capture (Picamera2 raw) | none in the mono raw path. `cvtColor` only on the RGB fallback (`capture/picamera.py:276-277`) | per frame |
| extraction | `warpAffine` of the **full frame** (`processing/extraction.py:170-171`), but only the ROI rows and the top/bottom black strips are used afterwards (`:137-148,176-177`). `cvtColor` GRAY2BGR on the preview crop (`:383-387`) | per frame |
| display | `resize`×n, about 200 drawing primitives, `addWeighted`, `imshow`, `waitKey` (`spectrometer.py:778-787`) | per loop iteration (redrawn every iteration, `spectrometer.py:782`) |
| auto-level | `Sobel`×3, `warpAffine`, PCA in numpy (`processing/spectrum_transform.py:95-163`) | on demand |
| export | `imwrite` PNG | on save |

Conclusion: OpenCV is used as (a) a GUI toolkit (highgui window, mouse/key events, raster drawing, Hershey text), (b) a webcam abstraction on desktop, and (c) a few small image-processing kernels: affine rotation with bilinear sampling, Sobel and area resize, plus per-frame `cvtColor` BGR → gray (`src/pyspectrometer/processing/extraction.py:226`, `src/pyspectrometer/capture/opencv.py:360`) and `addWeighted` for waterfall contrast (`src/pyspectrometer/display/waterfall.py:68`); `findContours`/`fitEllipse` are visualisation-only. Nothing needs a computer-vision library. Everything can be written in pure Go in a few hundred lines, except the GUI/widget layer, which is the bulk of the work (`gui/icons.py` 510 lines, `display/renderer.py` 1700 lines).

### 2.4 scripts/ and experiments/ (not part of the app)

| function | count | location | purpose |
|---|---|---|---|
| `cvtColor` | 2 | `scripts/extract_sensor_curve.py:56`, `scripts/stream_camera.py:231` | chart digitising; gray→BGR before JPEG |
| `imencode` | 1 | `scripts/stream_camera.py:232` | MJPEG HTTP server from Picamera2 (`scripts/stream_camera.py:1-16,270`) |
| `imread` | 1 | `scripts/extract_sensor_curve.py:44` | load chart PNG |
| `imwrite`, `drawMarker`, `putText` | 1 each | `experiments/debug_color_from_csv.py:228,243,244` | debug image |

## 3. Other heavy dependencies

Declared in `pyproject.toml:9-20`. Counts come from `src.tsv`, excluding tests where noted.

### 3.1 numpy (non-test counts, `numpy_nontest.txt`)

| class of op | names (count) | Go replacement |
|---|---|---|
| containers/dtypes | `ndarray` 716 (mostly type hints), `float64` 196, `float32` 105, `uint8` 34, `uint16` 18, `asarray` 166, `array` 76, `zeros` 36, `full`/`ones`/`empty`/`*_like` ~25 | `[]float64`; a `Gray16{W,H,Stride int; Pix []uint16}` frame type; `image.RGBA` for the canvas |
| elementwise/reductions | `clip` 45, `max` 38, `maximum` 29, `sum` 17, `min` 13, `abs` 11, `where` 10, `exp` 10, `sqrt`, `log10`, `log`, `power` | plain loops; `gonum.org/v1/gonum/floats` `[INFERENCE: unverified]` |
| resampling/integration | `interp` 28 (17 files), `trapezoid` 23 (colour code, e.g. `colorscience/xyz.py:131-143`, `colorscience/chromaticity.py:60-62`), `linspace` 17, `arange` 24, `searchsorted` 5 | about 40 lines of Go. `np.interp` clamps to the edge values unless `left`/`right` are given, and the colour code passes 0 (`colorscience/xyz.py:58-64`). Keep that exact behaviour |
| statistics | `percentile` 5 (`processing/extraction.py:286,327,360`, `processing/spectrum_transform.py:46,52`), `median` 3, `mean` 5, `std` 2, `corrcoef` 2 (`core/calibration.py:376`, `processing/auto_calibrator.py:116`) | sort + numpy's default "linear" (type 7) percentile. gonum `stat.Quantile` uses different definitions `[INFERENCE]`; write it by hand |
| fitting/linalg | `polyfit` 4 (`core/calibration.py:403`, `display/calibration_preview.py:26`, `processing/calibration/cauchy_fit.py:38`, `processing/calibration/hough_matching.py:407`), `poly1d` 2, `linalg.eigh` 1 (2×2, `processing/spectrum_transform.py:131`), `linalg.pinv` 1 (SG coefficients, `processing/filters.py:55`), `convolve` 2 (`processing/filters.py:61`, `display/spectrum.py:126`) | least squares via QR (gonum `mat` or `EasyRobot/x/math/mat/qr.go`). The 2×2 eigenproblem has a closed form |
| layout | `vstack` 10 (all in `display/renderer.py`), `pad` 8, `fliplr` 1 (`capture/base.py:24`) | draw straight into one canvas, so no stacking is needed |

### 3.2 scipy

| function | sites | parameters used | Go replacement |
|---|---|---|---|
| `signal.find_peaks` | 6: `processing/peak_detection.py:56,159,201,203,430`, `processing/calibration/detect_peaks.py:56` | `height`, `prominence`, `distance` (`processing/peak_detection.py:56-60`). Dips are found by running it on the inverted signal (`:201-205`) | Port scipy's algorithm: local maxima with plateau handling, distance pruning by priority, prominence via a bases search. About 200 lines. No gonum equivalent (gonum v0.17 `dsp/` has only `fourier`, `transform`, `window` per the local cache listing). Needs golden tests |
| `signal.peak_widths` | 3: `processing/peak_detection.py:132,368`, `processing/calibration/detect_peaks.py:65` | `rel_height` (0.5 in `detect_peaks.py:65`), uses `left_ips/right_ips` (`peak_detection.py:368`) | Port alongside `find_peaks` (interpolated crossing positions). About 60 lines |
| `signal.savgol_filter` | 1: `processing/sensitivity_curve_fit.py:103` | odd window, `savgol_poly`, default `mode='interp'` | Centred SG with polyfit edges. **There is also a second, hand-written SG** in `processing/filters.py:11-61` (SciPy-cookbook style with abs-mirror padding at `:57-59`), used by the live `SavitzkyGolayFilter` (`:64-158`). Port one implementation and pick an edge mode on purpose |
| `optimize.curve_fit` | 1: `processing/extraction.py:345` | Gaussian (4 params) **fitted per column**, `maxfev=50`, warm-started (`:323-352`) | Closed-form Gaussian (log-parabola on the 3–5 samples around the max) or a tiny Levenberg–Marquardt. 1280 nonlinear fits per frame are very expensive on a Pi `[INFERENCE]` |
| `optimize.minimize` (L-BFGS-B) | 3: `processing/auto_calibrator.py:133`, `processing/calibration/hough_matching.py:357,374` | bounded, 2 parameters in hough (`[m, c]`, `:357`) | gonum `optimize` has `LBFGS`, `BFGS`, `NelderMead`, `CmaEsChol` but **no bounded L-BFGS-B** (file list in `~/go/pkg/mod/gonum.org/v1/gonum@v0.17.0/optimize/`). Use NelderMead with clamping/reparametrisation, or a grid search followed by local refinement for the 2-D problems |
| `interpolate.PchipInterpolator` | 2: `core/calibration.py:456`, `processing/calibration/cauchy_fit.py:84` | `extrapolate=False`, linear extrapolation outside (`core/calibration.py:456-460`) | gonum `interp.FritschButland` exists (`~/go/pkg/mod/gonum.org/v1/gonum@v0.17.0/interp/cubic.go:212`). Whether it matches SciPy's PCHIP (weighted harmonic mean, special end-point derivatives) is `[INFERENCE: unverified]`. Writing PCHIP directly is about 60 lines and removes the doubt |

### 3.3 matplotlib — export only

Used only in `export/graph_export.py`, with the Agg backend (`:14-20`):
- `export_view_vector`: SVG/EPS of the current view (`:181-277`, called from `spectrometer.py:528,595`).
- `export_measurement_pdf`: multi-page PDF through `PdfPages` (`:316-422`).
- `export_colorscience_pdf`: one metadata page, then one page per swatch with colour patch, XYZ/Lab text and spectrum (`:445-540`).

Ticks use `MultipleLocator`, `MaxNLocator` and `AutoMinorLocator` (`:23-45`). matplotlib is never used for live display.

### 3.4 colour-science

| function | site | Go replacement |
|---|---|---|
| `MSDS_CMFS[...]` (2°/10° CMFs) | `colorscience/xyz.py:47`, `colorscience/chromaticity.py:55,118,128` | `go:embed` of `data/CIE_xyz_1931_2deg.csv` and `data/CIE_xyz_1964_10deg.csv`, both already in the repo. `EasyRobot/x/math/colorscience/data_loader.go:11` already embeds the same files |
| `SDS_ILLUMINANTS[...]` | `colorscience/chromaticity.py:54`, `data/reference_spectra.py:260` | embed `data/CIE_std_illum_*.csv` and `data/reference/*.csv` |
| `CCS_ILLUMINANTS`, `xy_to_XYZ`, `chromatic_adaptation(method="Von Kries")` | `colorscience/swatches.py:73-75` | a 3×3 CAT matrix in about 30 lines |
| `XYZ_to_sRGB` (`domain_range_scale("1")`) | `colorscience/swatches.py:77-78`, `colorscience/chromaticity.py:189-190` | matrix plus the sRGB OETF |
| `XYZ_to_Lab`, `XYZ_to_xy` | `colorscience/xyz.py:210-215` | closed form |
| `temperature.XYZ_to_CCT_Ohno2013` | `colorscience/illumination_metrics.py:30` | port Ohno 2013 (cascade/table search). EasyRobot has McCamy + Robertson instead (`EasyRobot/x/math/colorscience/temperature.go:15-60,95-155`), so results will differ |
| `colour_rendering_index` | `colorscience/illumination_metrics.py:63` | needs the TCS01–14 reflectance tables. EasyRobot has a `ComputeCRI` (`EasyRobot/x/math/colorscience/temperature.go:207-215`), correctness unverified |
| `SpectralDistribution`, `sd_to_XYZ` | `colorscience/illumination_metrics.py:62`, `data/reference_spectra.py:378-379` | own integration. `sd_to_XYZ` uses ASTM E308 weighting `[INFERENCE]`, while `xyz.py` uses `np.trapezoid`, so the repo already has two XYZ paths |

### 3.5 picamera2 (and libcamera underneath)

| API | site | notes for the port |
|---|---|---|
| `Picamera2()`, `.sensor_modes`, `.camera_properties` | `capture/picamera.py:103-114` | lists modes and picks the mode closest to the requested size with bit depth ≥ the requested depth (`:156-174`) |
| `create_video_configuration(main=YUV420, raw=<sensor fmt>, controls={FrameDurationLimits})` | `capture/picamera.py:187-193` | **raw path for mono**. The ISP still runs for the unused YUV420 main stream |
| `create_video_configuration(main=Y16/Y10/Y8/YUV420 or RGB888)` | `capture/picamera.py:199-232` | fallbacks |
| `.configure`, `.start`, `.stop`, `.close`, `.camera_configuration()` | `capture/picamera.py:121-135,240-241` | — |
| `.set_controls({"AnalogueGain"})`, `({"ExposureTime"})` | `capture/picamera.py:54,66,136` | exposure in µs, minimum 100 (`:64`). FrameDurationLimits max is 10 s (`:116-118`) |
| `.capture_array("raw")` / `.capture_array()` | `capture/picamera.py:259,262` | blocking, one frame per call |
| own RAW10 CSI-2 unpack (4 px / 5 bytes) | `capture/picamera.py:355-418` | the same bit layout is needed in Go for `Y10P` |
| output contract | `capture/base.py:7-19,75-83` | 2-D uint16 linearly rescaled to 0..65535 |

### 3.6 gpiozero / lgpio

`gpiozero.PWMLED` / `LED` (`hardware/led.py:119-134,231-317`) on BCM GPIO22 by default (`hardware/led.py:18`), PWM at 3 kHz (`:19`). `lgpio.gpiochip_open/gpio_claim_output/gpio_write/gpio_free/gpiochip_close` latch the pin LOW after PWM stops (`:143-180`). GPIO22 is enabled as an output in `config.txt` (`Makefile:108`). GPIO22 is not one of the BCM hardware-PWM pins, so this is software-timed PWM `[INFERENCE]`.

### 3.7 Undeclared UI dependency: tkinter

Modal dialogs: `utils/dialog.py:4-58` (`prompt_label`, message box, file dialog), `modes/measurement.py:644-648`, `csv_viewer/spectrometer.py:37-41`. tkinter is stdlib, but the Pi needs the `python3-tk` package, and these dialogs assume a desktop session with a keyboard. A touch-only Go UI will need an on-screen keyboard and a file picker.

## 4. Pure-Go replacements

### 4.1 Summary table

| need (from §2–3) | pure-Go approach | candidate libs `[INFERENCE: unverified, no network]` | effort | notes |
|---|---|---|---|---|
| Pi camera capture | V4L2 ioctls via `golang.org/x/sys/unix` on the unicam video node + sensor subdev (§4.2) | `github.com/vladimirvivien/go4vl` **uses cgo** (19 files with `import "C"`, e.g. `~/go/pkg/mod/github.com/vladimirvivien/go4vl@v0.3.0/v4l2/format.go:19` = `C.V4L2_PIX_FMT_GREY`). Possibly pure-Go: `github.com/blackjack/webcam`, `github.com/korandiz/v4l` | M | hand-written struct layouts must match the ABI. Pick **arm64 only** |
| Mac rig capture | ffmpeg subprocess (`-f avfoundation … -f rawvideo pipe:1`), or a raw TCP stream from a Pi, or cgo AVFoundation behind a `darwin` build tag | — | S–M | cgo is cheap on a native Mac build. The no-cgo goal only matters for Pi cross-builds. See §4.3 |
| MJPEG decode (remote stream, `scripts/stream_camera.py:231-232`) | stdlib `image/jpeg` + `mime/multipart` | — | S | JPEG is 8-bit and lossy, so it is wrong for measurement. Use raw Gray16 over TCP |
| RAW10 unpack, mirror, uint16 scaling | about 40 lines (`capture/picamera.py:355-418`, `capture/base.py:11-24`) | — | S | skip the 0..65535 rescale and keep native counts plus `maxVal` |
| colour conversion | luma = 0.299R+0.587G+0.114B (`capture/picamera.py:270-272`); gray→RGBA happens when drawing | — | S | — |
| rotation (`warpAffine` + `getRotationMatrix2D` + `transform`) | inverse-map bilinear sampling **only for the rows needed** (ROI ± perpendicular width, black strips, preview crop) | — | S | about 60 lines. Avoids rotating the full frame on every frame (§2.3) |
| resize (`INTER_AREA`, bilinear) | box filter for integer downscale, bilinear otherwise | `golang.org/x/image/draw` (`CatmullRom`, `ApproxBiLinear`) | S | — |
| Sobel + PCA auto-level | separable Sobel 3×3 (ksize > 3 is used up to 31, `processing/spectrum_transform.py:101-104`) plus a closed-form 2×2 eigenvector | — | S | parity test against Python output |
| findContours / fitEllipse | drop: visualisation only (`processing/extraction.py:423-465`) | — | — | — |
| addWeighted | per-pixel lerp | — | S | — |
| drawing (lines, AA, rects, circles, ellipses, polylines, arrows, fillPoly) | software rasteriser on `image.RGBA`: Wu/AA lines, scanline fill | `golang.org/x/image/vector` (AA path rasteriser), `github.com/fogleman/gg` (pure Go, slower), `github.com/srwiley/rasterx`, `github.com/tdewolff/canvas` | M | the canvas is only 640×400 (`config.py:628-639`) |
| text (`putText`, `getTextSize`, Hershey) | bitmap or TTF font with metrics | `golang.org/x/image/font/basicfont`, `…/font/opentype` + `…/font/gofont`. Or port the Hershey stroke font, which is public-domain data | M | `font_scale` 0.35 at 640 px (`config.py:383`). Layouts in buttons and sliders depend on the metrics |
| icons (`gui/icons.py`, 76 calls) | embedded PNG sprites (`go:embed`) or a port of the vector code | — | S–M | sprites are cheaper to draw on the Pi |
| window/imshow/waitKey/mouse | display sink + input source (§4.4) | — | M–L | the biggest design change |
| PNG export (`imwrite`) | stdlib `image/png` | — | S | the BGR→RGB swap disappears |
| SVG/EPS/PDF export (matplotlib) | write SVG directly (text format); PDF via a library | `gonum.org/v1/plot` (vgsvg/vgpdf/vgeps backends), `github.com/go-pdf/fpdf`, `github.com/signintech/gopdf`, `github.com/tdewolff/canvas` | M | multi-page PDF with patch + text + plot (`export/graph_export.py:445-540`). Could be desktop-only |
| find_peaks / peak_widths / savgol / PCHIP / polyfit / bounded minimise / Gaussian | own `dsp` package; gonum for linear algebra, NelderMead, FritschButland | `gonum.org/v1/gonum` (local cache v0.17.0: `~/go/pkg/mod/gonum.org/v1/gonum@v0.17.0/interp/cubic.go:116,212,376`, `~/go/pkg/mod/gonum.org/v1/gonum@v0.17.0/optimize/neldermead.go:64`, `~/go/pkg/mod/gonum.org/v1/gonum@v0.17.0/mat/eigen.go:83`; the only `import "C"` is behind `//go:build fortran` in `~/go/pkg/mod/gonum.org/v1/gonum@v0.17.0/mathext/internal/amos/amoslib/fortran.go:5`) | M | golden-vector tests generated from the Python code |
| colour science | port from §3.4 using embedded CSVs | parts of `EasyRobot/x/math/colorscience` (§5.3) | M | float64 throughout. EasyRobot uses float32 |
| GPIO LED | GPIO character device | `github.com/warthog618/go-gpiocdev` v0.10.0 (in the local cache; no `import "C"` found under `~/go/pkg/mod/github.com/warthog618/go-gpiocdev@v0.10.0/`) | S | 3 kHz software PWM from Go will jitter `[INFERENCE]`. See spike S10 |
| config (tomli_w) | TOML library or JSON | `github.com/BurntSushi/toml`, `github.com/pelletier/go-toml/v2` | S | — |
| tkinter dialogs | on-canvas modal: on-screen keyboard, list picker | — | M | needed for touch anyway |

### 4.2 Pi camera capture options (OV9281 on CSI, Pi Zero 2 W)

The Pi Zero 2 W uses the **bcm2835-unicam** CSI receiver. rp1-cfe is the Pi 5 receiver and does not apply `[INFERENCE]`. Boot config: `camera_auto_detect=0`, `dtoverlay=ov9281,arducam` (`Makefile:104-108`; `README.md:265-279`).

| option | how | pros | cons | verdict |
|---|---|---|---|---|
| **A. Direct V4L2 (pure Go)** | `/dev/videoN` (unicam) + `/dev/v4l-subdevN` (ov9281). `VIDIOC_S_FMT` with Y10P (packed RAW10) or GREY. `REQBUFS`+`mmap`. `QBUF/DQBUF`. `STREAMON`. Controls `exposure` (in lines), `analogue_gain`, `vertical_blanking` (frame length → long exposures), `horizontal_flip` via `VIDIOC_S_CTRL` on the subdev `[INFERENCE: names from the mainline ov9282 driver]` | no cgo, no libcamera. Full control and true raw linear data. Small binary | must know whether unicam is in video-node-centric or media-controller mode. In MC mode the subdev format is set separately via `VIDIOC_SUBDEV_S_FMT` `[INFERENCE]`. No per-frame "applied exposure" metadata (libcamera's DelayedControls), so the AE must skip a fixed number of frames. Today's code already skips 2 frames (`processing/auto_controls.py:6,27`). Exposure must be converted from µs to lines using pixel rate and HBLANK. The maximum exposure depends on the VBLANK range, so the picamera "10 s" limit (`capture/picamera.py:116-118`) may not hold | **recommended** |
| B. go4vl (cgo) | same as A, using library struct defs | less code | cgo: cross-compiling needs a C cross-toolchain and kernel headers (no libraries). EasyRobot's wrapper handles only RGB/YUV/MJPEG/GREY, with no Y10/Y16 (`EasyRobot/x/marshaller/v4l/device.go:247-270`), and leaves MJPEG undecoded (`EasyRobot/x/marshaller/v4l/stream.go:252-255`) | fallback if A stalls |
| C. `rpicam-raw` / `rpicam-vid` subprocess | pipe raw or YUV frames to stdout, parse in Go | no V4L2 code. libcamera handles the topology | exposure and gain are fixed on the command line. Changing them means restarting the process (seconds), so the app's AE loop (`processing/auto_controls.py:55-160`) breaks. The YUV path goes through the ISP tuning (gamma etc.), which is non-linear `[INFERENCE]` | bring-up and spikes only |
| D. libcamera via cgo | C++ API wrapped in C shims | same behaviour as picamera2 | libcamera has no stable C API `[INFERENCE]`. Heavy C++ cgo, painful cross-builds | reject |
| E. Keep Python capture and send raw frames over a local socket | picamera2 → Unix socket → Go | reuses working code | keeps Python, numpy and libcamera on the device, which is the thing being removed | interim only |

Relevant facts for A: the app already bypasses the ISP for mono. It captures `raw` (`capture/picamera.py:149-150,176-193`), scales linearly (`capture/picamera.py:279-280`) and does its own black-level subtraction from top and bottom strips (`processing/extraction.py:137-148,177-178`). So libcamera provides nothing the pipeline needs beyond sensor control.

### 4.3 Mac rig capture

| option | exposure control | bit depth | notes |
|---|---|---|---|
| ffmpeg subprocess (`-f avfoundation -pix_fmt gray -f rawvideo pipe:1`) | none through ffmpeg `[INFERENCE]` | 8-bit | pure Go on the app side; needs ffmpeg installed |
| cgo AVFoundation backend (`//go:build darwin`) | AVFoundation on macOS exposes little manual exposure for external UVC cameras `[INFERENCE]`; UVC controls may need IOKit/libusb | 8-bit typically | cgo is fine on a native Mac build |
| Raw Gray16 over TCP from a Pi or Linux box running the Go capture headless | full (on the remote side) | 10-bit | the same Go capture code; the Mac only renders and analyses |
| current Python path: OpenCV `VideoCapture` | **broken in practice on Linux/Mac** `[INFERENCE]`: exposure is sent as log2(seconds) clamped to [-13,-1] for every non-stream backend (`capture/opencv.py:16-19,62-64,137-142,236-240`). That is the DSHOW/MSMF convention. V4L2 expects 100 µs units, and AVFoundation largely ignores the property | 8-bit (`capture/opencv.py:148-150`) | see Improvement #4 |

### 4.4 Display and touch on the Pi Zero 2 W

Boot config uses `vc4-kms-v3d`, `waveshare-35dpi` and `waveshare-touch-35dpi`, with `max_framebuffers=2` (`Makefile:105-108`). The layout canvas is 640×400 on a 640×480 panel (`config.py:628-639`). Today `cv2.imshow` needs a desktop session (Qt/GTK highgui; see the toolbar remarks at `display/renderer.py:329-334`).

| option | cgo | needs desktop | RAM/CPU | verdict |
|---|---|---|---|---|
| **/dev/fb0 (fbdev emulation on vc4 KMS)**: mmap, write XRGB8888/RGB565 | no | no (Pi OS Lite; hide the console cursor) | ~1.2 MB/frame copy at 640×480×4 | **start here**. About 100 lines |
| DRM/KMS dumb buffer + page flip | no (ioctls via `x/sys/unix`) | no; must be DRM master | same, plus vsync and no tearing | upgrade path if tearing is visible. About 300 lines `[INFERENCE]` |
| Ebiten / Gio | yes on Linux (GLFW/X11 or EGL/Wayland) `[INFERENCE]` | yes (X11/Wayland compositor) | GL context and compositor RAM on a 512 MB board | reject for the device. Fine on the Mac |
| Web UI served from the Pi (stdlib `net/http`; canvas mirrored as PNG/MJPEG plus input POSTs, or JSON spectra + SSE + browser canvas) | no | no | encode cost only when a client is connected | **add as a second sink**. It also gives the Mac and phone a UI, and replaces tkinter dialogs remotely |
| Touch: evdev `/dev/input/eventN` | no (`encoding/binary`; `input_event` is 24 bytes on arm64 and 16 on armv7) | no | — | rotation and calibration mapping are done in the app, because there is no compositor. Candidate lib: `github.com/holoplot/go-evdev` `[INFERENCE: unverified]` |

## 5. EasyRobot gocv attempt vs actual needs

### 5.1 What gocv is used for there

Module-wide `go.mod` with `gocv.io/x/gocv v0.42.0` (`EasyRobot/go.mod:16`) and `github.com/vladimirvivien/go4vl v0.3.0` (`EasyRobot/go.mod:15`). gocv v0.42.0 targets OpenCV 4.12.0 (`~/go/pkg/mod/gocv.io/x/gocv@v0.42.0/Makefile:8`) and links via `pkg-config: opencv4` (`…/cgo.go:8`).

| file | gocv use | PySpectrometer3 equivalent |
|---|---|---|
| `EasyRobot/cmd/spectrometer/internal/calibrate/camera.go:374-396` | highgui display sinks with mouse/key/close callbacks (through `x/marshaller/gocv`) | `display/renderer.py:349-371` |
| `EasyRobot/cmd/spectrometer/internal/calibrate/camera.go:543-579` | strip detection: `CvtColor` → `AdaptiveThreshold` → `MorphologyEx` → `FindContours` → `MinAreaRect` | Python uses Sobel + PCA instead (`processing/spectrum_transform.py:95-149`) |
| `EasyRobot/cmd/spectrometer/internal/calibrate/extract.go:28-58` | `GetRotationMatrix2D`, `WarpAffine` (region), `Flip`, `CvtColor` | `processing/spectrum_transform.py:177-201` |
| `EasyRobot/cmd/spectrometer/internal/render/renderer.go:111-405` | `Line`, `PutText` (Hershey plain), `Rectangle` | the drawing primitives in §2.1 |
| `EasyRobot/cmd/spectrometer/internal/config/validator.go:394-395` | camera enumeration via `x/marshaller/gocv` | `capture/opencv.py:67-80` |
| `EasyRobot/x/marshaller/gocv/*` (3.7k lines) | `VideoCapture` (`loader_device.go:18-24`), highgui GUI event loop (`display_writer.go:102-369`), `IMRead`, DNN (`dnn.go:13`) | — |
| `EasyRobot/x/math/tensor/gocv/*` (1.4k lines) | Mat↔tensor adapters | — |

gocv references: `cmd/spectrometer/internal` 53 refs / 16 symbols, `x/marshaller/gocv` 37, `cmd/display/*` 25, `x/math/tensor` 15 (`easyrobot_gocv.tsv`).

### 5.2 Cost of the gocv route on a Pi Zero 2 W

| cost | detail |
|---|---|
| OpenCV build | gocv 0.42 expects OpenCV 4.12 (`Makefile:8`). Distro `libopencv-dev` versions in Bookworm/Trixie probably lag `[INFERENCE]`. Building natively on 512 MB RAM needs swap and hours `[INFERENCE]` |
| cross-compile | cgo + C++ toolchain + an arm64 sysroot containing the OpenCV libraries. `CGO_ENABLED=0` is impossible for any package importing gocv |
| runtime | highgui still needs GTK/Qt and a desktop session, which is the same problem as Python today. Shared OpenCV libraries total tens of MB `[INFERENCE]` |
| what it buys | about 10 primitive kernels (§2.3) that are easy to write in Go |

Verdict: gocv costs a lot and gives little for this app. Every gocv use in EasyRobot's spectrometer maps to a small pure-Go routine, or to the display sink in §4.4.

### 5.3 Reusable pure-Go pieces in EasyRobot (all checked for no `gocv`/`import "C"` in the listed packages)

| package | content | reuse? | caveat |
|---|---|---|---|
| `EasyRobot/x/math/colorscience` (3.8k lines) | embedded CIE CSVs (`data_loader.go:11`), XYZ/Lab/RGB conversions (`conversions.go:9-145`), CAT (`adaptation.go:24-99`), ΔE76/94/2000 (`color_types.go:133-176`), integration kernel (`integration.go:11-45`), CCT (`temperature.go:15-155`), CRI (`temperature.go:207`), peak/valley detection (`analysis.go:34,87`) | **yes, as a base** | float32 types (`spd.go:218-232`). CCT uses McCamy/Robertson, not Ohno 2013. Correctness unverified; validate against colour-science goldens |
| `EasyRobot/x/math/filter/savgol` | SG filter (`savgol.go:15-200`) | **no, as is** | **Bug**: `Process` keeps a ring buffer, but dot-product index `(index-halfWindow+i) mod W` (`savgol.go:79`) rotates the window. The centre coefficient multiplies the oldest sample. Also, `if sg.index < halfWindow` (`:72`) uses the wrapping ring index, so for each window cycle halfWindow samples pass through unfiltered. It is also causal, unlike scipy's zero-phase `savgol_filter` |
| `EasyRobot/x/math/mat` | QR (`qr.go`), Cholesky, pseudo-inverse (`pseudo_inverse.go`), NNLS (`nnls.go`) | yes, for polyfit/least squares | float32 `[INFERENCE: matches vec/mat types]`; for polyfit at high degree, float64 via gonum is safer |
| `EasyRobot/x/math/interpolation` | lerp, Catmull-Rom/Hermite segments (`spline.go:6-32`), RBF, kriging | partial | no PCHIP |
| `EasyRobot/x/marshaller/v4l` (2.2k lines, `//go:build linux`) | device enumeration, controls by name, frame loop (`device.go`, `stream.go:126-255,525-546`) | ideas only | built on go4vl (cgo). No Y10/Y10P/Y16 (`device.go:247-270`). Defaults to MJPEG (`device.go:90-91`) |
| `EasyRobot/x/devices` | `pin_linux.go` (sysfs GPIO, `:26-40`), `pwm_linux.go` (sysfs PWM, `:148-176`) | no | sysfs GPIO is deprecated on current kernels `[INFERENCE]`. Use the gpiocdev character device |

Cross-reference: `prior-art-easyrobot.md` covers the rest of the EasyRobot attempt.

## 6. Recommended Go port shape

### 6.1 Packages

```
cmd/spectro/                 main: config → capture → pipeline → sinks (one binary; build tags pick backends)
internal/frame/              Gray16{W,H,Stride,Pix []uint16, MaxVal}; Y10P/Y10/GREY/Y16/YUYV unpack; mirror
internal/capture/            type Camera interface{ Start(); Stop(); Next(ctx) (Frame, error); SetExposure(µs); SetGain(x); Caps() }
  v4l2/      (linux)         pure-Go ioctls, video node + subdev controls, µs↔lines
  rpicam/    (linux)         subprocess fallback for bring-up
  netraw/                    raw Gray16 over TCP (client + server), so the Pi can feed the Mac
  ffmpeg/                    subprocess (Mac/desktop webcams)
  replay/                    recorded frames from disk (tests, CI)
internal/geom/               ROI-only rotated sampling (bilinear), Sobel+PCA auto-level
internal/extract/            median / weighted / max / closed-form Gaussian; black-strip level
internal/dsp/                find_peaks+peak_widths port, centred SG, PCHIP, polyfit, bounded 2-D minimiser
internal/calib/              wavelength calibration, sensitivity (CRR), references
internal/color/              embedded CIE data, XYZ/Lab/CAT/sRGB, CCT (Ohno), CRI, ΔE
internal/session/            modes, traces (dark/white/reference), AE/AG controllers (fixed frame skip)
internal/render/             software canvas (image.RGBA), primitives, font, widgets, graph/waterfall layers
internal/ui/                 input events (touch/mouse/key) → regions → actions; on-screen keyboard/picker
internal/sink/fbdev|drm      (linux) present the canvas; internal/input/evdev (linux) touch
internal/sink/web            net/http: canvas mirror + input; CSV/JSON export endpoints
internal/export/             CSV, PNG (image/png), SVG (hand-written), PDF (library or desktop-only)
internal/gpio/               LED via gpiocdev
```

### 6.2 Strategy

- **Build**: `CGO_ENABLED=0 GOOS=linux GOARCH=arm64` for the Pi (a 64-bit Pi OS is assumed; see the open questions). The Mac build may enable cgo for an optional AVFoundation backend.
- **Capture**: V4L2 raw Y10P/Y10 through `internal/capture/v4l2` (§4.2 A). `rpicam` only for bring-up. Keep frames in native counts with `MaxVal`. Do not rescale to 0..65535 (`capture/base.py:11-19` does this today and then divides back out).
- **Hot path**: capture goroutine → bounded channel (depth 1, drop oldest) → extract → session → render at the display rate. Today this is a capture thread (`spectrometer.py:727`) plus a UI loop that redraws every iteration (`spectrometer.py:782`). Only sample the rows the extractor needs; never rotate the full frame.
- **UI**: one software-rendered 640×400 canvas, presented by fbdev locally and optionally mirrored by the web sink. Input is unified from evdev touch, keyboard and web POSTs. No Ebiten, Gio, X or Wayland on the device.
- **Numerics**: float64. Golden-vector tests produced from the Python implementation (find_peaks, peak_widths, SG, PCHIP, XYZ/Lab/CCT/CRI) before the Python code is retired.
- **Data**: `go:embed` everything in `data/`. This also fixes the cwd-dependent path bug (Improvement #5).

## 7. Risks and first spikes (small, testable; not run)

| # | spike | pass criterion | risk it retires |
|---|---|---|---|
| S1 | On the device: `media-ctl -p`, `v4l2-ctl -d /dev/video0 --list-formats-ext`, `v4l2-ctl -d /dev/v4l-subdev0 -L` | topology (node-centric vs MC), formats (Y10P/Y10/GREY) and control ranges (exposure, analogue_gain, vertical_blanking) written down | whether option A is feasible |
| S2 | Pure-Go V4L2 capture of 300 frames at 1280×800 RAW10 with mmap buffers | sensor fps reached at < 25 % of one A53 core. Unpacked frame equals the picamera2 raw frame of the same scene | ABI/ioctl correctness, CPU |
| S3 | Exposure/gain step test via subdev `S_CTRL`; sweep VBLANK to find the maximum exposure | latency N frames measured (compare with the 2-frame skip in `processing/auto_controls.py:27`); maximum exposure recorded | AE behaviour without libcamera |
| S4 | Write a 640×480 test pattern to `/dev/fb0` at 30 fps on Pi OS Lite; then the same with a DRM dumb buffer | no tearing artefacts that matter, < 10 % CPU, rotation correct | display path |
| S5 | evdev reader for the Waveshare touch | coordinates map to 640×480 under the chosen rotation; struct size correct on arm64 | touch input |
| S6 | Go render of the current layout: 640-point AA trace, graticule, about 20 labels, buttons | < 10 ms per frame on the Zero 2 W | software rendering budget |
| S7 | Golden vectors (Python on a Mac) → Go tests for find_peaks, peak_widths, savgol, PCHIP, polyfit, percentile, XYZ/Lab/CCT/CRI | within tolerance (e.g. 1e-9 relative, peak indices identical) | numeric parity |
| S8 | Mac: ffmpeg avfoundation raw gray → Go; try to lock exposure | frames arrive; exposure-lock feasibility known | second-rig capture |
| S9 | Export one PDF page (patch, text, plot) and one SVG with candidate libs | renders correctly; fonts embedded; size < 200 kB | export |
| S10 | go-gpiocdev software PWM on GPIO22 at 3 kHz vs lgpio | duty-cycle jitter measured with a scope or camera flicker test | LED control |
| S11 | `CGO_ENABLED=0` arm64 build of the skeleton; check RSS on the device | binary < 20 MB, RSS < 50 MB `[INFERENCE: targets]` | memory on the 512 MB board |

## 8. Repo docs vs code drift (found while tracing)

| doc claim | code | note |
|---|---|---|
| frame contract is "10-bit grayscale … values 0–1023" (`docs/ARCHITECTURE.md:396`, `docs/REFACTORING_GUIDE.md:157`) | uint16 rescaled to 0..65535 (`src/pyspectrometer/capture/base.py:7-19,75-83`) | doc is stale |
| opencv backend gain/exposure are "No-op" (`docs/REFACTORING_GUIDE.md:158`) | both are implemented (`src/pyspectrometer/capture/opencv.py:126-142,290-307`) | doc is stale |
| use the curated `OV9281_spectral_sensitivity.csv` (`docs/ARCHITECTURE.md:474-478`) | the file does not exist in `data/sensor_sensitivity/`; code loads `*_extracted.csv` (`src/pyspectrometer/processing/sensitivity_correction.py:13`) | doc is stale |

## Improvement candidates

| # | candidate | evidence (path:line) | value (H/M/L) | effort (S/M/L) | notes |
|---|---|---|---|---|---|
| 1 | Sample only the ROI rows (perpendicular band, black strips, preview crop) along the rotated geometry instead of `warpAffine` on the full frame each frame | `src/pyspectrometer/processing/extraction.py:170-178`, `src/pyspectrometer/processing/spectrum_transform.py:190-201` | H | S | perf on the Pi. Applies to both Python and Go |
| 2 | Replace the per-column `curve_fit` Gaussian with a closed-form or warm-started small LM | `src/pyspectrometer/processing/extraction.py:300-363` | M | S | about 1280 nonlinear fits per frame `[INFERENCE: CPU-bound on a Pi]` |
| 3 | Picamera2: exposure is not applied at start (only gain), yet `_exposure=10000` is reported | `src/pyspectrometer/capture/picamera.py:27,135-136` | M | S | **bug, medium**. libcamera AGC probably keeps running until the first exposure set `[INFERENCE]`. Reported exposure ≠ actual |
| 4 | OpenCV backend sends log2(seconds) exposure to every backend; this is only valid on DSHOW/MSMF | `src/pyspectrometer/capture/opencv.py:16-19,62-64,137-142,236-240` | M | S | **bug, medium** for the Linux/Mac rigs: V4L2 expects 100 µs units `[INFERENCE]`. Gate on `_IS_WINDOWS` |
| 5 | Data dir resolves to `src/data` (does not exist), so loading only works when cwd = repo root | `src/pyspectrometer/processing/sensitivity_correction.py:12,35-45` | M | S | **bug, medium**: running from systemd or another cwd loses the sensor curve silently (it only prints). Use package-relative `parent.parent.parent.parent`/importlib.resources. In Go, use `go:embed` |
| 6 | Colour CAT: docstring says Bradford but the code uses Von Kries; the D65 white comes from the 10° table although sRGB is defined for 2° | `src/pyspectrometer/colorscience/swatches.py:62-75` | M | S | **bug, low–medium**: small but systematic display-colour error (D65 xy 2° = 0.3127,0.3290 vs 10° = 0.3138,0.3310). Affects the owner's colour use case |
| 7 | Fallback sRGB encoding uses gamma 2.2 instead of the sRGB piecewise OETF | `src/pyspectrometer/colorscience/swatches.py:79-84`, `src/pyspectrometer/colorscience/chromaticity.py:191-197` | L | S | only without colour-science, which is exactly the Go situation, so do it right there |
| 8 | Two Savitzky–Golay implementations with different edge handling | `src/pyspectrometer/processing/filters.py:11-61`, `src/pyspectrometer/processing/sensitivity_curve_fit.py:103` | L | S | port one. `np.asmatrix` (`filters.py:54`) is a legacy API |
| 9 | Two XYZ integration paths (`np.trapezoid` vs `colour.sd_to_XYZ`) | `src/pyspectrometer/colorscience/xyz.py:131-143`, `src/pyspectrometer/data/reference_spectra.py:362-382` | L | S | results can differ slightly. Pick one for the Go port |
| 10 | Undeclared GUI dependency: tkinter modal dialogs, unusable on a touch-only device | `src/pyspectrometer/utils/dialog.py:4-58`, `src/pyspectrometer/modes/measurement.py:644-648`, `src/pyspectrometer/csv_viewer/spectrometer.py:37-41` | M | M | Go: on-canvas keyboard/picker + web sink |
| 11 | Do not reuse the EasyRobot SG filter: rotated window and periodic passthrough | `EasyRobot/x/math/filter/savgol/savgol.go:72,79` | H (for the port) | S | **bug, high** if reused. Not used by PySpectrometer3 |
| 12 | Drop gocv entirely; pure-Go kernels + fbdev/DRM + evdev + web sink | §2.3, §5.2; `EasyRobot/go.mod:16` | H | M | `CGO_ENABLED=0` arm64 single binary |
| 13 | Pure-Go V4L2 raw capture with subdev controls, replacing picamera2/libcamera | `src/pyspectrometer/capture/picamera.py:140-193`; §4.2 | H | M | gated by spikes S1–S3 |
| 14 | Keep native counts plus `MaxVal` instead of rescaling to 0..65535 and dividing back | `src/pyspectrometer/capture/base.py:11-19`, `src/pyspectrometer/processing/extraction.py:180-192` | L | S | one fewer float pass per frame. Clearer contract |
| 15 | Raw Gray16-over-TCP stream (replacing MJPEG) so one Pi camera can feed the Mac UI losslessly | `scripts/stream_camera.py:231-232` (JPEG, 8-bit) | M | S | MJPEG is lossy and 8-bit, which is wrong for ND/colour measurements |
| 16 | Update stale docs (frame contract, opencv no-op, curated CSV) | §8 | L | S | — |
| 17 | Sprite icons instead of 76 vector draw calls | `src/pyspectrometer/gui/icons.py:1-510` | L | S | cheaper rendering, simpler Go port |

## Open questions for the owner

1. Pi OS release on the device: Bookworm or Trixie? 32-bit (armhf) or 64-bit (arm64)? Kernel version (`uname -a`)? This decides the V4L2/evdev struct ABI and whether unicam runs in media-controller mode.
2. Camera overlay and module: `dtoverlay=ov9281,arducam` (as in the `Makefile`) or the generic `ov9281`? Module vendor and lens? Is `camera_auto_detect=0` in use? Output of `media-ctl -p` and `v4l2-ctl --list-formats-ext`, if available.
3. Does the Pi currently boot to a desktop (labwc/X) for `cv2.imshow`, or Lite? Is a Lite + direct-framebuffer device acceptable?
4. Waveshare touch controller (driver/IC behind `waveshare-touch-35dpi`) and the display rotation in use?
5. Second rig (glass fibre + camera on the Mac): which camera (UVC webcam model, industrial USB camera, or a Pi camera streamed over the network)? Does it need manual exposure and more than 8 bits?
6. Is a web UI (from the Pi to a phone or Mac) wanted, or must everything stay on the 3.5" screen?
7. Must PDF/SVG export run on the device, or is CSV on the device plus reports on the desktop enough?
8. LED: why 3 kHz on GPIO22? Would a lower frequency, or a hardware-PWM-capable pin, be acceptable, given which GPIOs the DPI display leaves free?
9. Target frame/update rate on the device, and which preview modes (`window`/`spectrum`/`full`/`none`) are actually used?
