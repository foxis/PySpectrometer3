# PySpectrometer3: architecture

Static analysis at `845c232` (2026-05-24), branch `main`. Nothing was built, installed or run. Paths are relative to the repo root. `[INFERENCE]` marks anything I did not read directly in code. Helper scripts (stdlib `ast` only): `/Users/andrius/projects-mb/_scratch/spectrometer/ArchAnalyst/{imports,excepts}.py`.

Other docs go deeper on these topics: [calibration.md](calibration.md), [capture-and-modes.md](capture-and-modes.md), [opencv-usage.md](opencv-usage.md).

---

## 1. Inventory

`src/` has 24,873 lines of Python in 113 files, tests included (`wc -l`). Tests account for 1,871 of those lines. Root modules (`__init__`, `__main__`, `bootstrap`, `cli`, `config`, `spectrometer`) add up to 2,429 lines.

| Path | Files / lines | Purpose |
|---|---|---|
| `src/pyspectrometer/__main__.py` | 372 | argparse CLI and `main()`. It loads config, applies CLI overrides, picks the capture backend, then builds and runs `Spectrometer` (`__main__.py:27-368`). |
| `src/pyspectrometer/cli.py` | 391 | Poetry script entry points. Each one rewrites `sys.argv` and calls `__main__.main` (`cli.py:116-125`). Also LED, stream, viewer and list-cameras commands. |
| `src/pyspectrometer/bootstrap.py` | 110 | Composition helpers. Builds the extractor, pipeline (normalization → SG → peaks), auto-gain/exposure controllers, exporter and reference loader (`bootstrap.py:41-102`). |
| `src/pyspectrometer/config.py` | 730 | Dataclass config schema with TOML load/save, search paths, presets and window geometry (`config.py:13-730`). |
| `src/pyspectrometer/spectrometer.py` | 811 | Orchestrator. Wires components, owns the main loop and capture thread, and implements the export callbacks (`spectrometer.py:57-811`). |
| `capture/` | 4 / 932 | `CameraInterface` ABC and uint16 scaling helper (`capture/base.py:8-92`). Picamera2 backend with raw10 unpacking (`capture/picamera.py`). OpenCV backend for webcam, V4L, RTSP and HTTP MJPEG (`capture/opencv.py`). |
| `colorscience/` | 5 / 1,033 | XYZ and L\*a\*b\* (`xyz.py`), CCT and CRI (`illumination_metrics.py`), swatches and ΔE (`swatches.py`), CIE xy diagram (`chromaticity.py`). Uses colour-science. |
| `core/` | 7 / 1,594 | `Calibration` with Cauchy, PCHIP or linear fits (`core/calibration.py`), `ModeContext` (`core/mode_context.py`), `SpectrumData` (`core/spectrum.py`), reference-spectrum manager, overlays, and `calibration_io.py` (unused, see §9). |
| `csv_viewer/` | 6 / 1,967 | Viewer for exported CSVs with no camera. Has its own loop, a `NullCamera` stub and a calibration sub-mode. |
| `data/` (package) | 5 / 660 | Reference spectra (CIE via colour-science plus CSV files), loader and search paths, CSV I/O. |
| `display/` | 11 / 3,216 | `DisplayManager` (`renderer.py`, 1,700 lines): windows, mouse, composition, `cv2.imshow`. Also graticule, peaks, markers, spectrum curve/fill, viewport, waterfall, calibration preview. |
| `export/` | 4 / 1,385 | CSV exporter (`csv_exporter.py`, 737 lines). SVG, EPS and PDF via matplotlib Agg (`graph_export.py`). |
| `gui/` | 5 / 1,933 | Widgets drawn with OpenCV: buttons, two-row control bar, vertical and horizontal sliders, 76 icon primitives (`gui/icons.py`). |
| `hardware/` | 2 / 332 | Lamp GPIO through gpiozero and lgpio, active only on Pi Zero models (`hardware/led.py:59-68`). |
| `input/` | 2 / 161 | `KeyboardHandler`. **Never used**: it is only re-exported (`input/__init__.py:3-5`). Keys actually go through the control bar (§6). |
| `modes/` | 8 / 3,435 | `BaseMode` ABC (`modes/base.py`) plus calibration (720), colorscience (997), measurement (659), raman (281) and waterfall (221, subclass of measurement, `modes/waterfall.py:19`). |
| `processing/` | 21 / 3,689 | Extraction (rotation, strip, black level, `extraction.py`), spectrum_transform, pipeline, normalization, SG filter, peak detection, auto controls, sensitivity correction and fit, reference correction, Raman. `calibration/` holds peak/dip matching (RANSAC/Hough) and the Cauchy fit. |
| `utils/` | 5 / 229 | Wavelength→RGB (`utils/color.py:18`), Tk dialogs (`utils/dialog.py`), scaling helpers. |
| `tests/` | 18 / 1,871 | pytest. `src/conftest.py` replaces `cv2` with a `MagicMock` for the whole session (`src/conftest.py:1-7`). See §10. |
| `scripts/` | 6 | Pi setup: `setup-partitions*.sh`, `setup-safe-shutdown.sh`, `setup-performance.sh`. Also `stream_camera.py` (309 lines, Picamera2 MJPEG server) and `extract_sensor_curve.py` (232 lines, digitises datasheet curves). |
| `experiments/` | 15 py / 2,795 | Calibration matcher experiments and benchmarks (`_bench.py`, `benchmark_csvs.py`, `time_peakdip.py`), plus debug scripts. The directory is listed in `.gitignore` but its files are tracked anyway. |
| `data/` (repo root) | 17 files / 324 KB | CIE D50, D65 and 1931/1964 CMF CSVs, Hg lamp, FL `.prn` files, sensor sensitivity curves (OV9281, IMX…), `reference/*.csv`. Code references only some of these: Hg (`core/reference_spectrum.py:113`), D65 (`:204`) and sensor curves (`processing/sensitivity_correction.py:12-14`). |
| `raman/` | 19 MB | Raman compound datasets (`.xlsx`, `.csv`, `polystyrene.dat`). **Nothing in `src/`, `experiments/` or `scripts/` references them** (grep). |
| `Makefile` | 128 | Pi setup targets only: packages, partitions, safe-shutdown, display, performance. It has no test or lint targets (`Makefile:10-11`). |
| `docs/` | 11 md / 2,182 | Design notes. Checked against code in §4 and §10. |
| lock files | — | `poetry.lock` **and** `uv.lock` are both tracked. |

---

## 2. Entry points

### 2.1 Poetry scripts (`pyproject.toml:27-43`)

| Script | Function | Effect |
|---|---|---|
| `calibrate`, `measure`, `colors`, `raman`, `waterfall` | `cli.calibrate`, … (`cli.py:128-200,320-322`) | `_run(mode, _camera_arg())` rebuilds argv as `--mode X [--camera C] + passthrough` and calls `__main__.main()` (`cli.py:116-125`). |
| `fit_csv` | `cli.fit_csv` (`cli.py:133-185`) | Offline pixel→λ fit from a CSV using FL12. |
| `view_csv` / `viewer` | `cli.view_csv` (`cli.py:342-391`) | CSV viewer, configured from `csv_viewer.toml`. |
| `stream` | `cli.stream` (`cli.py:303-317`) | Runs `scripts/stream_camera.py` as a subprocess (MJPEG over HTTP). |
| `led`, `led-on`, `led-off`, `led-pwm` | `cli.py:213-300` | GPIO lamp control. |
| `list-cameras` | `cli.py:325-339` | Probes OpenCV device indices. |
| `lint`, `format` | `cli.py:203-210` | `ruff check` / `ruff format` on `src/`. |

`bootstrap.py` is not an entry point. It is the composition helper called from `Spectrometer.__init__` (`spectrometer.py:87`).

### 2.2 CLI flags (`__main__.py:67-187`)

`--window WxH`, `--fullscreen`, `--waterfall`, `--waveshare`, `--gain`, `--width` (default **1280**), `--mode` (calibration|measurement|raman|colorscience|waterfall, default measurement), `--laser` (785), `--color`, `--bit-depth` (8|10|16, default **10**), `--camera SOURCE`, `--list-cameras`, `-c/--config PATH` (a leading `!` means a file under the app config dir), `--show-config`, `--csv [PATH]`, `--version`.

### 2.3 Startup sequence

1. `--show-config` and `--list-cameras` print and exit (`__main__.py:209-238`).
2. `--csv` starts `CsvViewerSpectrometer(config=load_config(...))` with **no `config_path`** (`__main__.py:240-265`). See bug B9.
3. `load_config` runs, then `Config.from_args(...)` (`__main__.py:297-313`). Then `apply_window_geometry` if `--window` was given (`:315-322`).
4. Backend selection: `--camera` picks `capture.opencv.Capture`, otherwise `capture.picamera.Capture` (`:324-333`). There is no automatic fallback, so on a Mac without `--camera` the app fails inside `Picamera2` import (`capture/picamera.py:95-101`).
5. `camera.start()` (`__main__.py:335`). If the camera size differs from the config size, it prints "uncalibrated" and sets `load_calibration=False` (`:336-344`). **That flag is never used** (`spectrometer.py:67`), and `run()` always calls `self._calibration.load()` (`spectrometer.py:709`).
6. `Spectrometer(config, camera, mode, …)` picks the mode with a `match` statement (`spectrometer.py:104-123`), builds `DisplayManager`, then `ModeContext`, then `mode.set_normalization`, then `mode.setup(ctx)` (`:122-128`). Finally `spectrometer.run()`.

The mode is fixed for the life of the process. Switching modes at runtime is listed as future work (`docs/ARCHITECTURE.md:642`).

---

## 3. Runtime model

### 3.1 Loop (`spectrometer.py:698-795`)

- **Pre-loop** (`:709-727`):
  - Load calibration and push rotation, y-centre and strip width into the extractor (`:709-712`).
  - If not in calibration mode and order==0, show a Tk "calibrate first" dialog (`:714-715`).
  - Call `camera.start()` a second time (`:717`; the call is idempotent, `capture/picamera.py:92-93`).
  - `setup_windows()`, `mode.on_start(ctx)`.
  - Create `queue.Queue(maxsize=1)` and start a daemon capture thread.
- **Capture thread** (`:168-180`) loops on `camera.capture()` and uses `put_nowait`. When the queue is full it drops the old frame and puts the new one. **Exceptions are swallowed and the loop retries immediately with no sleep.**
- **Main iteration** (`:731-787`):
  1. If AE or AG is on, the main thread calls `camera.capture()` **directly** (`:733-735`). The capture thread keeps running, so two threads call `capture()` concurrently. Otherwise it does a non-blocking `get_nowait()` (`:737-740`).
  2. If a frame arrived:
     - `_process_intensity`: extract, freeze, peak-hold, then mode accumulate (calibration) or `mode.process_spectrum`, then sensitivity division (`:182-226`).
     - `_run_pipeline`: build `SpectrumData`, then normalization → SG (disabled by default, `bootstrap.py:89`) → peaks (`:228-253`).
     - `transform_spectrum_data` (Raman wavenumbers), click-region peaks (`:746-747`).
     - Waterfall raw buffer and REC writer (`:749-755`).
     - AE/AG step on the raw ROI max (`:756-763`).
  3. **On every iteration, new frame or not:** compute capture progress, call `mode.update_display(...)` and `display.render(...)` (`:770-782`, comment: "Redraw every iteration so pie updates").
  4. `cv2.waitKey(1)` → `display.handle_key` → control-bar shortcut (`:784-786`). Then `_check_window_closed` via `getWindowProperty` (`:298-309`).
- **Shutdown** (`:788-795`): `camera.stop()` **before** `capture_thread.join(2.0)`, so stop can race an in-flight `capture()`. Then `destroyAllWindows`. The lamp is **not** switched off.
- **Frame-rate control:** none in the loop. Picamera2 sets `FrameDurationLimits` to (1e6/fps, 10 s) with `fps=30` by default (`capture/picamera.py:116-118`, `config.py:341-351`). The UI loop runs as fast as rendering allows.

Consequences of rendering every iteration:
- `WaterfallDisplay.update` is called from `render()` whenever the view is not frozen (`display/renderer.py:1023-1024`), and it inserts a row on every call (`display/waterfall.py:48-74`). **The waterfall therefore scrolls at render rate, not frame rate, and duplicates rows when exposures are longer than a render pass.** The time axis has no fixed meaning. (The CSV REC path is fed per frame, `spectrometer.py:749-755`, so it is unaffected.)
- `ColorScienceMode.update_display` recomputes XYZ, CCT and **CRI** every iteration (`modes/colorscience.py:352-370`).

### 3.2 Mode lifecycle

| Hook | Called from | Notes |
|---|---|---|
| `__init__` | `spectrometer.py:104-123` | Creates `ModeState`: integration none/avg/acc, lamp flag (`modes/base.py:28-44`). |
| `set_normalization` | `spectrometer.py:127` | Injects the pipeline `NormalizationProcessor` (`modes/base.py:76-78`). |
| `setup(ctx)` | `spectrometer.py:128` | Registers common button callbacks and slider callbacks (`modes/base.py:177-217`). Subclasses add their own. |
| `get_buttons()` | `DisplayManager` builds `ControlBar` | Mode is the single source of buttons. |
| `on_start(ctx)` | `spectrometer.py:721` | Default does nothing (`modes/base.py:149-151`). |
| `process_spectrum` / `accumulate_spectrum` | Per frame (`spectrometer.py:203-213`) | Calibration mode uses `accumulate_spectrum`, the other modes use `process_spectrum`. The orchestrator reads `mode._last_measured_pre_correction` through `getattr`, which couples it to a private field (`:212`). |
| `transform_spectrum_data`, `get_graticule` | Per frame / per render | Raman overrides both. |
| `update_display` | Every loop iteration (`:779`) | Sets overlays and status. |
| teardown | — | **No `on_stop` hook exists.** |

`ModeContext` (`core/mode_context.py:46-141`) is a mutable dataclass holding:
- services: camera, calibration, display, exporter, extractor, auto controllers, reference loader, sensitivity engine;
- callbacks injected by the orchestrator (`spectrometer.py:143-153`);
- per-frame state (`last_*`) and flags (frozen, hold, AE/AG, sensitivity).

Waterfall mode attaches undeclared attributes (`waterfall_raw_buffer`, `waterfall_rec_writer`) that the orchestrator reads with `getattr` (`spectrometer.py:750-755`). `ModeType` has no WATERFALL member (`modes/base.py:19-25`).

### 3.3 Data flow

```mermaid
flowchart LR
    subgraph T1[capture thread]
        CAM["Picamera2 capture_array('raw')<br/>R10 packed → _unpack_raw10<br/>→ scale_to_uint16 (float32 pass)"] --> Q[(Queue maxsize=1<br/>drop-oldest)]
    end
    CAM -. AE/AG on: main thread also calls capture() .-> MAIN
    Q -->|get_nowait| MAIN{frame?}
    MAIN -->|yes| EXT["SpectrumExtractor.extract<br/>warpAffine full frame if |θ|≥0.01°<br/>→ float32 full frame<br/>→ strip weighted-sum / median / max / gaussian<br/>→ minus top/bottom black strips → /65535"]
    EXT --> HOLD[freeze / peak-hold]
    HOLD --> MODE["mode.process_spectrum<br/>(avg/acc, dark/white)<br/>or calibration accumulate"]
    MODE --> SENS[SensitivityCorrection.apply<br/>÷ CMOS or user curve]
    SENS --> PIPE["ProcessingPipeline<br/>Normalization → SG (off) → PeakDetector"]
    PIPE --> TR[transform_spectrum_data<br/>Raman cm⁻¹]
    TR --> LD[(ctx.last_data)]
    TR --> AE[AE/AG controller → camera.gain/exposure]
    TR --> REC[waterfall buffer / REC CSV]
    MAIN -->|always| UPD[mode.update_display]
    LD --> UPD --> REN["DisplayManager.render<br/>graph + control bar + preview + waterfall.update<br/>→ cv2.imshow"]
    REN --> KEY["cv2.waitKey(1) → ControlBar.handle_key<br/>mouse → _handle_mouse"]
    KEY --> MAIN
    LD -->|button| EXP["CSVExporter / matplotlib SVG·PDF<br/>Tk label dialog"]
```

---

## 4. Configuration

### 4.1 Location and precedence

- **Search order** (`config.py:36-52`). An explicit `--config` path is the only path tried. Otherwise, in order: `$PYSPECTROMETER_CONFIG`, `~/.config/itohio/spectral/config.toml` (`config.py:13-15`), `./pyspectrometer.toml`. The first existing file is merged over the defaults (`config.py:80-101`).
- **Missing file**: defaults are used. With an explicit path, that path is returned so the first save creates it (`config.py:99-101`). A **malformed TOML raises `tomllib` errors uncaught** (`config.py:95-96`; `__main__.py:297` has no try).
- **CSV viewer**: separate `csv_viewer.toml` overlaid on the main config (`config.py:128-154`), but only for `poetry run viewer` (`cli.py:362-374`).
- **Save**: `save_config` writes the **whole** `Config` (`config.py:157-179`, dict at `:182-265`). It opens the target with `"wb"`, which truncates first, and writes in place. There is no temp file and no rename, so a power cut mid-write leaves a truncated TOML (`config.py:174`). The read-only-root setup keeps `/home` writable (`scripts/setup-safe-shutdown.sh:8-15`), so this risk is real on the Pi.
- **Persistence of calibration and sensitivity**:
  - `Calibration._write_config` writes cal pixels/λ, rotation, y-centre and strip width into `config.calibration`, then saves the whole file (`core/calibration.py:226-251`).
  - The sensitivity curve is saved the same way (`core/calibration.py:253-288`).
  - So every save also persists the runtime display and camera state: Waveshare preset, `--window`, the camera's actual size.

### 4.2 Schema (dataclasses, `config.py:341-730`)

camera (1280×720, gain 10 [0–50], fps 30, monochrome, bit_depth 10, flip, opencv_source) · display (640 wide; graph 280 + preview 60 + message 60 = **400** tall; fonts; status columns) · measurement / color_science viewport · processing (SG 17/7, peak params, `pixel_rows_to_average=3` **unused**) · calibration (cal tables, rotation, y, width, `monotonicity_threshold_nm=0.5`; the comment above it says "0.1 nm", `config.py:457-459`, and the code fallback is 0.001, `core/calibration.py:419`) · sensitivity · export (relative `output`, `data/reference`, `min_wavelength=300`) · waterfall · hardware (GPIO 22, 3 kHz) · auto · extraction (method, plus a **duplicate** rotation/strip/y set).

### 4.3 CLI override bug (B1)

`Config.from_args` always assigns `display.fullscreen`, `waterfall.enabled`, `camera.monochrome` and `camera.bit_depth` (`config.py:611-621`). It also assigns `frame_width/height` whenever `width is not None` (`:616-618`). The argparse defaults are `--width 1280` and `--bit-depth 10` (`__main__.py:103-141`), so none of those values is ever None. As a result:
- `[camera] frame_width/height`, `bit_depth` and `monochrome` in the TOML are always overwritten;
- `[display] fullscreen` and `[waterfall] enabled` in the TOML are ignored unless the matching flag is passed;
- `--width` maps 1280→720 and 640→400 (`:618`). The OV9281 raw mode closest to 1280×720 is 1280×800 (mode-selection score `capture/picamera.py:156-181`, sensor modes listed in `config.py:345-346`) [INFERENCE: the sensor reports 1280×800 as the nearest mode]. So the "config differs from camera" warning would fire on every run (`__main__.py:339-344`), and calibration is loaded anyway (see §2.3 step 5).

### 4.4 `docs/CONFIGURATION_ARCHITECTURE.md` vs code

| Doc claim | Code |
|---|---|
| "On each frame, the orchestrator syncs extractor geometry from Calibration" (§1.4, doc line 44) | Happens **once** in `run()` (`spectrometer.py:710-712`), plus in calibration-mode handlers (`modes/calibration.py:498-501`). |
| Cited code `spectrometer.py:706-708` | Lines have moved to 710-712. |
| `Config.from_args` "CLI overrides" | Correct, but the doc omits that argparse defaults clobber file values (§4.3). |
| `DisplayRuntimeView` / `display.runtime` | Present (`config.py:541-566`, `display/renderer.py:313`). |
| Bootstrap composition root | Present (`bootstrap.py:41-58`). Camera, calibration and display are still built in `Spectrometer`, as the doc says. |

---

## 5. Dependencies

Python `>=3.11,<3.15` (`pyproject.toml:10`). 3.11 is the minimum because of stdlib `tomllib` (`config.py:10`). Ruff targets `py310` (`pyproject.toml:52`), which does not match.

| Package | Where (import sites) | Use |
|---|---|---|
| numpy | 75 files | Everything. |
| opencv-python (`cv2`) | 24 imports in 23 files. 444 `cv2.` attribute references: icons 106, renderer 71, capture/opencv 52, swatches 30, extraction 29, chromaticity 26, sliders 21, spectrum_transform 19 … | Windows, drawing, `imshow`/`waitKey`/mouse, `warpAffine`, `cvtColor`, `resize`, `VideoCapture`, `imencode`. Details in [opencv-usage.md](opencv-usage.md). |
| scipy | Module-level: `core/calibration.py:13` (interpolate), `processing/peak_detection.py:13-14` (signal), `processing/sensitivity_curve_fit.py:10`, `processing/calibration/hough_matching.py:12`, `processing/auto_calibrator.py:12` (optimize), `processing/calibration/cauchy_fit.py:10`. Lazy: `processing/extraction.py:307` (curve_fit, Gaussian method), `calibration/detect_peaks.py:43-44`. | Peak finding, PCHIP, least squares, SG. |
| colour-science | Module-level in `colorscience/{chromaticity:26, illumination_metrics:12, swatches:14, xyz:29}.py` and `data/reference_spectra.py:23` | CMFs, illuminants, CCT, CRI, Bradford CAT. `spectrometer.py:44` imports `modes.colorscience`, so colour-science is **loaded in every mode**. |
| matplotlib | Lazy only, `export/graph_export.py:15-25,188,319,448` (Agg) | SVG, EPS and PDF export. |
| tomli-w / tomllib | `config.py:9-10` | Config I/O. |
| tkinter (stdlib) | Lazy: `utils/dialog.py:10-55`, `modes/measurement.py:644`, `csv_viewer/spectrometer.py:37` | Label prompts, save and open dialogs, info box. |
| picamera2 | Lazy: `capture/picamera.py:96`; also `scripts/stream_camera.py:270` | Pi CSI capture. |
| rpi-libcamera | Not imported directly | Transitive requirement of picamera2 from PyPI (`pyproject.toml:18`). |
| gpiozero, lgpio | Lazy: `hardware/led.py:119,130,148,160` | Lamp PWM and latch. |

**Pi stack:**
- `Makefile:17-35`: apt installs `libcamera-dev`, meson, ninja; Poetry comes from its curl installer; the venv is created in-project. README:176-177 instead says "use system Python", which contradicts the Makefile.
- `setup-config` appends to `config.txt` (`Makefile:92-110`): `camera_auto_detect=0`, `display_auto_detect=0`, `vc4-kms-v3d`, `waveshare-35dpi`, `waveshare-touch-35dpi`, `dtoverlay=ov9281,arducam`, `gpio=22=op,dl` (lamp pin low at boot).
- The Waveshare overlays are downloaded from waveshare.com at setup time (`Makefile:6,68-90`).
- `setup-safe-shutdown.sh`: swap off (`:22-25`), `fsck.mode=skip noswap ro` added to the kernel cmdline (`:27-33,58-63`), tmpfs for logs and tmp (`:35-49`), root and boot mounted `ro` in fstab (`:65-76`), `rw`/`ro` shell aliases (`:78-88`).
- `setup-performance.sh`: performance CPU governor via a systemd oneshot unit (`:11-28`), `arm_freq=1200 over_voltage=4 gpu_mem=64` (`:30-41`), Bluetooth/avahi/cups disabled (`:43-50`). Its closing message says "Overclock: 1100 MHz" (`:55`), which does not match the 1200 it writes.
- Lamp: `gpio_led_supported()` returns True only on Linux **Pi Zero** models, detected from the device-tree string (`hardware/led.py:51-68`). GUI brightness uses persistent gpiozero `PWMLED` at 3 kHz (`hardware/led.py:205-224`). That is software PWM on GPIO 22 (`config.py:504-513` comment).

---

## 6. UI and controls

- **Windows** (`display/renderer.py:328-373`):
  - One OpenCV window, `WINDOW_NORMAL|WINDOW_GUI_NORMAL`, resized to `window_width × stack_height` at (0,0).
  - `--fullscreen` sets `WND_PROP_FULLSCREEN` on the same 640×400 canvas, so the toolkit scales it. No 800×480 layout exists, even though README:93 claims one.
  - `Config.standard_800()` just returns the defaults (`config.py:728-730`).
  - The waterfall uses a second window at x=`win_w+10`. In waterfall mode it is the only window (`renderer.py:347-357`).
- **Layouts**:
  - Waveshare preset is a **640×400** canvas: message 60 + preview 60 + graph 280 (`config.py:628-649`). On the 640×480 panel that leaves 80 px unused, or the image is stretched if fullscreen [INFERENCE: depends on toolkit scaling].
  - `--window WxH` computes bar heights and font scales by interpolating between the 640 and 1280 layouts (`config.py:674-718`).
- **Composition** (`renderer.py:714-1065`):
  - Graph: white canvas, graticule, zero line, reference, curve or fill, mode overlay, raw/sensitivity overlays, peaks, labels, cursor, markers (`:793-893`).
  - Control bar on **top** (`np.vstack((messages, …))`, `:946-1003`). README:100 says "bottom control bar".
  - Preview modes: window, spectrum, full, none (`:941-1003`). "full" rescales the whole raw frame every render (`:957-995`).
  - Autolevel overlay, then waterfall, then `imshow` (`:1005-1065`).
- **Control bar** (`gui/control_bar.py:30-58`): two rows inside `message_height`. At height 60 the `__post_init__` shrinks rows to **22 px** with 12 px spacing (`:46-57`). Icon buttons are square at row height (`:16-20`).
  - Touch target arithmetic [INFERENCE: assumes about 71 mm active width on the 3.5" 4:3 panel, i.e. 0.11 mm/px]: 22 px is about **2.4 mm**, against a usual ≥7 mm guideline.
- **Sliders**: gain, exposure and LED vertical `SliderPanel`; zoom X/Y sliders (`renderer.py:189-255`, `gui/sliders.py:41-646`).
- **Mouse/touch**: one `cv2.setMouseCallback` → `_handle_mouse` (`renderer.py:424-…`) routes clicks to the control bar, then sliders, then zoom, then graph (markers, pan, click-to-include-peak region).
  - It assumes pixel-perfect coordinates, with no scaling (`:425`).
  - No touch-specific code exists anywhere (grep "touch" finds only strings). Touch works only through OS pointer emulation [INFERENCE].
- **Keyboard**: `cv2.waitKey(1)` → `ControlBar.handle_key` matches `ButtonDefinition.shortcut` (`gui/control_bar.py:402-411`). The shortcuts that exist in code are `n` (norm), `s` (save), `v` (view), `h` (hold), `g`, `p`, `w`, `z` (`grep shortcut=` over `modes/*.py`). **There is no `q`** (the Quit button has no shortcut, `modes/measurement.py:453`), and no `m`, `c`, `e`, `E`, `[`, `]`. That contradicts:
  - the argparse epilog (`__main__.py:34-44`),
  - README:180-191,
  - `docs/ARCHITECTURE.md:366-373`.
  - `input/keyboard.py` (156 lines) is dead.
- **Dialogs**: every save opens a Tk `askstring` for a label unless metadata already holds a Note (`spectrometer.py:343-344,406-407`, `utils/dialog.py:4-21`). Each dialog creates a fresh `tk.Tk()`, and the dialog blocks the render loop. On a touch-only box without an on-screen keyboard, every save stops at a text field [INFERENCE about OSK availability].

---

## 7. Lineage (Les Wright → FoxIS)

- **History**: Les Wright committed 131 times, 2022-10-01 to 2024-08-19 (last `1642abe`). FoxIS committed 155 times, from `7c902fd` on 2026-03-08 to `845c232` on 2026-05-24. **dlartisan** committed 19 times, 2026-03-09 to 03-12 (`git log`).
- **Les Wright's files**:
  - `a843d37` uploaded the early PySpectrometer2 prototype (`src/current1.py`, `current2.py`, `specFunctions.py`, `graticule.py`, `polycalc.py`, a `Notes` file).
  - `5e28431` added only `media/csv.png`.
  - Just before the rewrite (`7c902fd^`) the tree held `src/PySpectrometer2-Picam2-v1.0.py` (465 lines), `PySpectrometer2-USB-v1.0.py` and `specFunctions.py`.

| Concept | Les Wright (git) | PySpectrometer3 now |
|---|---|---|
| Capture | `cv2.VideoCapture(0)` (`a843d37:src/current2.py:7`); Picamera2 RGB888 with fixed 33 ms frame (`7c902fd^:src/PySpectrometer2-Picam2-v1.0.py:64`) | Picamera2 raw R10 unpack to uint16 (`capture/picamera.py:149-150,259,285-418`), or OpenCV for any source. |
| Crop window | Fixed 80-row crop at frame centre (`…Picam2-v1.0.py:171`) | Rotated strip: `warpAffine`, `spectrum_y_center`, `perpendicular_width` (`processing/extraction.py:125-128,273-298`). |
| Row averaging | Mean of 3 rows (`…Picam2-v1.0.py:217-221`) | Weighted sum / median / max / Gaussian over the strip. `pixel_rows_to_average=3` survives in config but nothing uses it (`config.py:438`). |
| Calibration | 2nd/3rd-order `np.polyfit` from clicked points (`7c902fd^:src/specFunctions.py:291,309`) | Inverse-Cauchy (prism) fit with PCHIP/linear fallback (`core/calibration.py:390-444`), plus automatic SPD peak/dip matching (`processing/calibration/hough_matching.py`). `order = … 3` remains as a vestigial "accurate" flag (`core/calibration.py:372`). |
| Graticule | `generateGraticule` (`7c902fd^:src/specFunctions.py:401`) | `display/graticule.py` with viewport, zoom and label collision avoidance (`renderer.py:827-841`). |
| Waterfall | `np.insert` row at the top, wavelength-coloured (`…Picam2-v1.0.py:251-252`) | Same algorithm, same per-pixel Python loop (`display/waterfall.py:62-74`). |
| wavelength→RGB | `7c902fd^:src/specFunctions.py:32` (codedrome) | Same origin (`utils/color.py:18-25`). |
| SG / peaks | Hand-written `savitzky_golay` and `peakIndexes` | `SavitzkyGolayFilter` (off by default) and scipy `find_peaks`. |
| UI | Trackbars and keys; `--fullscreen` 800×480; `waitKey(1)` | Drawn button bar, sliders, icons, mouse; 640×400 canvas. |
| New in v3 | — | Dark/white references, avg/acc, sensitivity (CMOS and user CRR) correction, normalization, colour science (XYZ, Lab, CCT, CRI, swatches), Raman axis, AE/AG, CSV/PDF/SVG export, CSV viewer, LED control, MJPEG stream, TOML config. |

The `__main__.py` docstring still lists Les Wright's v2 feature set ("3rd order polynomial fit", "3 row pixel averaging", "800px wide graph", `__main__.py:5-18`). None of those describe the current code.

---

## 8. Performance on Pi Zero 2 W (4× A53 @ 1 GHz, 512 MB)

No per-frame benchmark exists. `experiments/_bench.py` and `benchmark_csvs.py` score calibration accuracy, and `time_peakdip.py` times the calibration matcher only. `setup-performance.sh` is the only performance work on the Pi side (§5).

### 8.1 Per-frame work, frame of 1280×800 (1.02 Mpx) [INFERENCE on the resolution, see §4.3]

| Stage | Code | Full-frame passes / allocations |
|---|---|---|
| Raw unpack | `capture/picamera.py:355-418` | uint16 `high_bits`, `low_bits` (zeros + 4 masked writes), shift/OR, reshape. About 4 arrays of 2 MB. |
| Scale to 0..65535 | `capture/base.py:11-19` | `astype(float32)` (4 MB), multiply, `rint`, `clip`, `astype(uint16)`. About 5 passes. Pure overhead, because a 10-bit value only needs `<<6`. |
| Unused ISP stream | `capture/picamera.py:187-193` | The raw configuration also requests `main` YUV420 at full size, which the app never reads [INFERENCE: wastes ISP time and CMA memory]. |
| Rotation | `processing/spectrum_transform.py:190-201` | Full-frame `warpAffine` whenever \|θ\| ≥ 0.01°. |
| To float | `processing/extraction.py:208-229` | Full frame `astype(float32)` (4 MB). Only the strip (about 20 rows) plus 2×8 black rows plus the preview crop are actually needed. |
| Max | `processing/extraction.py:181` | `gray.max()` over the full frame. |
| Strip extraction | `processing/extraction.py:273-298` | Per-column percentile on 20×1280 floats. Cheap. |
| Gaussian method | `processing/extraction.py:300-363` | `curve_fit` **per column** (1,280 fits per frame). Not viable on the Zero. |
| Capture thread | `spectrometer.py:168-177` | Runs unpack and scale for **every** frame, including frames dropped from the queue. With AE on, frames are captured on two threads. |

Estimate [INFERENCE]: about 12 full-frame memory passes, roughly 30–40 MB of traffic per frame. On LPDDR2-class bandwidth that is about 20–60 ms per frame for capture plus extraction. Allocation churn is around 30 MB per frame.

### 8.2 Render work (every loop iteration, §3.1)

- `render_bar` in "spectrum" preview mode and `_draw_fill` with Brs on: Python loop over 640 screen columns, calling `wavelength_to_rgb` plus `cv2.line` per column (`display/spectrum.py:105-111,139-147`).
- `WaterfallDisplay.update`: Python loop over **data_len=1280** points, calling `wavelength_to_rgb`, `apply_luminosity` and `rgb_to_bgr` each, plus `np.insert` of the whole buffer (`display/waterfall.py:62-74`). It runs on every render, not per frame.
- Colour science: XYZ, CCT and `colour` CRI every iteration (`modes/colorscience.py:352-370`).
- Constant work: graticule, labels, icons (76 `cv2` primitive types), and `np.vstack` of the 640×400×3 canvas.
- Estimate [INFERENCE]: the per-column Python loops cost roughly 10–30 ms each per iteration on an A53. Since there is no frame gating, one core stays near 100% busy even when the image is static.

### 8.3 Imports and memory

- Startup imports cv2, numpy, scipy (signal, interpolate, optimize) and colour-science for every mode (§5). matplotlib is lazy, which is good.
- [INFERENCE] colour-science is the slowest import. Expect several seconds to tens of seconds on a Zero 2 W, and tens of MB of RSS.
- Swap is disabled (`scripts/setup-safe-shutdown.sh:22-25`). The 512 MB budget is shared with the desktop session that cv2 highgui and Tk require, plus picamera2 buffers.

---

## 9. Error handling

- **Camera**:
  - `camera.start()` failures are uncaught in `__main__` (`__main__.py:335`, outside the try at `:349`), so the user gets a traceback.
  - If Picamera2 is missing, `ImportError` is raised with a pip hint (`capture/picamera.py:95-101`).
  - Mid-run capture errors are swallowed in the thread, which then busy-loops (`spectrometer.py:178-180`). The UI keeps showing the last frame with no indication.
  - When AE is on, a capture error in the main thread propagates and ends the app (`spectrometer.py:735`).
- **Config**: a missing file means defaults. A malformed file crashes at start (§4.1). A failed save prints and returns False (`config.py:173-179`).
- **Calibration missing**: shows a Tk info box, or a printed message if Tk fails (`utils/dialog.py:24-40`). The app keeps running with the default 3-point map.
- **Sensitivity data path**: `_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"` resolves to `src/data`, **which does not exist** (`processing/sensitivity_correction.py:12`). Loading only succeeds through the `Path.cwd()/"data"` fallback (`:35-45`). Started from any other directory (systemd, desktop launcher), the CMOS curve is missing and only a print reports it (`:46-50`). `export.reference_dirs` are also relative to cwd (`config.py:484-486`). The `data/` directory sits outside the Poetry package (`pyproject.toml:7`), so a wheel install would not include it.
- **Broad handlers**: 35 `except Exception`/tuple handlers (AST scan):
  - **9 silent** `pass`/`continue`: `capture/picamera.py:216`, `hardware/led.py:38,151,169,188,193,215`, `processing/auto_calibrator.py:143`, `spectrometer.py:792`.
  - **14 return a default with no message**: `spectrometer.py:178,308`, `core/reference_spectrum.py:108,159,199,264,302`, `data/reference_spectra.py:265,381`, `colorscience/swatches.py:87`, `hardware/led.py:178`, `utils/dialog.py:20,74`, `csv_viewer/spectrometer.py:265`.
  - **12 print** a message.
- **Logging**: no module in `src/` uses `logging` (grep). There are 263 `print(` calls, including unconditional `[DEBUG]` output (`core/calibration.py:154`). Only `scripts/stream_camera.py` uses a logger.
- **Lamp at exit**: `run()`'s `finally` does not call `apply_board_lamp(False)` (`spectrometer.py:788-795`). The module's own docstring warns that closing a `PWMLED` can leave the pad at the average duty (`hardware/led.py:1-6`).

---

## 10. Tests

| File | Covers | Notes |
|---|---|---|
| `test_auto_exposure_simulation.py` (5) | AE/AG convergence on a simulated sensor | Real algorithm test. |
| `test_calibration.py` (8) | Hg/FL12 synthetic and real-CSV calibration, monotonicity | Integration level. Uses `data/`. |
| `test_cli_camera_arg.py` (5) | `_camera_arg` parsing | Misses `--window` (bug B10). |
| `test_config_load.py` (11) | Path resolution, `!name`, argv parsing, window geometry | No `from_args`, no save/load round trip. |
| `test_csv_loader.py` (19) | CSV type detection and parsing | Good. |
| `test_display_chromatic_adaptation.py` (2) | Bradford CAT sRGB | |
| `test_export_wavelength_trim.py` (3) | `min_wavelength` trimming | Does not test CSV content and format. |
| `test_extraction_frame_black.py` (6) | Black-strip bias | `cv2` is mocked, so any rotation path is hollow. |
| `test_extractor_params.py` (4) | Config → extractor mapping | |
| `test_graph_scale.py` (5) | Scaling utilities | |
| `test_hardware_led.py` (14) | Pin/frequency config, duty parsing, Pi Zero detection | No GPIO. |
| `test_illumination_xyz.py` (2) | Illumination XYZ | |
| `test_opencv.py` (11) | Source parsing, scaling, setters | Runs against a **`MagicMock` cv2** (`src/conftest.py:7`), so capture behaviour is not tested. |
| `test_peak_detection.py` (4) | Snapping, sharp Hg peaks | |
| `test_sensitivity_correction_e2e.py` (1), `test_sensitivity_curve_fit.py` (1) | CRR fit | |
| `test_viewport_wavelength_span.py` (2) | Viewport mapping | |

**Gaps**:
- `spectrometer.py` loop and threading.
- `capture/picamera.py` (`_unpack_raw10`, `_process_raw_frame`).
- `Config.from_args` and `save_config` round trip.
- Renderer, control bar, sliders.
- Every mode's state machine (measurement, colorscience, raman, waterfall).
- `normalization.py`, `filters.py`, `reference_correction.py`, `raman.py`.
- CSV exporter output format; the PDF/SVG exporters.

**Docs vs reality**:
- `docs/TESTING_STRATEGY.md`:
  - Prescribes `make test`, `make lint` (flake8) and `make typecheck` (doc lines 138-159). The Makefile has none of these (`Makefile:10-11`). Linting is ruff (`cli.py:203-205`).
  - Names files like `test_extraction.py` and `test_raman.py` (doc line 180). They do not exist.
  - Sets coverage targets (doc lines 166-174), but no coverage tooling is in `pyproject.toml` dev dependencies (`pyproject.toml:23-25`).
  - There is no CI directory.
- `docs/CODE_QUALITY_REPORT.md` (2026-03-10):
  - Calls `spectrometer.py` a "~306 lines" thin orchestrator (doc line 66). It is now 811 lines, with export logic inlined.
  - Says `CalibrationFileIO` was "extracted" (doc line 69). It exists (`core/calibration_io.py:19`) but has **no callers**.
  - Its 2.10 (`calibrate_from_peaks`, `modes/calibration.py:697`) and 2.12 (`calculate_auto_gain_adjustment`, `modes/base.py:477-504`) are still dead.
- `docs/ARCHITECTURE.md:342` describes angle detection as Canny plus probabilistic Hough. The code uses Sobel gradients and contour/ellipse visualisation (`processing/spectrum_transform.py:143-147`, `processing/extraction.py:391-516`). There is no `Canny`/`HoughLines` in `src/` (grep).

---

## Improvement candidates

| # | candidate | evidence (path:line) | value (H/M/L) | effort (S/M/L) | notes |
|---|---|---|---|---|---|
| 1 | **Bug (High)**: argparse defaults clobber TOML camera/display/waterfall settings, and the next `save_config` persists the clobbered values into the file. Use `None` defaults and assign only when explicitly given. | `config.py:186-188,611-621`, `__main__.py:103-141` | H | S | Silently ignores `frame_width`, `bit_depth`, `monochrome`, `fullscreen` and `waterfall.enabled` from config. |
| 2 | **Bug (High)**: `load_calibration` is never used. A size mismatch prints "uncalibrated" but applies the old calibration anyway. | `__main__.py:336-355`, `spectrometer.py:67,709` | M | S | Harmful only for width changes. The likely OV9281 case (1280×720 forced vs a 1280×800 raw mode) is a height-only change, so the x → λ mapping stays valid there [INFERENCE: sensor mode unconfirmed]. |
| 3 | **Bug (Med)**: render, `update_display` and waterfall update run every loop iteration, not per frame. The waterfall duplicates rows. | `spectrometer.py:770-782`, `display/renderer.py:1023-1024`, `display/waterfall.py:48-74` | H | S | Gate on new frame or dirty flag. Also stops the 100% CPU spin. |
| 4 | **Exposure is never applied at start**: only `AnalogueGain` is set. | `capture/picamera.py:136-137` (exposure stored at `:27`, sent only from the setter `:63-66`) | H | S | [INFERENCE] libcamera AEC keeps controlling shutter until `ExposureTime` is set. That would break ND-filter and lens comparisons. Check with CaptureAnalyst's doc. |
| 5 | Process only the strip and preview rows. Drop the full-frame float32 scale and cast, and use `<<6` or no scale for 10-bit. | `capture/base.py:11-19`, `processing/extraction.py:171-181,208-229` | H | M | Biggest per-frame saving on a Zero 2 W. Rotation can be done by sampling the strip only. |
| 6 | Capture thread swallows exceptions and busy-loops; no UI signal. | `spectrometer.py:168-180` | M | S | Add backoff, a counter and a status message. |
| 7 | Two threads call `camera.capture()` when AE/AG is on. | `spectrometer.py:733-735` vs `:168-177` | M | M | Use one producer that tags frames with exposure/gain metadata. |
| 8 | **Risk (Med)**: non-atomic config save (truncate then write) on an SD card. A malformed TOML then crashes startup. | `config.py:174`, `config.py:95-96` | M | S | Write a temp file, fsync, rename. Catch `TOMLDecodeError`. |
| 9 | **Bug (Med)**: `--csv` viewer saves calibration and sensitivity into the **main** config together with the viewer display preset. | `__main__.py:252-254`, `csv_viewer/spectrometer.py:88-92,182-185`, `csv_viewer/mode.py:613`, `config.py:168` | M | S | Pass `csv_viewer_config_path()` as `cli.view_csv` does. |
| 10 | **Bug (Low)**: `_camera_arg` does not skip `--window`. `_run` drops every argv token equal to the camera string (e.g. `--gain 1` with camera `1`). | `cli.py:84-95,121` | L | S | |
| 11 | **Bug (Low)**: `viewer --config X` treats `X` as the CSV path. | `cli.py:349-350` | L | S | |
| 12 | **Bug (Med)**: sensitivity data dir resolves to `src/data`; works only when cwd is the repo root. `data/` is not packaged. | `processing/sensitivity_correction.py:12,35-45`, `pyproject.toml:7` | M | S | Use `parents[3]` or package the data. |
| 13 | Lamp not switched off on exit; `PWMLED.close` can leave average duty. | `spectrometer.py:788-795`, `hardware/led.py:1-6` | M | S | Call `apply_board_lamp(False)` and latch low in `finally`. |
| 14 | `camera.stop()` runs before the capture thread is joined. | `spectrometer.py:789-791` | L | S | Set `running=False`, join, then stop. |
| 15 | Per-column Python loops; replace with a precomputed λ→BGR LUT and vectorised drawing. | `display/waterfall.py:62-74`, `display/spectrum.py:105-111,139-147` | M | S | |
| 16 | Raw configuration also allocates a full-size YUV420 main stream. | `capture/picamera.py:187-193` | M | S | [INFERENCE] wasted ISP time and CMA. Use a smaller main stream or none, if picamera2 allows. |
| 17 | Eager import of all modes pulls colour-science and scipy into every start. | `spectrometer.py:43-48`, `data/reference_spectra.py:23` | M | S | Import modes lazily inside the `match`. |
| 18 | Gaussian extraction runs `curve_fit` per column. | `processing/extraction.py:300-363` | L | S | Hide on the Pi, or vectorise moments. |
| 19 | Tk label dialog on every save; it blocks the loop and needs a keyboard. | `spectrometer.py:343-344`, `utils/dialog.py:4-21` | M | S | Auto-name and edit later. Touch-first use. |
| 20 | Touch targets of 22 px (about 2.4 mm) at the Waveshare layout. | `gui/control_bar.py:30-57`, `config.py:628-649` | M | M | [INFERENCE] physical size. Larger buttons or paging for the Go UI. |
| 21 | Waveshare preset is 640×400 on a 640×480 panel; fullscreen just stretches. No 800×480 layout despite README. | `config.py:628-649`, `display/renderer.py:359-365`, `README.md:93` | M | S | |
| 22 | Dead code: `input/keyboard.py`, `core/calibration_io.py`, `calibrate_from_peaks`, `calculate_auto_gain_adjustment`, `_export_colorscience_vector`, `Config.standard_800/waveshare_35/apply_desktop_preset`, `pixel_rows_to_average`. | `input/__init__.py:3`, `core/calibration_io.py:19`, `modes/calibration.py:697`, `modes/base.py:477`, `spectrometer.py:531`, `config.py:661,721,728,438` | L | S | Each has zero callers (grep). |
| 23 | Duplicate geometry: `calibration.*` vs `extraction.*` rotation/y/width. | `config.py:442-459,526-538`, `spectrometer.py:710-712` | L | S | Keep one source of truth. |
| 24 | Stale docs and help: shortcut tables (`q`, `m`, `c`, `e`, `E`), the "0–1023 pipeline" claim, "bottom" control bar, Les Wright's feature docstring, Canny/Hough, the "each frame" sync, ~306 lines, `make test`. | `__main__.py:5-18,34-44`, `README.md:86,100,180-191`, `docs/ARCHITECTURE.md:342,366-373`, `docs/CONFIGURATION_ARCHITECTURE.md:44`, `docs/CODE_QUALITY_REPORT.md:66`, `docs/TESTING_STRATEGY.md:138-159` | M | S | |
| 25 | Global `cv2` MagicMock in conftest hides OpenCV regressions. | `src/conftest.py:1-7` | M | S | Use `importorskip` per test instead. |
| 26 | Missing tests: main loop, raw10 unpack, `from_args`, config round trip, modes, exporter format. | §10 | M | M | Raw10 unpack and `from_args` are cheap, high-value additions. |
| 27 | No `logging`; 263 prints including `[DEBUG]`. | grep; `core/calibration.py:154` | L | M | |
| 28 | `--bit-depth 8` silently becomes 10 on Picamera2. | `__main__.py:134-141`, `capture/picamera.py:30-31` | L | S | |
| 29 | MJPEG stream path is 8-bit JPEG, which loses the 10-bit data for the Mac rig. | `scripts/stream_camera.py:232` | M | M | Stream raw uint16 strips instead. Relevant to the "rig from a Mac" plan. |
| 30 | Housekeeping: two lock files; ruff py310 vs python ≥3.11; `experiments/` gitignored but tracked; 19 MB unused `raman/`; `setup-performance.sh` says 1100 MHz but writes 1200; `setup-partitions-migrate` missing from `.PHONY`. | `pyproject.toml:10,52`, `.gitignore`, `scripts/setup-performance.sh:36,55`, `Makefile:10-11,49` | L | S | |
| 31 | 3 kHz software PWM via gpiozero on GPIO 22. | `config.py:504-513`, `hardware/led.py:217-222` | L | M | [INFERENCE] CPU load and jitter. Hardware PWM on GPIO 18/19 is the alternative. |

## Open questions for the owner

1. Pi OS release (Bookworm or Trixie), 32- or 64-bit, and which Python is used on the Zero 2 W. Is a desktop session (labwc/Wayland or X11) running? Both cv2 highgui and the Tk dialogs need one.
2. What does `sensor_modes` print for your OV9281 module (Arducam variant, per `dtoverlay=ov9281,arducam`)? Is 1280×800 R10 selected? This determines whether bug #2 fires on every run.
3. Observed frame rate and CPU load on the Zero 2 W today, and which preview mode you normally use. Is the overclock (`arm_freq=1200`, `over_voltage=4`) actually applied and stable?
4. Should the Waveshare layout use the full 640×480 (the code uses 640×400)? Which display orientation do you use, and is an on-screen keyboard available?
5. Is `dlartisan` (19 commits, 2026-03-09..12) you?
6. What drives GPIO 22 (LED driver, current, LED type)? Is hardware PWM acceptable?
7. Mac rig: which camera (UVC webcam or industrial camera), what bit depth, and local capture or a stream from the Pi?
8. For the Go port: is switching modes at runtime required, or is one mode per process acceptable?
