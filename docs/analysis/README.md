# PySpectrometer3 analysis (SPEC-1)

Static analysis of this repo at `845c232` (2026-05-24) and of the earlier gocv-based Go attempt in `EasyRobot/cmd/spectrometer`. Nothing was built, installed or run; no hardware was used. Every code claim cites `path:line`; `[INFERENCE]` marks claims not read directly in code.

Source of the repo URL: the owner's post `itohio.github.io/blog/content/colorimetry/mini-spectrometer-grating/index.md:103` ("lives at github.com/foxis/PySpectrometer3 … should be itohio").

| Doc | Covers |
|-----|--------|
| [architecture.md](architecture.md) | inventory, entry points, runtime loop, config, dependencies, UI, lineage, Pi Zero 2 W performance, error handling, tests |
| [calibration.md](calibration.md) | wavelength calibration, spectral sensitivity (CRR), dark/white references, correctness review |
| [capture-and-modes.md](capture-and-modes.md) | camera backends, frame → spectrum extraction, pipeline order, trace modes, export, controls |
| [opencv-usage.md](opencv-usage.md) | every `cv2` call and other heavy deps → pure-Go replacement; recommended Go port shape |
| [prior-art-easyrobot.md](prior-art-easyrobot.md) | the earlier Go/gocv attempt: what exists, what to keep/adapt/drop |
| [use-cases.md](use-cases.md) | owner use cases (reflected/absorbed colour, lens, ND filter): support today, gaps, measurement method |
| [optics.md](optics.md) | TOSLINK vs glass fibre; what changes in the box and in calibration |
| [improvements.md](improvements.md) | consolidated improvement list, ranked by value/effort |
