# PySpectrometer3 — improvement tickets

Ticket set from SPEC-1's [ranked improvements](../analysis/improvements.md) (48 items), ideation's [SPEC-2 note](../research/2026-11-10-improvements-ideation.md) (decisions 1–10) and ux's [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) (A1–A14, G1–G10). Written by product (task SPEC-4-product, objective O-008). Each ticket file is authoritative; this index mirrors its metadata. IDs are stable and never reused.

Owner's words (O-008, verbatim): "calibration needs to be looked at. capturing traces and various modes need to be looked at. usecases I want to try: measure colors(reflected, absorbed), measure how lens affects light spectrum, measure nd filter attenuation and slight coloration."

## Status board

| Status | Count | Meaning |
|---|---|---|
| in_progress | 7 | Tier 1 measurement bugs, being fixed by the spectrometer peer under SPEC-5 (host-tested; rig checks in the owner's evening session) |
| blocked | 27 | waiting on a dependency, the owner's answers (owner-pending items 8–15), the owner's go for the Go port, or purchases |
| backlog | 6 | no blocker; not scheduled yet |
| ready | 0 | none: Leader schedules |
| done | 0 | none yet |

## Conventions

- Metadata as bold labels; statuses `backlog`, `ready`, `in_progress`, `blocked`, `done`. The Dependencies field lists ticket ids only; owner answers and purchases go under Blockers.
- **Milestones:** `T1` Tier 1 bugs, `T2` use-case features, calibration, capture and the box's UI (Python app), `T3` Go port, `T4` housekeeping, `HW` hardware and optics, `Later`.
- **Releases:** `Python app` (the rig runs it today), `Go port` (no build until the owner says so), `Hardware` (owner's purchases and printing), `Later`.
- **Owner answers pending:** [owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) items 8–15 (grating and slit, camera module, Pi OS, fibre, Mac rig, ND/lens/colour targets and CR30, Go port choices). Tickets that wait on them are `blocked` and name the items.
- Evidence goes to `~/projects-mb/_docs/evidence/pyspectrometer/`, never into this repo.

## Tickets

| ID | Title | Priority | Milestone | Dependencies | Status | Sources |
|---|---|---|---|---|---|---|
| [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md) | Ratios computed without sensitivity correction, normalisation or clipping | P0 | T1 | — | in_progress | improvements #1, #2, #14; ideation §1.1; UX-19 A6 |
| [SPM-002](SPM-002-references-units-snapshots-and-averaging.md) | References in one unit, with exposure/gain/lamp snapshots, and an Avg that resets | P0 | T1 | — | in_progress | improvements #8, #12, #13; ideation §1.1 steps 3–4; UX-19 A4 |
| [SPM-003](SPM-003-measurement-csv-raw-and-ratio-columns.md) | Measurement CSV saves raw counts plus explicit T and A columns | P0 | T1 | — | in_progress | improvements #7; ideation §4 export |
| [SPM-004](SPM-004-auto-calibration-measured-centroids.md) | Auto-calibration fits the measured peak positions; the monotonicity guard works | P0 | T1 | — | in_progress | improvements #3, #9; ideation §2.3, §2.4 |
| [SPM-005](SPM-005-camera-backends-apply-exposure-gain.md) | Camera backends apply and record the exposure and gain they report | P0 | T1 | — | in_progress | improvements #4, #15; ideation §1.1 step 1 |
| [SPM-006](SPM-006-calibration-geometry-and-cli-defaults.md) | A calibration for another geometry is refused; CLI defaults no longer overwrite TOML | P1 | T1 | — | in_progress | improvements #10, #11; ideation §2.5 |
| [SPM-007](SPM-007-overlay-crash-and-sensor-curve-path.md) | The raw-overlay button no longer crashes; the sensor curve loads from any cwd | P1 | T1 | — | in_progress | improvements #5, #6 |
| [SPM-010](SPM-010-finite-n-capture-and-uncertainty.md) | Finite-N capture with per-wavelength mean, SD, SE and OD uncertainty | P1 | T2 | [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md), [SPM-002](SPM-002-references-units-snapshots-and-averaging.md) | blocked | improvements #16, #17; ideation §1.2, §4 Average |
| [SPM-011](SPM-011-colorimetry-and-lens-readout.md) | Colorimetry with selectable illuminant and observer, ΔE00, and the lens readout | P1 | T2 | [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md) | blocked | improvements #22, #24; ideation §5.1, §5.2; UX-19 Colour row |
| [SPM-012](SPM-012-nd-bracketing-linearity-stray-light.md) | ND work: exposure-bracketed OD, linearity profile, stray-light floor, and the bracketed-capture screen | P1 | T2 | [SPM-005](SPM-005-camera-backends-apply-exposure-gain.md), [SPM-010](SPM-010-finite-n-capture-and-uncertainty.md), [SPM-030](SPM-030-saturation-indicator-and-peak-ae.md) | blocked | improvements #23; ideation §3, §5.3; UX-19 G3 |
| [SPM-013](SPM-013-guided-procedures-as-screens.md) | Guided procedures as screens: colour, lens and ND, with pass checks | P1 | T2 | [SPM-010](SPM-010-finite-n-capture-and-uncertainty.md), [SPM-011](SPM-011-colorimetry-and-lens-readout.md), [SPM-012](SPM-012-nd-bracketing-linearity-stray-light.md), [SPM-032](SPM-032-traces-and-trace-list.md) | blocked | ideation §5; UX-19 G2; use-cases.md §4 |
| [SPM-014](SPM-014-cr30-paired-colour-reading.md) | CR30 reading paired with the spectral one on the same patch | P2 | T3 | [SPM-011](SPM-011-colorimetry-and-lens-readout.md), [SPM-064](SPM-064-go-easyrobot-reuse.md) | blocked | UX-19 G7; ideation §5.1 step 7, decision 5; improvements #35 |
| [SPM-020](SPM-020-calibration-report-gate-drift-staleness.md) | Calibration report, pass gate, drift check, resolution check, and staleness shown in every mode | P1 | T2 | [SPM-004](SPM-004-auto-calibration-measured-centroids.md), [SPM-006](SPM-006-calibration-geometry-and-cli-defaults.md) | blocked | improvements #20, #29; ideation §2.4, §2.5; UX-19 A7, G4 |
| [SPM-021](SPM-021-one-fit-implementation-model-by-optics.md) | One calibration fit implementation; the model chosen by the optics | P1 | T2 | [SPM-004](SPM-004-auto-calibration-measured-centroids.md) | blocked | improvements #21; ideation §2.1, decision 2 |
| [SPM-022](SPM-022-subpixel-peaks-geometry-input-hygiene.md) | Sub-pixel peaks, geometry-tagged calibration storage, and clean calibration inputs | P2 | T2 | [SPM-004](SPM-004-auto-calibration-measured-centroids.md), [SPM-006](SPM-006-calibration-geometry-and-cli-defaults.md) | blocked | improvements #25, #26, #27; ideation §2.2, §2.3, §2.5 |
| [SPM-023](SPM-023-spectral-response-from-halogen.md) | Spectral response K(λ) from a DC halogen lamp, used only for emissive spectra | P2 | T2 | [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md), [SPM-022](SPM-022-subpixel-peaks-geometry-input-hygiene.md) | blocked | ideation §1.1 emissive mode, §3, decision 3; improvements #27 (CRR part) |
| [SPM-030](SPM-030-saturation-indicator-and-peak-ae.md) | Saturation indicator, peak-pixel auto-exposure, and captures gated on saturation | P1 | T2 | [SPM-005](SPM-005-camera-backends-apply-exposure-gain.md) | blocked | improvements #18; ideation §3; UX-19 A5 |
| [SPM-031](SPM-031-reproducibility-metadata-and-export.md) | Reproducibility metadata; CSV with a metadata header plus a JSON sidecar | P1 | T2 | [SPM-003](SPM-003-measurement-csv-raw-and-ratio-columns.md) | blocked | improvements #19, #41; ideation §4 export |
| [SPM-032](SPM-032-traces-and-trace-list.md) | Traces as named, immutable objects, and a trace list to browse, compare and delete them | P1 | T2 | [SPM-031](SPM-031-reproducibility-metadata-and-export.md) | blocked | ideation §4 traces, decision 4; UX-19 A10, G6, G9; improvements #40 |
| [SPM-033](SPM-033-capture-modes.md) | Capture modes: single, average, accumulate, peak hold, time series and triggered | P2 | T2 | [SPM-010](SPM-010-finite-n-capture-and-uncertainty.md), [SPM-031](SPM-031-reproducibility-metadata-and-export.md) | blocked | ideation §4 modes; improvements #19 (waterfall timestamps), #36, #40 (Freeze) |
| [SPM-034](SPM-034-lamp-control.md) | Lamp at DC or ≥ 20 kHz PWM, logged with references, off on exit, controllable in calibration mode | P1 | T2 | — | blocked | improvements #28; ideation §1.1 step 1; UX-19 A3, A14 |
| [SPM-040](SPM-040-mode-switch-in-app.md) | Switch modes inside the app, keeping references, calibration and traces | P1 | T2 | — | backlog | UX-19 A1, G1 |
| [SPM-041](SPM-041-message-line-and-status-strip.md) | Message line and status strip: results on screen, references and their staleness visible | P1 | T2 | [SPM-002](SPM-002-references-units-snapshots-and-averaging.md) | blocked | UX-19 A2, A4, A6, A12, A13 |
| [SPM-042](SPM-042-touch-first-controls.md) | Touch-first controls: larger labelled targets, no Tk dialogs, keyboard wired or removed | P2 | T2 | [SPM-031](SPM-031-reproducibility-metadata-and-export.md) | blocked | UX-19 A8, A9, A11; improvements #33 (Python part), #37 |
| [SPM-043](SPM-043-rig-profiles-in-app.md) | Rig profiles in the app: show the active one, switch with its calibration and response | P2 | T2 | [SPM-020](SPM-020-calibration-report-gate-drift-staleness.md), [SPM-031](SPM-031-reproducibility-metadata-and-export.md) | blocked | improvements #47; UX-19 G5; ideation §2.5 |
| [SPM-044](SPM-044-files-off-box-and-safe-shutdown.md) | Get files off the box, and shut it down safely from the UI | P3 | T2 | — | backlog | UX-19 G8, G10 |
| [SPM-050](SPM-050-config-robustness.md) | Config saved atomically, malformed TOML handled, and the CSV viewer kept out of the main config | P2 | T4 | — | backlog | improvements #38, #39 |
| [SPM-051](SPM-051-test-suite.md) | Tests that catch OpenCV regressions and cover the loop, raw10 unpack, from_args and the modes | P2 | T4 | — | backlog | improvements #42 |
| [SPM-052](SPM-052-docs-logging-housekeeping.md) | Stale docs, logging instead of prints, and repo housekeeping | P3 | T4 | — | backlog | improvements #43, #44 |
| [SPM-060](SPM-060-go-port-epic.md) | Epic: pure-Go port as one arm64 binary, in its own module | P1 | T3 | [SPM-065](SPM-065-golden-frames-and-parity-tests.md) | blocked | improvements #30; ideation §6, decisions 6–8; O-008 |
| [SPM-061](SPM-061-go-v4l2-raw-capture.md) | Pure-Go V4L2 raw capture with exposure and gain controls, gated by spikes S1–S3 | P1 | T3 | [SPM-060](SPM-060-go-port-epic.md) | blocked | improvements #31; ideation §6 Camera |
| [SPM-062](SPM-062-go-strip-extraction-single-producer.md) | Strip-only extraction in native counts, and one producer tagging frames with their exposure and gain | P2 | T3 | [SPM-061](SPM-061-go-v4l2-raw-capture.md) | blocked | improvements #32, #36; ideation §1.1 step 2, §6 Concurrency |
| [SPM-063](SPM-063-go-ui-surfaces.md) | UI surfaces: web UI first, a minimum framebuffer screen if wanted, and a CLI | P1 | T3 | [SPM-060](SPM-060-go-port-epic.md) | blocked | improvements #33; ideation §6 UI, decision 7; UX-19 §3 |
| [SPM-064](SPM-064-go-easyrobot-reuse.md) | Reuse from EasyRobot: CR30 driver, marshallers, config and proto; port extraction, calibration and peaks | P2 | T3 | [SPM-060](SPM-060-go-port-epic.md) | blocked | improvements #35; ideation §6 Module location, Reuse; prior-art-easyrobot.md §10 |
| [SPM-065](SPM-065-golden-frames-and-parity-tests.md) | Golden raw frames from the rig, expected outputs from the fixed Python app, parity tests | P1 | T3 | [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md), [SPM-002](SPM-002-references-units-snapshots-and-averaging.md), [SPM-003](SPM-003-measurement-csv-raw-and-ratio-columns.md), [SPM-004](SPM-004-auto-calibration-measured-centroids.md), [SPM-005](SPM-005-camera-backends-apply-exposure-gain.md), [SPM-006](SPM-006-calibration-geometry-and-cli-defaults.md), [SPM-007](SPM-007-overlay-crash-and-sensor-curve-path.md) | blocked | ideation §6 Tests |
| [SPM-066](SPM-066-go-mac-rig-link.md) | Mac rig link: raw frames or spectra over TCP with a control channel | P3 | T3 | [SPM-060](SPM-060-go-port-epic.md), [SPM-062](SPM-062-go-strip-extraction-single-producer.md) | blocked | improvements #34; ideation §6 Mac rig |
| [SPM-080](SPM-080-silica-fibre-sma905-coupler.md) | Silica fibre with SMA905 bulkheads, and an illumination coupler for NA ≤ 0.22 | P2 | HW | — | blocked | improvements #45, #46; ideation §7 box changes 1–2, decision 9 |
| [SPM-081](SPM-081-box-baffles-holder-filter-slot.md) | Box changes: baffles and aperture stop, camera holder at 20–22°, filter slot with an order-sorting long-pass | P2 | HW | — | blocked | improvements #46; ideation §7 grating, box changes 3–5, 7 |
| [SPM-082](SPM-082-calibration-sources-bench.md) | Calibration sources on the bench: neon lamp, DC halogen, optional 532 nm laser, long-pass filter | P2 | HW | — | blocked | ideation §2.2, §3, decision 10 |
| [SPM-083](SPM-083-reference-channel.md) | Reference channel: bifurcated fibre to a second ROI for lamp drift | P3 | Later | — | backlog | improvements #48; ideation §7 box change 6 |

## Roadmap

1. **Now, Tier 1 (SPEC-5, in progress):** SPM-001…SPM-007 make the numbers trustworthy: the ratio chain, references, CSV, auto-calibration, camera exposure/gain, geometry and CLI defaults, the overlay crash. The owner checks SPM-005 and one ND filter on the rig in the evening.
2. **Next, the owner's use cases on the Python app:** SPM-010 (finite N, uncertainty), SPM-030 (saturation), SPM-031 (metadata and export), SPM-020 (calibration report and staleness), SPM-011 (colour and lens readout), SPM-034 (lamp), then SPM-032 (traces), SPM-012 (ND bracketing) and SPM-013 (procedures). UI work that unblocks the touch-only box runs alongside: SPM-040 (mode switch), SPM-041 (message line and status strip).
3. **Then calibration depth and the rest:** SPM-021, SPM-022, SPM-023, SPM-033, SPM-042, SPM-043, SPM-044 and the housekeeping SPM-050…SPM-052.
4. **Go port, after the owner's go:** SPM-065 golden frames from the fixed Python app first, then SPM-060 with SPM-061 (V4L2 spikes), SPM-062, SPM-063 (web UI first), SPM-064 (EasyRobot reuse), SPM-014 (CR30 pairing) and SPM-066 (Mac rig, later).
5. **Hardware, the owner's call:** SPM-082 (calibration sources) early, since SPM-012, SPM-022, SPM-023 and SPM-065 use them; SPM-080 and SPM-081 when the fibre and box are redesigned; SPM-083 later.

## By area

- **Tier 1: measurement-breaking bugs (Python, in progress under SPEC-5):** SPM-001, SPM-002, SPM-003, SPM-004, SPM-005, SPM-006, SPM-007
- **Use-case features:** SPM-010, SPM-011, SPM-012, SPM-013, SPM-014
- **Calibration:** SPM-020, SPM-021, SPM-022, SPM-023
- **Capture, modes and data:** SPM-030, SPM-031, SPM-032, SPM-033, SPM-034
- **The box's UI (Python app; each also a Go requirement):** SPM-040, SPM-041, SPM-042, SPM-043, SPM-044
- **Housekeeping:** SPM-050, SPM-051, SPM-052
- **Go port (no build until the owner says so):** SPM-060, SPM-061, SPM-062, SPM-063, SPM-064, SPM-065, SPM-066
- **Hardware and optics (owner):** SPM-080, SPM-081, SPM-082, SPM-083

## Coverage

- **improvements.md:** #1–#15 → SPM-001…007; #16–#17 → SPM-010; #18 → SPM-030; #19, #41 → SPM-031; #20, #29 → SPM-020; #21 → SPM-021; #22, #24 → SPM-011; #23 → SPM-012; #25–#27 → SPM-022; #28 → SPM-034; #30 → SPM-060; #31 → SPM-061; #32, #36 → SPM-062 (and SPM-033 for the Python waterfall); #33 → SPM-063 (SPM-042 for the Python app); #34 → SPM-066; #35 → SPM-064; #37, #40 → SPM-042, SPM-032; #38, #39 → SPM-050; #42 → SPM-051; #43, #44 → SPM-052; #45, #46 → SPM-080, SPM-081; #47 → SPM-043; #48 → SPM-083.
- **UX-19:** A1/G1 → SPM-040; A2, A4, A6, A12, A13 → SPM-041; A3, A14 → SPM-034; A5 → SPM-030; A7, G4 → SPM-020; A8, A9, A11 → SPM-042; A10, G6, G9 → SPM-032; G2 → SPM-013; G3 → SPM-012; G5 → SPM-043; G7 → SPM-014; G8, G10 → SPM-044 (G8's download → SPM-063); §3 → SPM-063.
- **Ideation decisions:** 1 → SPM-001, 002, 010; 2 → SPM-004, 020, 021, 022; 3 → SPM-012, 023, 030; 4 → SPM-031, 032, 033; 5 → SPM-013, 014; 6 → SPM-060, 061, 064, 065; 7 → SPM-063; 8 → SPM-060; 9 → SPM-080, 081; 10 → SPM-082.
- **Product's readings (open for Leader):** the CR30 pairing (G7) is ticketed for the Go port, since the only CR30 driver is EasyRobot's Go one (SPM-014); UX-19's fixes for the current app are ticketed for the Python app as well as Go requirements (SPM-040…044); owner-pending item 15 ("dlartisan") needs no ticket.

## Status rules

Allowed: backlog, ready, in_progress, blocked, done. A ticket is `ready` only when its dependencies are done, no owner answer is pending, and Leader has scheduled it; `done` needs actual acceptance evidence (verify's report and commits). Update the ticket file and this index together.

## Log

- 2026-11-10: Created by product (SPEC-4-product, Leader msg m-31eac0abcd56): 40 tickets. Tier 1 in progress under SPEC-5; hardware-dependent items blocked on owner-pending items 8–15; the Go port blocked on the owner's go.
