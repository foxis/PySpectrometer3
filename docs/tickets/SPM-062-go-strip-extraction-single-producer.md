# SPM-062 — Strip-only extraction in native counts, and one producer tagging frames with their exposure and gain

- **ID:** SPM-062
- **Title:** Strip-only extraction in native counts, and one producer tagging frames with their exposure and gain
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — the Pi Zero 2 W can't afford full-frame passes; mismatched E/G tags break ratios.
- **Milestone:** T3
- **Release:** Go port
- **Owner:** spectrometer
- **Sources:** improvements #32, #36; ideation §1.1 step 2, §6 Concurrency
- **Dependencies:** [SPM-061](SPM-061-go-v4l2-raw-capture.md)
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#32:** each frame gets a full-frame `warpAffine` and ~12 full-frame float passes (`src/pyspectrometer/processing/extraction.py:170-181`; `src/pyspectrometer/processing/spectrum_transform.py:190-201`; `src/pyspectrometer/capture/base.py:11-19`).
- **#36:** two threads call `capture()` when AE/AG is on, the draw loop spins at 100 %, capture errors are swallowed (`src/pyspectrometer/spectrometer.py:168-181,733-735,770-791`).

## Scope

1. A precomputed rotated sample map over the ROI strip only; per-column counts in native units; background from rows outside the strip.
2. One producer goroutine tags each frame with its actual E/G; consumers per mode; redraw only on new frames; errors back off and are reported.

## Non-goals

UI drawing (SPM-063).

## Acceptance criteria

- [ ] Extraction matches the fixed Python app on golden frames (SPM-065 tolerances).
- [ ] CPU on the Pi Zero 2 W measured at the target frame rate and recorded.
- [ ] Every trace's E/G equals the producer's tag for its frames (test).

## Verification procedure

Golden-frame tests; a CPU measurement on the rig.

## Blockers

SPM-061. The owner's go for building (O-008: "don't build anything" until he says so).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
