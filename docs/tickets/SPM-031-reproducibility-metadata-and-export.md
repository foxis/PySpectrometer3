# SPM-031 — Reproducibility metadata; CSV with a metadata header plus a JSON sidecar

- **ID:** SPM-031
- **Title:** Reproducibility metadata; CSV with a metadata header plus a JSON sidecar
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — a saved measurement can't be reproduced or compared without its settings.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #19, #41; ideation §4 export
- **Dependencies:** [SPM-003](SPM-003-measurement-csv-raw-and-ratio-columns.md)
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#19:** exports lack calibration coefficients and geometry, extraction parameters, frame size, bit depth, backend, normalisation/SG/ABS state, the references' E/G, fibre/profile id, git hash, and per-row waterfall timestamps with E/G (`src/pyspectrometer/modes/measurement.py:231-243`; `src/pyspectrometer/export/csv_exporter.py:669-731`; `src/pyspectrometer/modes/waterfall.py:85-91`).
- **#41:** the CSV `Pixel` column holds the post-trim row index, not the sensor pixel; filenames have one-second resolution, so saves can overwrite each other (`src/pyspectrometer/export/csv_exporter.py:457-458,661-666`).

## Scope

1. CSV columns `pixel` (sensor pixel), `wavelength_nm`, `counts_mean`, `counts_sd`, `T`, `T_sd`, `A`, `A_sd`, with a `#`-prefixed metadata header ([§4](../research/2026-11-10-improvements-ideation.md)).
2. A JSON sidecar with the full metadata and the calibration.
3. Metadata: everything listed in #19, plus the references used (with snapshots from SPM-002) and the procedure name when there is one.
4. Filenames carry milliseconds and never overwrite.

## Non-goals

The EasyRobot proto as wire/archive form (Go port, SPM-064).

## Acceptance criteria

- [ ] Pytest: a saved trace's sidecar carries every #19 field; the CSV `pixel` column equals the sensor pixel after a trim.
- [ ] Pytest: two saves in the same second produce two files.
- [ ] Loading a saved trace restores its calibration and reference metadata.

## Verification procedure

Pytest round-trip.

## Blockers

SPM-003 (in progress).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
