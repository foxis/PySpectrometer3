# SPM-043 — Rig profiles in the app: show the active one, switch with its calibration and response

- **ID:** SPM-043
- **Title:** Rig profiles in the app: show the active one, switch with its calibration and response
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — TOSLINK ↔ glass fibre and rig 1 ↔ rig 2 need separate calibrations.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #47; UX-19 G5; ideation §2.5
- **Dependencies:** [SPM-020](SPM-020-calibration-report-gate-drift-staleness.md), [SPM-031](SPM-031-reproducibility-metadata-and-export.md)
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#47:** after any fibre change, wavelength calibration, extraction settings and CRR must be redone; per-fibre config via `-c` works, but the active profile isn't shown in the UI or metadata (`src/pyspectrometer/__main__.py:158-162`).
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **G5** (minor): switching profile needs a relaunch with `-c`.

## Scope

1. The active profile shown on the status line and written in metadata.
2. A profile picker; switching loads that profile's calibration and response and marks references invalid.
3. A short "after a fibre change" checklist in the README: recalibrate, re-extract, redo the response.

## Non-goals

New optics (SPM-080).

## Acceptance criteria

- [ ] Switching profile changes the calibration chip and invalidates both references.
- [ ] Saved traces carry the profile id.

## Verification procedure

Pytest for profile state; the owner on the rig.

## Blockers

SPM-020, SPM-031.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
