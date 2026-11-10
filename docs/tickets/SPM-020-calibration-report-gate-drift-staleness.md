# SPM-020 — Calibration report, pass gate, drift check, resolution check, and staleness shown in every mode

- **ID:** SPM-020
- **Title:** Calibration report, pass gate, drift check, resolution check, and staleness shown in every mode
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — the owner can't tell whether the wavelength axis is good or stale.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #20, #29; ideation §2.4, §2.5; UX-19 A7, G4
- **Dependencies:** [SPM-004](SPM-004-auto-calibration-measured-centroids.md), [SPM-006](SPM-006-calibration-geometry-and-cli-defaults.md)
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#20:** no residual table, RMS, leave-one-out, honest status (`order=3` is hard-coded), save gate or drift action (`src/pyspectrometer/core/calibration.py:32-49,371-377`; `src/pyspectrometer/display/renderer.py:1455`).
- **#29:** no built-in resolution check (Hg 546 FWHM, 577/579 split) (`src/pyspectrometer/display/peak_width.py:19-70`).
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **A7** (major): status shows only `Cal:OK`; "Calibrate" is red in every non-calibration mode even when OK (`renderer.py:1454`); fit quality goes to the terminal (`core/calibration.py:363,377,413`); an unsaved fit is lost on quit without a prompt; no date is stored. **G4** (major): staleness isn't shown anywhere.

## Scope

1. **Report** after every fit ([§2.4](../research/2026-11-10-improvements-ideation.md)): per line λ_ref, x, λ_fit, residual; RMS; LOO max; span; model and degree; Hg 546 FWHM and the 577/579 split.
2. **Gate (proposal):** ≥ 4 lines spanning ≥ 60 % of the axis, RMS ≤ 0.3 nm, max residual ≤ 0.6 nm, LOO max ≤ 1.0 nm, monotonic over the sensor. A failing fit can't replace a passing one without a logged override.
3. **Drift check:** one-tap "verify on Hg 546" at session start; > 0.3 nm offers recalibration.
4. **Status chip in every mode** (G4): `cal 3 d · ±0.21 nm · verified 09:12`; amber when older than N days or after a geometry/profile change; red only when uncalibrated, refused or failing.
5. "Unsaved calibration" prompt on quit and mode change; the date is stored.

## Non-goals

The fit model itself (SPM-021).

## Acceptance criteria

- [ ] Pytest: a simulated 5-line Hg fit produces the report with the gate's numbers; a 3-line fit fails the gate.
- [ ] A failing fit can't overwrite a passing saved calibration without the override, and the override is logged.
- [ ] The status chip shows age, RMS and last verification in every mode and turns amber/red per the rules.
- [ ] Quitting with an unsaved fit prompts.
- [ ] **Rig (owner):** verify on Hg 546 reports the offset in nm.

## Verification procedure

Pytest with simulated lines; the owner's Hg CFL on the rig.

## Blockers

SPM-004, SPM-006 (in progress).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
