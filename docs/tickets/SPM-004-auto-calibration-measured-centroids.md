# SPM-004 — Auto-calibration fits the measured peak positions; the monotonicity guard works

- **ID:** SPM-004
- **Title:** Auto-calibration fits the measured peak positions; the monotonicity guard works
- **Status:** in_progress
- **Kind:** bug
- **Priority:** P0 — the wavelength axis can be off by up to ~27 nm.
- **Milestone:** T1
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #3, #9; ideation §2.3, §2.4
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#3** (re-read by the integrator): auto-calibration fits a best line, puts synthetic points on that line at the reference wavelengths, then refits them with inverse-Cauchy, discarding the measured peak positions. A simulation on ideal data shows errors up to ~27 nm over 380–780 nm (`src/pyspectrometer/processing/calibration/hough_matching.py:383-397`).
- **#9:** the monotonicity tolerance (0.5 nm/step) is larger than the dispersion (~0.3 nm/px), so a reversed axis is accepted (simulation: px 1279 → 524 nm), and extrapolation is not flagged (`src/pyspectrometer/config.py:456-459`; `src/pyspectrometer/core/calibration.py:408-441`).

## Scope

1. The fit uses the measured sub-pixel centroids of the matched inlier peaks.
2. The axis must be strictly monotonic over the full sensor width; a non-monotonic fit is rejected with the reason.
3. Wavelengths outside the span of the fitted lines are flagged as extrapolated.

## Non-goals

The fit model choice and a single implementation (SPM-021); the report and gate (SPM-020); sub-pixel refinement methods (SPM-022).

## Acceptance criteria

- [ ] Pytest: synthetic Hg lines at known pixels recover their wavelengths within 0.3 nm RMS (was up to ~27 nm).
- [ ] Pytest: a fit that reverses anywhere on 0–1279 px is rejected.
- [ ] Extrapolated ranges are flagged in the calibration result.
- [ ] `ruff` clean, full `pytest` green.

## Verification procedure

Pytest with simulated line spectra; the owner's Hg CFL check on the rig.

## Blockers

None for the code: the spectrometer peer is fixing it under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (host-tested, branch `improvements`, one commit per item `[SPEC-5 #n]`, verify checks in batches).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). In progress under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (spectrometer, host-tested on branch `improvements`).
