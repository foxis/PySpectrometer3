# SPM-022 — Sub-pixel peaks, geometry-tagged calibration storage, and clean calibration inputs

- **ID:** SPM-022
- **Title:** Sub-pixel peaks, geometry-tagged calibration storage, and clean calibration inputs
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — whole-pixel peaks and mixed inputs cap calibration accuracy.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #25, #26, #27; ideation §2.2, §2.3, §2.5
- **Dependencies:** [SPM-004](SPM-004-auto-calibration-measured-centroids.md), [SPM-006](SPM-006-calibration-geometry-and-cli-defaults.md)
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#25:** no sub-pixel peak refinement; calibration pixels are stored as integers (`src/pyspectrometer/processing/peak_detection.py:56-62`; `src/pyspectrometer/config.py:450`).
- **#26:** calibration geometry (W×H, binning, flip, rotation, y_c) isn't stored; no re-calibration prompt after Auto-level, mirror or a size change; the CRR curve isn't tagged with the wavelength calibration (`src/pyspectrometer/modes/calibration.py:341-353,508-522`; `src/pyspectrometer/core/calibration.py:253-274`).
- **#27:** broadband sources are offered for calibration; the full Hg list in `data/low_pressure_mercury_lamp.csv` isn't used; manual markers aren't paired explicitly; the preview doesn't show the matches the fit uses; CRR runs against non-smooth references (`src/pyspectrometer/modes/calibration.py:79-91,410-419`; `src/pyspectrometer/display/calibration_preview.py:60-139`; `src/pyspectrometer/processing/sensitivity_curve_fit.py:24-27,80-112`).

## Scope

1. Sub-pixel centroid (above half maximum) or 3-point Gaussian; least-squares Gaussian for the 577/579 blend; float pixels stored ([§2.3](../research/2026-11-10-improvements-ideation.md)).
2. Pattern matching on Hg (577/579 doublet, 546 brightest, 436/405) instead of Hough voting over synthetic points.
3. Lines: NIST Hg I air wavelengths; neon red cluster to fill 580–705 nm (values `#verify` against NIST ASD before use, [§2.2](../research/2026-11-10-improvements-ideation.md)); lasers only as checks; phosphor lines only as weak anchors.
4. Stored with each calibration ([§2.5](../research/2026-11-10-improvements-ideation.md)): coefficients, model, lines, residuals, sensor mode, flip/rotation, ROI, profile id, date, app version; re-calibration prompted after Auto-level, mirror or size change; CRR tagged with the calibration hash.
5. Only line sources are offered; manual markers paired explicitly; the preview shows the fit's matches.

## Non-goals

The report and gate (SPM-020).

## Acceptance criteria

- [ ] Pytest: a simulated line at x = 640.37 is located within 0.05 px.
- [ ] Pytest: the 577/579 blend is split into two centroids on simulated data.
- [ ] A calibration file carries the geometry fields; changing flip or ROI prompts re-calibration.
- [ ] Broadband sources are no longer offered for wavelength calibration.
- [ ] The neon wavelengths are checked against NIST ASD before they enter the line table (recorded in the ticket's evidence).

## Verification procedure

Pytest with simulated spectra; the owner's Hg CFL and neon lamp on the rig.

## Blockers

SPM-004, SPM-006 (in progress). A neon lamp is on the bench list (SPM-082).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
