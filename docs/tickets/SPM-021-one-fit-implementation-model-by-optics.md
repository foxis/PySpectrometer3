# SPM-021 — One calibration fit implementation; the model chosen by the optics

- **ID:** SPM-021
- **Title:** One calibration fit implementation; the model chosen by the optics
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — a prism model on a grating build bends the axis.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #21; ideation §2.1, decision 2
- **Dependencies:** [SPM-004](SPM-004-auto-calibration-measured-centroids.md)
- **Updated:** 2026-11-10

## Problem

[improvements.md](../analysis/improvements.md) **#21:** there are two diverging inverse-Cauchy copies, the wrong family for a grating, and the docs/README still say "prism" for a grating build (`src/pyspectrometer/core/calibration.py:390-444`; `src/pyspectrometer/processing/calibration/cauchy_fit.py:16-57`).

## Scope

One implementation offering ([§2.1](../research/2026-11-10-improvements-ideation.md)):
1. Centred polynomial λ = a + b·u + c·u², u = (x − x̄)/s, by default.
2. Degree 3 only when its LOO max error is lower.
3. The grating equation mλ = d(sin α + sin β), β = β₀ + atan((x − x₀)·p/f), once lines/mm are known, mainly to sanity-check extrapolation.
4. Inverse Cauchy kept only for a prism profile.
The README and docs say "grating".

## Non-goals

Peak finding (SPM-022); the report (SPM-020).

## Acceptance criteria

- [ ] Pytest: one module serves all models; the duplicate Cauchy copy is gone.
- [ ] Pytest: on simulated grating data, degree 2 fits within 0.1 nm RMS; degree 3 is chosen only when LOO improves.
- [ ] The grating model fits simulated data generated from known d, α, f.
- [ ] README and docs no longer call the build a prism.

## Verification procedure

Pytest with simulated grating spectra.

## Blockers

SPM-004 (in progress). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 8): grating lines/mm and slit width; only the grating-equation part waits.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
