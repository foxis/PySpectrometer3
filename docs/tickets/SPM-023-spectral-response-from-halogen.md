# SPM-023 — Spectral response K(λ) from a DC halogen lamp, used only for emissive spectra

- **ID:** SPM-023
- **Title:** Spectral response K(λ) from a DC halogen lamp, used only for emissive spectra
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — emissive SPD shapes are wrong without a measured response; ratio modes don't need it.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** ideation §1.1 emissive mode, §3, decision 3; improvements #27 (CRR part)
- **Dependencies:** [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md), [SPM-022](SPM-022-subpixel-peaks-geometry-input-hygiene.md)
- **Updated:** 2026-11-10

## Problem

- Today the bundled sensor curve or a CRR fit is applied to ratios (SPM-001), and CRR may run against non-smooth references (improvements #27).
- [Ideation §3](../research/2026-11-10-improvements-ideation.md): the response belongs only in emissive mode, SPD_rel = (S − D)/(E·G·K(λ)), with K measured from a halogen lamp as an approximate blackbody.

## Scope

1. Measure a DC halogen lamp, warmed up 15 min, at an assumed CCT of 2800–3200 K; K = (S − D)/Planck(λ, T), normalised at 560 nm ([§3](../research/2026-11-10-improvements-ideation.md)).
2. K is tagged with the wavelength-calibration hash and the profile; the built-in sensor curve stays a labelled fallback.
3. K is applied only in emissive mode.

## Non-goals

Absolute radiometry (out of scope, [§1.3](../research/2026-11-10-improvements-ideation.md)).

## Acceptance criteria

- [ ] Pytest: a simulated 3000 K blackbody through a known synthetic response recovers that response within 2 % (400–700 nm).
- [ ] K carries the calibration hash; a recalibration marks it stale.
- [ ] Ratio modes never apply K (regression test from SPM-001).

## Verification procedure

Pytest; the owner's halogen lamp on the rig.

## Blockers

SPM-001 (in progress), SPM-022. Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 9): which calibration lamps are available. A DC halogen lamp is on the bench list (SPM-082).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
