# SPM-001 — Ratios computed without sensitivity correction, normalisation or clipping

- **ID:** SPM-001
- **Title:** Ratios computed without sensitivity correction, normalisation or clipping
- **Status:** in_progress
- **Kind:** bug
- **Priority:** P0 — every T, R, OD and colour number the owner's three use cases need is wrong today.
- **Milestone:** T1
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #1, #2, #14; ideation §1.1; UX-19 A6
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md) Tier 1 (#1 re-read by the integrator):
- **#1:** the sensitivity curve S(λ) is applied to dark/white ratios and the result is renormalised to peak = 1 on every frame (`src/pyspectrometer/spectrometer.py:217-220`; `src/pyspectrometer/processing/sensitivity_correction.py:160-180`; `src/pyspectrometer/core/mode_context.py:94`). S is on by default. With the bundled OV9281 curve a flat T displays as 0.40/s(λ), peaking at 1.0 at the curve's weakest wavelength, and the absolute level is lost: 10 %, 50 % and 100 % flat filters look the same.
- **#2:** "max" normalisation runs on ratio outputs, pinning the largest visible T to 1 (OD 0 there); colour uses the normalised trace, and Acc mode forces "max" (`src/pyspectrometer/bootstrap.py:101`; `src/pyspectrometer/processing/normalization.py:81,88`; `src/pyspectrometer/modes/measurement.py:509-511`; `src/pyspectrometer/modes/colorscience.py:352`; `src/pyspectrometer/modes/base.py:362-370`).
- **#14:** values are clipped to [0, 1] before averaging and ratios, biasing dense ND filters and T ≈ 1 low and making T > 1 impossible (`src/pyspectrometer/processing/reference_correction.py:9,27,47`; `src/pyspectrometer/processing/extraction.py:178,193`).

## Scope

Ideation's measurement chain ([§1.1](../research/2026-11-10-improvements-ideation.md), decision 1):
1. T or R = (S − D)/(W − D) per pixel, from native counts, **unclipped**; A = −log₁₀ T.
2. No sensitivity correction in any ratio mode (it cancels); S/K(λ) only for emissive SPDs (SPM-023).
3. No per-frame peak renormalisation of stored or exported values; normalisation, smoothing and clipping are display-only and never fed back.
4. Colour science computes from the un-normalised ratio.

## Non-goals

The spectral-response method itself (SPM-023); uncertainty and finite-N capture (SPM-010).

## Acceptance criteria

- [ ] Synthetic frames (pytest): a flat 10 %, 50 % and 100 % filter give T = 0.10, 0.50, 1.00 (±0.5 %) with the sensitivity curve loaded and S switched on.
- [ ] A synthetic sample brighter than the white reference gives T > 1, and averaging doesn't clip it.
- [ ] With normalisation set to "max", the stored, exported and colour values are unchanged; only the drawn trace scales.
- [ ] Acc mode no longer forces "max" on ratio outputs.
- [ ] `ruff` clean, full `pytest` green.

## Verification procedure

Pytest with synthetic spectra (SPEC-5 method); the owner's rig check with a known ND filter in the evening.

## Blockers

None for the code: the spectrometer peer is fixing it under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (host-tested, branch `improvements`, one commit per item `[SPEC-5 #n]`, verify checks in batches).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). In progress under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (spectrometer, host-tested on branch `improvements`).
