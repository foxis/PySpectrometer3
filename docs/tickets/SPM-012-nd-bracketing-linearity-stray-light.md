# SPM-012 — ND work: exposure-bracketed OD, linearity profile, stray-light floor, and the bracketed-capture screen

- **ID:** SPM-012
- **Title:** ND work: exposure-bracketed OD, linearity profile, stray-light floor, and the bracketed-capture screen
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — ND filters above OD ~2–2.5 can't be measured in one exposure.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #23; ideation §3, §5.3; UX-19 G3
- **Dependencies:** [SPM-005](SPM-005-camera-backends-apply-exposure-gain.md), [SPM-010](SPM-010-finite-n-capture-and-uncertainty.md), [SPM-030](SPM-030-saturation-indicator-and-peak-ae.md)
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#23:** no exposure-bracketed OD mode (several E/dark pairs merged inside the linear range) and no linearity or stray-light characterisation; needed for ND ≥ 2.5 (≥ 2 on the 8-bit Mac path) (`src/pyspectrometer/processing/sensor_units.py:1-34`).
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **G3** (major): the screen during a bracketed capture isn't specified.

## Scope

1. **Linearity** ([§3](../research/2026-11-10-improvements-ideation.md)): an exposure sweep at fixed G on a stable source; (S − D)/E flat until saturation; stored per profile as the usable count range [D + 50σ, 0.9·FS].
2. **Bracketing:** E₁ < E₂ < … (×4–8 steps), each with its own dark; per-pixel merge S_hdr = Σ wᵢ (Sᵢ − Dᵢ)/Eᵢ over unsaturated i, wᵢ ∝ (Sᵢ − Dᵢ).
3. **Stray-light floor:** a long-pass filter in front of the white source; signal below the cut-on as a fraction of in-band; shown as a shaded "unmeasurable above OD x" band.
4. **ND outputs** ([§5.3](../research/2026-11-10-improvements-ideation.md)): OD at 450/550/650 nm, band-mean OD 420–680 nm, flatness, coloration Δu′v′ (and ΔE00 at equal Y) of transmitted D65; additivity check for two stacked filters.
5. **Screen (G3):** exposure k of n, its dark, saturation per step, the merged OD with non-linear ranges greyed.

## Non-goals

The NIST stray-light matrix (later, if the owner has 3+ lasers).

## Acceptance criteria

- [ ] Pytest: synthetic frames for OD 3 with a simulated 10-bit sensor merge to OD 3.00 ± 0.05 where a single exposure saturates or sinks into noise.
- [ ] Pytest: saturated or out-of-range pixels never enter the merge.
- [ ] The linearity profile is stored with the profile and used by the merge.
- [ ] The screen shows step k of n and per-step saturation during a bracketed capture.
- [ ] **Rig (owner):** two stacked ND filters give OD_A + OD_B within the combined uncertainty.

## Verification procedure

Pytest with simulated sensor response; the owner's ND filters on the rig.

## Blockers

SPM-005, SPM-010, SPM-030. Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 13): the ND density range to cover. A long-pass filter for the floor is on the bench list (SPM-082).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
