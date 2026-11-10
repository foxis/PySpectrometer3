# SPM-013 — Guided procedures as screens: colour, lens and ND, with pass checks

- **ID:** SPM-013
- **Title:** Guided procedures as screens: colour, lens and ND, with pass checks
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — the owner's use cases need a repeatable sequence, not 9 manual steps.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** ideation §5; UX-19 G2; use-cases.md §4
- **Dependencies:** [SPM-010](SPM-010-finite-n-capture-and-uncertainty.md), [SPM-011](SPM-011-colorimetry-and-lens-readout.md), [SPM-012](SPM-012-nd-bracketing-linearity-stray-light.md), [SPM-032](SPM-032-traces-and-trace-list.md)
- **Updated:** 2026-11-10

## Problem

- Today a trustworthy ratio needs a 9-step manual workaround (`use-cases.md` §4, cited in [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) walkthrough).
- [Ideation §5](../research/2026-11-10-improvements-ideation.md) defines the procedures and their pass checks, but not what the owner sees.
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **G2** (major): no step k of n, what to put in the beam, a capture target, the check result, or a retake.

## Scope

Per procedure, a step strip (`1 Dark ✓ · 2 Blank ✓ · 3 Sample (n 12/30) · 4 Repeat 2/3`), one large capture target, and the pass check with its number:
1. **Reflected colour** ([§5.1](../research/2026-11-10-improvements-ideation.md)): 0°/45° geometry note, dark, white standard (N = 32), sample ×3 re-seats → R(λ), XYZ/Lab, ΔE00.
2. **Transmitted colour:** the same with T(λ) and a holder.
3. **Lens** ([§5.2](../research/2026-11-10-improvements-ideation.md)): W no lens, S lens in, ×3 re-seats; clear-window flatness check (≤ 1 %).
4. **ND** ([§5.3](../research/2026-11-10-improvements-ideation.md)): single exposure up to OD 2, bracketed above; additivity check.
Each run is saved as one set of traces with the procedure name.

## Non-goals

New measurement maths (in SPM-010, SPM-011, SPM-012).

## Acceptance criteria

- [ ] Each procedure runs start to finish on the touch screen without a keyboard.
- [ ] A failed pass check is shown with its number and offers a retake of that step.
- [ ] The saved set names the procedure and links its traces.
- [ ] Pytest drives each procedure with a fake camera end to end.

## Verification procedure

Pytest with a fake backend; the owner runs each procedure on the rig.

## Blockers

SPM-010, SPM-011, SPM-012, SPM-032. Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 13): absolute transmittance or shape for ND and lens work, and the colour targets.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
