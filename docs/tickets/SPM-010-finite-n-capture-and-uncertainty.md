# SPM-010 — Finite-N capture with per-wavelength mean, SD, SE and OD uncertainty

- **ID:** SPM-010
- **Title:** Finite-N capture with per-wavelength mean, SD, SE and OD uncertainty
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — ND and lens claims need repeatability numbers, not a single noisy frame.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #16, #17; ideation §1.2, §4 Average
- **Dependencies:** [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md), [SPM-002](SPM-002-references-units-snapshots-and-averaging.md)
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#16:** there is no guided Dark → White → Sample sequence with a finite N-frame capture; exports carry a whole-axis `Absorbance_max` instead of OD per λ and over a band (`src/pyspectrometer/modes/base.py:410-465`; `src/pyspectrometer/export/csv_exporter.py:60-88`).
- **#17:** no per-λ mean, SD or SE over N frames, so there is no OD uncertainty (`src/pyspectrometer/modes/base.py:434-465`).

## Scope

1. Capture with an explicit N (default 16, [ideation §4](../research/2026-11-10-improvements-ideation.md)): auto-freezes at N; Welford mean and SD per pixel; reset on E/G/lamp change.
2. Per-pixel σ_T and σ_A from the N-frame SDs ([§1.2](../research/2026-11-10-improvements-ideation.md) formula), plus the dynamic-range flag: (W − D) ≥ 50·σ_D, else greyed.
3. Re-seat repeats: k captures of the same sample report the SD of the band mean next to per-frame noise.
4. Export: T, T_sd, A, A_sd per λ, and OD over a chosen band (default 420–680 nm) replacing `Absorbance_max`.

## Non-goals

Bracketed HDR capture (SPM-012); the procedure screens (SPM-013).

## Acceptance criteria

- [ ] Pytest: synthetic frames with known Gaussian noise give SD within 5 % of the true value at N = 64.
- [ ] Pytest: σ_A matches the §1.2 formula on a synthetic case to 1 %.
- [ ] Pixels with (W − D) < 50·σ_D are flagged and greyed in the export.
- [ ] The CSV has `T_sd`, `A_sd` and a band-OD summary; `Absorbance_max` is gone.

## Verification procedure

Pytest with synthetic noisy frames; one ND filter measured on the rig by the owner.

## Blockers

SPM-001 and SPM-002 (in progress under SPEC-5).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
