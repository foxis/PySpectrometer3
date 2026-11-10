# SPM-080 — Silica fibre with SMA905 bulkheads, and an illumination coupler for NA ≤ 0.22

- **ID:** SPM-080
- **Title:** Silica fibre with SMA905 bulkheads, and an illumination coupler for NA ≤ 0.22
- **Status:** blocked
- **Kind:** hardware
- **Priority:** P2 — UV and fluorescence work needs silica; TOSLINK stays for visible.
- **Milestone:** HW
- **Release:** Hardware
- **Owner:** owner
- **Sources:** improvements #45, #46; ideation §7 box changes 1–2, decision 9
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#45:** TOSLINK (PMMA) transmits poorly in UV; silica fibre (high-OH, 400–600 µm, NA 0.22, SMA905) is needed for UV and fluorescence (owner post `uv-fluorescence-experiments/index.md:25-41,119-127`).
- **#46:** the illumination coupler runs at NA ≈ 0.32–0.38; silica needs NA ≤ 0.22, SMA905 bulkheads and a centring sleeve (`portable-vis-spectrometer/index.md:234,251`).
- [Ideation §7](../research/2026-11-10-improvements-ideation.md): expect 14–124× less throughput (etendue) at the source end; the slit, not the fibre, sets resolution.

## Scope

1. Metal SMA905 bulkheads at the spectroscope input and the illumination output; TOSLINK adapters kept as an insert.
2. Coupler redesigned for NA ≤ 0.22 with spot ≤ core (e.g. ~11 mm FL lens for a 4.5 mm beam).
3. After the change: recalibrate, re-extract, redo the response (SPM-043 checklist); measure Hg 546 FWHM and the 577/579 split (SPM-020).

## Non-goals

Changing the grating or slit.

## Acceptance criteria

- [ ] Both fibres mount repeatably (re-seat SD of band mean recorded, SPM-010).
- [ ] Hg 546 FWHM before and after is recorded; the silica path passes 365 nm if the optics allow.

## Verification procedure

The owner's bench measurements.

## Blockers

Purchases and printing are the owner's (no purchases made). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 11): the planned fibre's core, NA, high/low-OH, connector and length.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
