# SPM-011 — Colorimetry with selectable illuminant and observer, ΔE00, and the lens readout

- **ID:** SPM-011
- **Title:** Colorimetry with selectable illuminant and observer, ΔE00, and the lens readout
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — two of the owner's three use cases (colour, lens) end in these numbers.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #22, #24; ideation §5.1, §5.2; UX-19 Colour row
- **Dependencies:** [SPM-001](SPM-001-ratio-chain-no-correction-before-ratios.md)
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#22:** no selectable standard illuminant (D50/D65/A are in `data/`), the observer isn't kept consistent with the xy diagram, ΔE is ΔE76, the code uses Von Kries where the docs say Bradford, and the sRGB OETF isn't the piecewise curve (`src/pyspectrometer/colorscience/xyz.py:67-74,168-182`; `src/pyspectrometer/colorscience/swatches.py:62-84`; `src/pyspectrometer/colorscience/chromaticity.py:116-123`).
- **#24:** no lens readout: T applied to D65 giving Δxy, ΔCCT, Duv and Δa\*b\* (`src/pyspectrometer/modes/colorscience.py:258-283`).
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) walkthrough: ΔE between two swatches is printed to the terminal only (`colorscience.py:~740-772`).

## Scope

1. XYZ from R or T × the chosen illuminant (D65, D50, A) and observer (2°, 10°), 5 nm steps 380–780 nm, k normalising Y_white = 100 ([§5.1](../research/2026-11-10-improvements-ideation.md)).
2. Lab, ΔE00 (CIEDE2000) checked against the Sharma–Wu–Dalal test data; Bradford CAT; piecewise sRGB OETF.
3. The xy diagram uses the same observer as the numbers.
4. Lens readout ([§5.2](../research/2026-11-10-improvements-ideation.md)): T shape normalised at 550 nm, blue/red band slope, and T × D65 → Δxy, ΔCCT, Duv, Δa\*b\*.
5. ΔE and the lens readout are shown on screen, not printed.

## Non-goals

The CR30 pairing (SPM-014); the guided procedure screens (SPM-013).

## Acceptance criteria

- [ ] Pytest: CIEDE2000 matches the Sharma–Wu–Dalal test pairs to 1e-4.
- [ ] Pytest: a flat T = 1 under D65/2° gives Lab (100, 0, 0) ± 0.1 and a lens readout of zero shifts.
- [ ] Switching the observer changes both the numbers and the xy diagram.
- [ ] ΔE00 between two swatches and the lens readout appear on screen.

## Verification procedure

Pytest against published test data; owner's patch check later with SPM-014.

## Blockers

SPM-001 (in progress). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 13): the default illuminant and observer, and the CR30 model and units; the implementation keeps both selectable, so only the defaults wait.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
