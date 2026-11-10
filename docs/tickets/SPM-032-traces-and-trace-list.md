# SPM-032 — Traces as named, immutable objects, and a trace list to browse, compare and delete them

- **ID:** SPM-032
- **Title:** Traces as named, immutable objects, and a trace list to browse, compare and delete them
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — comparison is the core of every use case; today overlays are time-named and all-or-nothing.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** ideation §4 traces, decision 4; UX-19 A10, G6, G9; improvements #40
- **Dependencies:** [SPM-031](SPM-031-reproducibility-metadata-and-export.md)
- **Updated:** 2026-11-10

## Problem

- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **A10** (major): overlays carry time names only (`Cap_<HHMMSS_us>`), clear all at once, and Load+ double-corrects (SPM-003). **G6** (major): no UI to browse, rename, delete, select for overlay or ratio A/B; nothing persists across restarts. **G9** (minor): Drk/Wht clear on a second tap with no undo.
- [improvements.md](../analysis/improvements.md) **#40:** Waterfall Ref/Load, Raman Load, Colour Science Load/SVG are dead or unwired (`src/pyspectrometer/modes/waterfall.py:207,216`; `src/pyspectrometer/modes/raman.py:164-166`; `src/pyspectrometer/modes/colorscience.py:712-713`).

## Scope

1. A trace ([§4](../research/2026-11-10-improvements-ideation.md)) carries mean, SD, N, E, G, lamp, calibration hash, profile, references used, time and mode; derived traces (ratio, difference, OD) record their parents' ids.
2. Trace list: auto name (editable later), mode, time, N, E/G, profile, cal hash; actions select, overlay (up to ~6, colour-coded with a legend), ratio A/B, delete, export.
3. Traces persist under the data folder across restarts.
4. Capture and clear are separate actions; a cleared reference can be restored once (G9).
5. Dead Load/Ref buttons either open the trace list or are removed.

## Non-goals

Capture modes (SPM-033).

## Acceptance criteria

- [ ] Pytest: a ratio of two traces is a new trace naming both parents.
- [ ] Traces survive a restart and appear in the list.
- [ ] Overlays have a legend and can be removed one by one.
- [ ] A cleared white reference can be restored once.
- [ ] No dead Load/Ref button remains.

## Verification procedure

Pytest for the model; the owner's walk-through on the box.

## Blockers

SPM-031.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
