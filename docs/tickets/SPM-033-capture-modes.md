# SPM-033 — Capture modes: single, average, accumulate, peak hold, time series and triggered

- **ID:** SPM-033
- **Title:** Capture modes: single, average, accumulate, peak hold, time series and triggered
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — modes behave inconsistently today and the waterfall duplicates rows.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** ideation §4 modes; improvements #19 (waterfall timestamps), #36, #40 (Freeze)
- **Dependencies:** [SPM-010](SPM-010-finite-n-capture-and-uncertainty.md), [SPM-031](SPM-031-reproducibility-metadata-and-export.md)
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#36:** the draw loop spins at 100 % and duplicates waterfall rows; two threads call `capture()` when AE/AG is on; capture errors are swallowed (`src/pyspectrometer/spectrometer.py:168-181,733-735,770-791`; `src/pyspectrometer/display/waterfall.py:48-74`).
- **#40:** Freeze behaves differently in every mode. **#19:** waterfall rows carry no timestamps or E/G (`src/pyspectrometer/modes/waterfall.py:85-91`).

## Scope

Modes from [ideation §4](../research/2026-11-10-improvements-ideation.md):
1. Live (display-only), Single (N = 1), Average (explicit N, auto-freeze; SPM-010), Accumulate (running mean + N, never a raw sum).
2. Peak hold (per-pixel max, flagged non-quantitative).
3. Time series / waterfall: band means or full spectra at a set interval, each row with timestamp and E/G; one row per new frame.
4. Triggered: start on a threshold crossing in a band or a GPIO edge, with a pre-trigger ring buffer.
5. One Freeze behaviour across modes; capture errors shown (SPM-041).

## Non-goals

The Go single-producer design (SPM-062).

## Acceptance criteria

- [ ] Pytest: the waterfall gets exactly one row per new frame, each with a timestamp and E/G.
- [ ] Pytest: Accumulate's mean equals Average's for the same frames.
- [ ] Pytest: a synthetic flash triggers a capture that includes the pre-trigger frames.
- [ ] Freeze behaves the same in every mode.

## Verification procedure

Pytest with a fake backend.

## Blockers

SPM-010, SPM-031.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
