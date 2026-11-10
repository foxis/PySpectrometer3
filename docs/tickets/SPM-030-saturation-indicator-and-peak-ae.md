# SPM-030 — Saturation indicator, peak-pixel auto-exposure, and captures gated on saturation

- **ID:** SPM-030
- **Title:** Saturation indicator, peak-pixel auto-exposure, and captures gated on saturation
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — clipped pixels silently corrupt references, calibration and ratios.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #18; ideation §3; UX-19 A5
- **Dependencies:** [SPM-005](SPM-005-camera-backends-apply-exposure-gain.md)
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#18:** no per-column count of clipped pixels on the raw strip; AE is driven from the extraction value, not the peak pixel; CAL/CRR/white capture isn't gated on saturation (`src/pyspectrometer/processing/extraction.py:187-190`; `src/pyspectrometer/processing/auto_controls.py:17-18`).
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **A5** (major): nothing on screen shows saturation (a scout searched `saturat|clipp|overexpos`).

## Scope

1. Per column, count raw-strip pixels ≥ FS − margin before averaging; mark those columns red over the graph.
2. Dark, white, calibration and CRR captures refuse saturated data with the column range named.
3. AE drives E from the peak raw pixel, target 70–80 % FS ([§3](../research/2026-11-10-improvements-ideation.md)), and is locked while references are active (SPM-002).

## Non-goals

Bracketing (SPM-012).

## Acceptance criteria

- [ ] Pytest: a synthetic frame with 20 saturated columns flags exactly those columns.
- [ ] Pytest: a white capture with saturation is refused with the column range.
- [ ] Pytest: AE converges to a peak of 70–80 % FS on a synthetic source.
- [ ] Saturated columns are drawn red over the graph.

## Verification procedure

Pytest with synthetic frames; the owner's white LED on the rig.

## Blockers

SPM-005 (in progress).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
