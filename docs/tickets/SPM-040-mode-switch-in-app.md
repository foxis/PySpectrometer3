# SPM-040 — Switch modes inside the app, keeping references, calibration and traces

- **ID:** SPM-040
- **Title:** Switch modes inside the app, keeping references, calibration and traces
- **Status:** backlog
- **Kind:** feature
- **Priority:** P1 — on a touch-only box, moving from calibrate to measure needs a shell today.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** UX-19 A1, G1
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

[UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **A1 / G1** (blocker on the touch-only box): the mode is fixed at launch (`poetry run calibrate` / `measure` / `colors`, `pyproject.toml:27-42`); going from calibration to measurement means quitting and relaunching from a shell. Not in improvements.md.

## Scope

1. One app with modes (calibrate, measure, colour, time series) switchable from a mode button or tabs.
2. References, calibration and traces survive a switch.
3. The launch commands stay as shortcuts that open the app in a given mode.

## Non-goals

Redesigning each mode's controls (SPM-042).

## Acceptance criteria

- [ ] From calibrate, one tap reaches measure with the calibration and references still active.
- [ ] Pytest: switching modes keeps the reference and calibration objects.
- [ ] `poetry run measure` still opens directly in measure mode.

## Verification procedure

Pytest for state; the owner's walk-through on the box.

## Blockers

None. Not scheduled yet.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Not started.
