# SPM-007 — The raw-overlay button no longer crashes; the sensor curve loads from any cwd

- **ID:** SPM-007
- **Title:** The raw-overlay button no longer crashes; the sensor curve loads from any cwd
- **Status:** in_progress
- **Kind:** bug
- **Priority:** P1 — one tap exits the app; the curve's presence depends on where the app starts.
- **Milestone:** T1
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #5, #6
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md) (both re-read by the integrator):
- **#5:** `ndarray or ndarray` raises `ValueError` on the first frame after Ovrl/Overlay is switched on; there is no handler in the loop, so the app exits. Measurement and Colour Science are affected (`src/pyspectrometer/modes/measurement.py:524`; `src/pyspectrometer/modes/colorscience.py:338`; `src/pyspectrometer/spectrometer.py:777-788`).
- **#6:** the sensor-curve data path resolves to `src/data`, which doesn't exist, so the curve loads only when the app starts from the repo root (`src/pyspectrometer/processing/sensitivity_correction.py:12`).

## Scope

1. The overlay selects the array explicitly; switching it on and off is safe in every mode.
2. The sensor-curve file resolves package-relative, independent of the cwd.

## Non-goals

Whether S is applied at all (SPM-001).

## Acceptance criteria

- [ ] Pytest: toggling Overlay in Measurement and Colour Science for several frames raises nothing.
- [ ] Pytest: the curve loads with the cwd set to a temp directory.
- [ ] `ruff` clean, full `pytest` green.

## Verification procedure

Pytest (SPEC-5 method).

## Blockers

None for the code: the spectrometer peer is fixing it under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (host-tested, branch `improvements`, one commit per item `[SPEC-5 #n]`, verify checks in batches).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). In progress under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (spectrometer, host-tested on branch `improvements`).
