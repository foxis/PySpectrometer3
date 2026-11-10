# SPM-051 — Tests that catch OpenCV regressions and cover the loop, raw10 unpack, from_args and the modes

- **ID:** SPM-051
- **Title:** Tests that catch OpenCV regressions and cover the loop, raw10 unpack, from_args and the modes
- **Status:** backlog
- **Kind:** chore
- **Priority:** P2 — a global cv2 mock hides regressions; the real-data calibration tests never run.
- **Milestone:** T4
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #42
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

[improvements.md](../analysis/improvements.md) **#42:** a global `cv2` MagicMock hides OpenCV regressions; the real-data calibration tests skip, and one would raise a `TypeError`; no tests for the main loop, raw10 unpack, `from_args` or the modes (`src/conftest.py:1-7`; `src/pyspectrometer/tests/test_calibration.py:387`).

## Scope

1. Mock `cv2` only where a test needs it; the rest use the real package.
2. The real-data calibration tests run and pass.
3. Tests for raw10 unpack, `from_args`, the main loop with a fake backend, and each mode's capture path.

## Non-goals

Golden-frame parity tests for Go (SPM-065).

## Acceptance criteria

- [ ] No global `cv2` mock in `conftest.py`.
- [ ] The real-data calibration tests run (none skipped for missing fixtures) and pass.
- [ ] raw10 unpack, `from_args` and each mode have tests.

## Verification procedure

`pytest` in the SPEC-5 venv.

## Blockers

None. Not scheduled yet; SPEC-5 adds tests for its own items.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Not started.
