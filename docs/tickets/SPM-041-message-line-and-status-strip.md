# SPM-041 — Message line and status strip: results on screen, references and their staleness visible

- **ID:** SPM-041
- **Title:** Message line and status strip: results on screen, references and their staleness visible
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — in fullscreen, calibration results, save paths and errors are invisible.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** UX-19 A2, A4, A6, A12, A13
- **Dependencies:** [SPM-002](SPM-002-references-units-snapshots-and-averaging.md)
- **Updated:** 2026-11-10

## Problem

From [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md):
- **A2** (blocker in fullscreen): calibration result and quality, save path, ΔE, auto-level result and capture errors go to `print()`; `save_message` is set but never drawn (`renderer.py:93`).
- **A4** (major): `Dark:SET`, `White:SET` and `Avg:n` are computed but not drawn (`_STATUS_ORDER` omits them, `control_bar.py:~273`).
- **A6** (major): S and Nrm are on by default under ratios with no warning (until SPM-001 lands).
- **A12** (minor): capture errors freeze the display silently. **A13** (minor): a 640×400 canvas on a 640×480 panel (`config.py:628-650`).

## Scope

1. A message line (last event, 5 s) and a log view; every user-facing `print` routes through it.
2. A reference strip: `D ✓ 14:02 E1/200 G2 n=30 · W ✓ 14:03 … · Avg 24/30`, a reference marked **stale** when E, G or lamp changed (snapshots from SPM-002), and `E locked by references`.
3. Until SPM-001 is in, `S` and `Nrm` state on the status line with a warning when a white reference is active.
4. `camera: no frames for 3 s (<error>)` on capture errors.
5. The full 480 rows used.

## Non-goals

Calibration staleness chip (SPM-020).

## Acceptance criteria

- [ ] A calibration failure, a save path and a capture error each appear on the message line within one frame.
- [ ] The reference strip shows both references with time, E/G, N, and turns stale after an E change.
- [ ] The canvas uses 640×480.

## Verification procedure

The owner's walk-through on the box; pytest for the routing.

## Blockers

SPM-002 (in progress).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
