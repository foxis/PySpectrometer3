# SPM-002 — References in one unit, with exposure/gain/lamp snapshots, and an Avg that resets

- **ID:** SPM-002
- **Title:** References in one unit, with exposure/gain/lamp snapshots, and an Avg that resets
- **Status:** in_progress
- **Kind:** bug
- **Priority:** P0 — mixed units and stale references silently change every ratio.
- **Milestone:** T1
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #8, #12, #13; ideation §1.1 steps 3–4; UX-19 A4
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#8:** Acc mode mixes units. A dark captured in Acc is an N-frame sum but is subtracted per frame, dark is subtracted twice from white, and the T ratio grows with N/N_w (`src/pyspectrometer/modes/base.py:434-475`; `src/pyspectrometer/processing/reference_correction.py:23-24`).
- **#12:** references carry no exposure/gain/lamp snapshot; AE/AG keep running while references are set, and nothing warns or invalidates them when E or G change (`src/pyspectrometer/modes/measurement.py:52-67,176-212,237-241`).
- **#13:** Avg is a running mean since it was switched on and isn't reset when a reference is captured (`src/pyspectrometer/modes/base.py:410-420,455-464`).

## Scope

1. Every reference (dark, white) is stored as a per-frame mean plus N, E, G, lamp %, and time.
2. Dark is subtracted once from white and once from the sample, in the same unit.
3. Avg uses an explicit N, and resets on reference capture and on any E/G/lamp change.
4. AE/AG are locked while a reference is active; a reference whose E, G or lamp differs from the live settings is marked stale (warn, or refuse the ratio).

## Non-goals

Showing the reference strip on screen (SPM-041); finite-N statistics (SPM-010).

## Acceptance criteria

- [ ] Pytest: dark and white captured in Acc with N = 1, 8 and 32 give the same T for the same synthetic sample (±0.5 %).
- [ ] Pytest: changing E after setting the white reference marks it stale, and the ratio warns or is refused.
- [ ] Pytest: Avg restarts at n = 0 when a reference is captured and when E changes.
- [ ] Turning AE or AG on while a reference is active is refused or clears the reference, with a message.
- [ ] `ruff` clean, full `pytest` green.

## Verification procedure

Pytest with a fake camera backend (SPEC-5 method).

## Blockers

None for the code: the spectrometer peer is fixing it under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (host-tested, branch `improvements`, one commit per item `[SPEC-5 #n]`, verify checks in batches).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). In progress under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (spectrometer, host-tested on branch `improvements`).
