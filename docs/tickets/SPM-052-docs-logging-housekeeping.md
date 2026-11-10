# SPM-052 — Stale docs, logging instead of prints, and repo housekeeping

- **ID:** SPM-052
- **Title:** Stale docs, logging instead of prints, and repo housekeeping
- **Status:** backlog
- **Kind:** chore
- **Priority:** P3 — the docs describe behaviour the code doesn't have.
- **Milestone:** T4
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #43, #44
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#43:** stale README fit order, 0–1023 claim, I2C light control and shortcut table; stale `TESTING_STRATEGY`, `CODE_QUALITY_REPORT`, the AE and intensity docs; no `logging` (263 prints) (`README.md:47,86,180-191`; `docs/TESTING_STRATEGY.md:138-159`).
- **#44:** two lock files; ruff targets py310 while Python is ≥ 3.11; `experiments/` gitignored but tracked; 19 MB unused `raman/`; the overclock script disagrees with itself; a slider range doesn't match the config (`pyproject.toml:10,52`; `scripts/setup-performance.sh:36,55`; `src/pyspectrometer/gui/sliders.py:331-368`).

## Scope

1. README and docs corrected to the code after Tier 1 and 2.
2. `logging` with a level flag; user-facing messages go through the message line (SPM-041).
3. One lock file; ruff target py311; `experiments/` either tracked or ignored; `raman/` removed or documented (owner's call); the overclock script and slider range made consistent.

## Non-goals

Deleting the owner's data without asking.

## Acceptance criteria

- [ ] No README claim contradicts the code (checked per section).
- [ ] No bare `print` remains outside the CLI output paths.
- [ ] One lock file; ruff targets py311.

## Verification procedure

Review against the code; `ruff`.

## Blockers

None. Not scheduled yet; `raman/` removal needs the owner's yes.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Not started.
