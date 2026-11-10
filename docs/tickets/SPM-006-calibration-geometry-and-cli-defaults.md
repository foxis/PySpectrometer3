# SPM-006 — A calibration for another geometry is refused; CLI defaults no longer overwrite TOML

- **ID:** SPM-006
- **Title:** A calibration for another geometry is refused; CLI defaults no longer overwrite TOML
- **Status:** in_progress
- **Kind:** bug
- **Priority:** P1 — a stale calibration is applied silently and settings are lost on save.
- **Milestone:** T1
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #10, #11; ideation §2.5
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#11** (re-read by the integrator): the result of `load_calibration` is never read; on a geometry mismatch the app prints "uncalibrated" and still applies the old calibration. This matters for width changes; a height-only change leaves x → λ valid (`src/pyspectrometer/__main__.py:336-355`; `src/pyspectrometer/spectrometer.py:67,709`).
- **#10:** argparse defaults overwrite TOML settings: fullscreen, waterfall, monochrome and bit depth always come from the CLI, and `--width` forces 1280×720 against the OV9281's probable 1280×800 mode; the next `save_config` persists the overwritten values (`src/pyspectrometer/config.py:186-188,611-621`; `src/pyspectrometer/__main__.py:103-141`).

## Scope

1. A calibration whose width (or other x-affecting geometry) differs is not applied; the app shows "uncalibrated: geometry changed (old → new)".
2. CLI options override TOML only when given on the command line; unset options leave the TOML value.
3. `save_config` writes only what the user changed.

## Non-goals

Full geometry tagging and re-calibration prompts (SPM-022).

## Acceptance criteria

- [ ] Pytest: a calibration saved at 1280 px wide is refused at 640 px wide and kept at 1280×720 → 1280×800.
- [ ] Pytest: with `fullscreen = true` in TOML and no `--fullscreen` flag, the app runs fullscreen and a save keeps `true`.
- [ ] `--width` without `--height` no longer forces 720 rows.
- [ ] `ruff` clean, full `pytest` green.

## Verification procedure

Pytest (SPEC-5 method).

## Blockers

None for the code: the spectrometer peer is fixing it under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (host-tested, branch `improvements`, one commit per item `[SPEC-5 #n]`, verify checks in batches).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). In progress under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (spectrometer, host-tested on branch `improvements`).
