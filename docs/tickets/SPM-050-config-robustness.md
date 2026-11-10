# SPM-050 — Config saved atomically, malformed TOML handled, and the CSV viewer kept out of the main config

- **ID:** SPM-050
- **Title:** Config saved atomically, malformed TOML handled, and the CSV viewer kept out of the main config
- **Status:** backlog
- **Kind:** chore
- **Priority:** P2 — a power cut during save can corrupt the SD-card config and stop the app starting.
- **Milestone:** T4
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #38, #39
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#38:** non-atomic config save on an SD card, and a malformed TOML crashes startup (`src/pyspectrometer/config.py:95-96,174`).
- **#39:** the `--csv` viewer writes calibration and display presets into the main config (`src/pyspectrometer/csv_viewer/mode.py:613`).

## Scope

1. Write to a temp file, fsync, rename.
2. A malformed TOML starts the app on defaults with the error shown and the bad file kept aside.
3. The viewer writes nothing to the main config.

## Non-goals

The Go config format (SPM-060).

## Acceptance criteria

- [ ] Pytest: a save interrupted after the temp write leaves the old file intact.
- [ ] Pytest: a malformed TOML starts on defaults and reports the line.
- [ ] Pytest: running the viewer leaves the main config unchanged.

## Verification procedure

Pytest.

## Blockers

None. Not scheduled yet.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Not started.
