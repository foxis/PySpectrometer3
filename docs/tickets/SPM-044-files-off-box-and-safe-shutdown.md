# SPM-044 — Get files off the box, and shut it down safely from the UI

- **ID:** SPM-044
- **Title:** Get files off the box, and shut it down safely from the UI
- **Status:** backlog
- **Kind:** feature
- **Priority:** P3 — the SD card holds every export; pulling power risks it.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** UX-19 G8, G10
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

[UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md): **G8** (minor; major if no web UI is built): exports land in `output/` on the SD card and nothing covers copying them to the Mac. **G10** (minor): no shutdown action in the UI (`setup-safe-shutdown.sh` exists, not reviewed).

## Scope

1. README: which share or `scp` path gets `output/` to the Mac (the web UI's download per trace and zip per session is the Go port's, SPM-063).
2. A "shut down" action: lamp off, config flushed, `poweroff`.

## Non-goals

A web server in the Python app.

## Acceptance criteria

- [ ] The README names the copy path and command.
- [ ] Shut down from the UI turns the lamp off, writes config and powers off.

## Verification procedure

The owner on the box.

## Blockers

None. Not scheduled yet.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Not started.
