# SPM-063 — UI surfaces: web UI first, a minimum framebuffer screen if wanted, and a CLI

- **ID:** SPM-063
- **Title:** UI surfaces: web UI first, a minimum framebuffer screen if wanted, and a CLI
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — decides whether the box stays usable without a phone.
- **Milestone:** T3
- **Release:** Go port
- **Owner:** spectrometer
- **Sources:** improvements #33; ideation §6 UI, decision 7; UX-19 §3
- **Dependencies:** [SPM-060](SPM-060-go-port-epic.md)
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#33:** UI needs a software rasteriser to `/dev/fb0` or DRM, evdev touch, optionally a web UI; touch targets are 22 px (≈ 2.4 mm); no modal Tk dialogs (`src/pyspectrometer/gui/control_bar.py:30-57`; `src/pyspectrometer/config.py:628-649`; `src/pyspectrometer/utils/dialog.py:4-75`).
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) §3: the job-by-surface table every choice must carry.

## Scope

Per [UX-19 §3](../../../_docs/roster/ux/UX-19-spectrometer.md) and [ideation §6](../research/2026-11-10-improvements-ideation.md):
1. **Web UI** (HTTP + WebSocket, canvas plot) covering every job in UX-19's table, including downloads per trace and a zip per session (G8).
2. **Minimum framebuffer surface** only if the owner wants the box usable alone: live spectrum with saturation, the reference strip, Dark/White/Sample/Save as four big targets, lamp, mode, drift check.
3. **CLI** for scripted and headless runs and golden-frame tests (`capture`, `calibrate`, `verify`, `trace`, `colour`, `cr30 read`, `record`).

## Non-goals

Calibration markers and colour views on the framebuffer.

## Acceptance criteria

- [ ] Every job in UX-19 §3's web column works from a phone browser.
- [ ] If the framebuffer is chosen: its minimum set works with the touch panel and no phone.
- [ ] The CLI runs a full Dark/White/Sample capture headless.

## Verification procedure

The owner's session from a phone and on the box; CLI tests.

## Blockers

SPM-060. The owner's go for building (O-008: "don't build anything" until he says so). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 14): web UI on the Pi yes/no (ideation decision 7).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
