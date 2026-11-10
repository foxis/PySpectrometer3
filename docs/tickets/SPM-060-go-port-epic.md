# SPM-060 — Epic: pure-Go port as one arm64 binary, in its own module

- **ID:** SPM-060
- **Title:** Epic: pure-Go port as one arm64 binary, in its own module
- **Status:** blocked
- **Kind:** epic
- **Priority:** P1 — the owner's stated goal; building OpenCV and gocv on the Pi is what stalled it.
- **Milestone:** T3
- **Release:** Go port
- **Owner:** spectrometer
- **Sources:** improvements #30; ideation §6, decisions 6–8; O-008
- **Dependencies:** [SPM-065](SPM-065-golden-frames-and-parity-tests.md)
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#30:** OpenCV in PySpectrometer3 is a GUI toolkit: 261 `cv2` calls, 194 drawing and 23 window/input; only rotation, Sobel and resize are image kernels (opencv-usage.md §1, §5). gocv is what stalled the EasyRobot attempt; even its serial-only CR30 path linked OpenCV (`EasyRobot/go.mod:16`).
- Owner (O-008): "I've been postponing this for unknown length of time simply because building opencv and gocv on rpi is cumbersome."

## Scope

Shape from [ideation §6](../research/2026-11-10-improvements-ideation.md):
1. Pure Go, `CGO_ENABLED=0`, one arm64 binary for the Pi Zero 2 W.
2. Its own Go module inside EasyRobot (no gocv in the dependency graph), next to the reused packages (SPM-064).
3. Config: TOML for continuity (a library download needing approval) or JSON via the EasyRobot marshallers; atomic writes either way.
4. Tier 1 and 2 behaviour as requirements; parity checked by golden frames (SPM-065).
Children: SPM-061 (camera), SPM-062 (extraction and producer), SPM-063 (UI surfaces), SPM-064 (EasyRobot reuse), SPM-065 (golden frames), SPM-066 (Mac rig link), SPM-014 (CR30 pairing).

## Non-goals

Building anything before the owner's go.

## Acceptance criteria

- [ ] `CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build` produces one binary with no OpenCV, gocv or libcamera dependency (`go list -deps` checked).
- [ ] The binary passes SPM-065's golden-frame parity tests.
- [ ] The owner runs it on the box for one session of each use case.

## Verification procedure

Build and dependency check; parity tests; the owner's session on the rig.

## Blockers

The owner's go for building (O-008: "don't build anything" until he says so). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 14): web UI on the Pi yes/no, config format, standalone module or inside EasyRobot.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
