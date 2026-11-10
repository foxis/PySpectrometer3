# SPM-066 — Mac rig link: raw frames or spectra over TCP with a control channel

- **ID:** SPM-066
- **Title:** Mac rig link: raw frames or spectra over TCP with a control channel
- **Status:** blocked
- **Kind:** feature
- **Priority:** P3 — the owner's second rig, "later".
- **Milestone:** T3
- **Release:** Go port
- **Owner:** spectrometer
- **Sources:** improvements #34; ideation §6 Mac rig
- **Dependencies:** [SPM-060](SPM-060-go-port-epic.md), [SPM-062](SPM-062-go-strip-extraction-single-producer.md)
- **Updated:** 2026-11-10

## Problem

[improvements.md](../analysis/improvements.md) **#34:** the Mac rig link streams 8-bit lossy MJPEG (`scripts/stream_camera.py:230-233`).

## Scope

1. Raw Gray16 frames or extracted spectra over TCP with a control channel (exposure, gain, lamp).
2. The same binary in "remote camera" mode; the same UI against it.

## Non-goals

Video streaming.

## Acceptance criteria

- [ ] Frames arrive lossless at full bit depth (checksum test).
- [ ] Exposure and gain set from the Mac are read back in the frame tags.

## Verification procedure

Loopback tests; the owner's Mac rig.

## Blockers

SPM-060, SPM-062. The owner's go for building (O-008: "don't build anything" until he says so). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 12): the Mac rig camera model, manual exposure, more than 8 bits.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
