# SPM-061 — Pure-Go V4L2 raw capture with exposure and gain controls, gated by spikes S1–S3

- **ID:** SPM-061
- **Title:** Pure-Go V4L2 raw capture with exposure and gain controls, gated by spikes S1–S3
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — replaces picamera2/libcamera, the last native dependency.
- **Milestone:** T3
- **Release:** Go port
- **Owner:** spectrometer
- **Sources:** improvements #31; ideation §6 Camera
- **Dependencies:** [SPM-060](SPM-060-go-port-epic.md)
- **Updated:** 2026-11-10

## Problem

[improvements.md](../analysis/improvements.md) **#31:** capture goes through picamera2/libcamera (`src/pyspectrometer/capture/picamera.py:140-193`); go4vl needs cgo, so it's out (opencv-usage.md §4).

## Scope

1. Spikes S1–S3 first (from SPEC-1): sensor mode, raw Y10 capture from the unicam node, exposure latency through the sensor subdev.
2. Capture via `golang.org/x/sys/unix` ioctls; exposure and gain set and read back per frame.
3. Fallback if the subdev controls fight: `libcamera-vid` as a subprocess piping raw frames ([§6](../research/2026-11-10-improvements-ideation.md)).

## Non-goals

cgo bindings.

## Acceptance criteria

- [ ] S1–S3 results recorded (mode list, a raw frame, exposure latency in frames).
- [ ] Raw 10-bit frames at the chosen mode with exposure and gain applied and read back.

## Verification procedure

Spike reports, then a capture test on the rig.

## Blockers

SPM-060. The owner's go for building (O-008: "don't build anything" until he says so). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) items 9, 10): the OV9281 module, IR-cut and `v4l2-ctl --list-formats-ext` output; Pi OS, 32/64-bit, kernel and libcamera.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
