# SPM-064 — Reuse from EasyRobot: CR30 driver, marshallers, config and proto; port extraction, calibration and peaks

- **ID:** SPM-064
- **Title:** Reuse from EasyRobot: CR30 driver, marshallers, config and proto; port extraction, calibration and peaks
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — reuses what works and drops what stalled the earlier attempt.
- **Milestone:** T3
- **Release:** Go port
- **Owner:** spectrometer
- **Sources:** improvements #35; ideation §6 Module location, Reuse; prior-art-easyrobot.md §10
- **Dependencies:** [SPM-060](SPM-060-go-port-epic.md)
- **Updated:** 2026-11-10

## Problem

[improvements.md](../analysis/improvements.md) **#35:** EasyRobot has a CR30 driver (with a button-mode averaging bug, `EasyRobot/cmd/spectrometer/internal/acquirer/cr30.go:185-200`), marshallers, a config loader/saver, and a measurement/config proto; its gocv code, contour detector, Catmull-Rom calibration and SG filter (misaligned window, `EasyRobot/x/math/filter/savgol/savgol.go:72,79`) should be dropped.

## Scope

1. Move the CR30 driver from `cmd/spectrometer/internal/acquirer` to a shared `x/devices/cr30`, fixing the button-mode averaging bug.
2. Reuse the marshallers, the config loader/saver and the proto (extended with the SPM-002/SPM-031 fields).
3. Port PySpectrometer3's extraction, calibration and peak finding (after Tier 1), checked against golden vectors.
4. Drop the gocv code, contour detector, Catmull-Rom calibration and SG filter.

## Non-goals

Changes to EasyRobot outside the moved packages.

## Acceptance criteria

- [ ] `x/devices/cr30` builds with `CGO_ENABLED=0`; the averaging fix has a test from a recorded transcript.
- [ ] The ported functions match golden vectors (SPM-065).
- [ ] No dropped package is imported by the new module.

## Verification procedure

Go tests; `go list -deps`.

## Blockers

SPM-060. The owner's go for building (O-008: "don't build anything" until he says so).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
