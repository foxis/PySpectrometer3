# SPM-083 — Reference channel: bifurcated fibre to a second ROI for lamp drift

- **ID:** SPM-083
- **Title:** Reference channel: bifurcated fibre to a second ROI for lamp drift
- **Status:** backlog
- **Kind:** hardware
- **Priority:** P3 — only needed if lamp drift limits repeatability.
- **Milestone:** Later
- **Release:** Later
- **Owner:** owner
- **Sources:** improvements #48; ideation §7 box change 6
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

[improvements.md](../analysis/improvements.md) **#48:** lamp drift between the white reference and the sample isn't tracked; a reference channel (bifurcated fibre and a second ROI) would track it (`portable-vis-spectrometer/index.md:437`).

## Scope

1. A bifurcated fibre to a second ROI on the sensor.
2. The second ROI's band mean recorded with every frame and used to correct lamp drift.

## Non-goals

Anything before SPM-010's re-seat numbers show drift matters.

## Acceptance criteria

- [ ] Drift correction lowers the white-to-white SD over 10 min (measured).

## Verification procedure

The owner's bench measurement.

## Blockers

Later: decided after SPM-010's repeatability numbers.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Not started.
