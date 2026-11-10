# SPM-014 — CR30 reading paired with the spectral one on the same patch

- **ID:** SPM-014
- **Title:** CR30 reading paired with the spectral one on the same patch
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — the CR30 is the owner's colour ground truth (target mean ΔE00 ≤ 2).
- **Milestone:** T3
- **Release:** Go port
- **Owner:** spectrometer
- **Sources:** UX-19 G7; ideation §5.1 step 7, decision 5; improvements #35
- **Dependencies:** [SPM-011](SPM-011-colorimetry-and-lens-readout.md), [SPM-064](SPM-064-go-easyrobot-reuse.md)
- **Updated:** 2026-11-10

## Problem

- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **G7** (major): the CR30 driver is reused (improvements #35) and a target is set (mean ΔE00 ≤ 2, max ≤ 4, [ideation §5.1](../research/2026-11-10-improvements-ideation.md)), but no step pairs a CR30 reading with a spectral one on the same patch.
- The Python app has no CR30 reader; the working driver is EasyRobot's Go one (`EasyRobot/cmd/spectrometer/internal/acquirer/cr30.go:185-200`, with a button-mode averaging bug, improvements #35).

## Scope

1. "Read CR30" inside the colour procedure: both readings stored under one patch id.
2. ΔE00 between them shown with the CR30's geometry and mode labelled (SCI/SCE, illuminant, observer).
3. A patch-set summary: mean and max ΔE00 against the target.

## Non-goals

A Python CR30 driver (product's reading: the Go driver is the one to reuse).

## Acceptance criteria

- [ ] With the CR30 connected, one tap stores both readings under one patch id.
- [ ] ΔE00 and the CR30's mode labels are shown; a ≥ 10-patch set reports mean and max ΔE00.
- [ ] Tests run against a recorded CR30 transcript (no device needed).

## Verification procedure

Transcript-based tests; the owner's colour checker on the rig.

## Blockers

SPM-011, SPM-064 (Go port, waits for the owner's go). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 13): the CR30 model, units, geometry and mode.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
