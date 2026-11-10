# SPM-005 — Camera backends apply and record the exposure and gain they report

- **ID:** SPM-005
- **Title:** Camera backends apply and record the exposure and gain they report
- **Status:** in_progress
- **Kind:** bug
- **Priority:** P0 — reported exposure and gain are not what the sensor used, so references and metadata lie.
- **Milestone:** T1
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #4, #15; ideation §1.1 step 1
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

From [improvements.md](../analysis/improvements.md):
- **#4** (re-read by the integrator): Picamera2 sends only `AnalogueGain` at start, so the reported 10 ms isn't the real exposure, and libcamera AEC may keep running (inference). The OpenCV backend sends `CAP_PROP_EXPOSURE = −5` (≈ 31 ms) while reporting 10,000 µs, and `_probe_gain` restores the camera's own gain, so the configured gain is never applied but the UI and CSV report it (`src/pyspectrometer/capture/picamera.py:27,66,135-136,190-192`; `src/pyspectrometer/capture/opencv.py:19,98,169,236-240,276-286`).
- **#15:** the OpenCV backend sends exposure as log2(seconds), a Windows-only convention, to every backend, which likely breaks exposure control on the Linux and Mac rigs (inference); black-frame rejection also blocks dark capture on 8-bit cameras (`src/pyspectrometer/capture/opencv.py:62-64,137-142,400-411`).

## Scope

1. Picamera2: `AeEnable=False`, `ExposureTime` and the configured gain set at start; the values actually used are read from frame metadata.
2. OpenCV: the exposure convention per platform/backend; the configured gain applied; readback recorded.
3. The UI, CSV and references record the values the camera reported back, not the requested ones.
4. Dark capture works on 8-bit cameras.

## Non-goals

Saturation-driven auto-exposure (SPM-030); Go capture (SPM-061).

## Acceptance criteria

- [ ] Pytest with mocked Picamera2/OpenCV backends: the controls sent at start include AE off, exposure and gain; recorded values come from the mock's readback.
- [ ] Pytest: a mocked 8-bit dark frame is accepted as a dark.
- [ ] **Rig check (owner, pending):** on the Pi, the frame metadata's `ExposureTime` equals the set value; on the Mac rig, changing exposure changes the image brightness.
- [ ] `ruff` clean, full `pytest` green.

## Verification procedure

Mocked-backend pytest now; the rig check in the owner's evening session.

## Blockers

None for the code: the spectrometer peer is fixing it under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (host-tested, branch `improvements`, one commit per item `[SPEC-5 #n]`, verify checks in batches). The rig check needs the owner's answers on the camera module and modes, Pi OS/libcamera and the Mac rig camera ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) items 9, 10, 12).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). In progress under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (spectrometer, host-tested on branch `improvements`).
