# SPM-034 — Lamp at DC or ≥ 20 kHz PWM, logged with references, off on exit, controllable in calibration mode

- **ID:** SPM-034
- **Title:** Lamp at DC or ≥ 20 kHz PWM, logged with references, off on exit, controllable in calibration mode
- **Status:** blocked
- **Kind:** feature
- **Priority:** P1 — 3 kHz software PWM beats with short exposures; the lamp can't be switched on while calibrating.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #28; ideation §1.1 step 1; UX-19 A3, A14
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

- [improvements.md](../analysis/improvements.md) **#28:** the lamp runs on 3 kHz software PWM on GPIO22, isn't logged with references, and isn't switched off on exit (`src/pyspectrometer/hardware/led.py:18-19,220-239`; `src/pyspectrometer/spectrometer.py:788-795`).
- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **A3** (major): no Lamp button in calibration mode, only the `led on` CLI. **A14** (minor): Quit leaves the lamp on.

## Scope

1. The lamp at DC (on/off) or hardware PWM ≥ 20 kHz.
2. Lamp state and % recorded with every reference and trace.
3. Lamp off on exit, including on errors.
4. A Lamp button in calibration mode.

## Non-goals

A constant-current driver board (hardware; SPM-081 if the owner wants one).

## Acceptance criteria

- [ ] Pytest with a fake GPIO: no software PWM below 20 kHz is used; exit (normal or exception) switches the lamp off.
- [ ] References and traces record lamp state and %.
- [ ] Calibration mode has a Lamp button.
- [ ] **Rig (owner):** no beat pattern in short exposures with the lamp on.

## Verification procedure

Pytest with a fake GPIO; the owner's rig check.

## Blockers

Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) item 10): Pi OS version and what is on GPIO22 (which PWM peripheral or driver is usable).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
