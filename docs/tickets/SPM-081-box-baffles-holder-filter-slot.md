# SPM-081 — Box changes: baffles and aperture stop, camera holder at 20–22°, filter slot with an order-sorting long-pass

- **ID:** SPM-081
- **Title:** Box changes: baffles and aperture stop, camera holder at 20–22°, filter slot with an order-sorting long-pass
- **Status:** blocked
- **Kind:** hardware
- **Priority:** P2 — stray light caps the measurable OD; removing the IR-cut filter needs order sorting.
- **Milestone:** HW
- **Release:** Hardware
- **Owner:** owner
- **Sources:** improvements #46; ideation §7 grating, box changes 3–5, 7
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

- [Ideation §7](../research/2026-11-10-improvements-ideation.md): stray light from the printed box sets the OD ceiling (§3); second order overlaps above ~800 nm; with the IR-cut filter removed an order-sorting long-pass (450–500 nm cut-on) is needed (`mini-spectrometer-grating/index.md:49-59`, cited by improvements #46).

## Scope

1. Baffles and black flocking between slit, grating and camera lens; an aperture stop.
2. A camera holder at the measured 20–22° off the barrel axis.
3. A filter slot for order-sorting and long-pass checks.
4. Optionally a constant-current lamp driver (pairs with SPM-034).

## Non-goals

A new grating.

## Acceptance criteria

- [ ] The stray-light floor (SPM-012) measured before and after, and lower after.
- [ ] With the IR-cut removed and the long-pass in, no second-order Hg line appears above 800 nm.

## Verification procedure

The owner's bench measurements.

## Blockers

Purchases and printing are the owner's (no purchases made). Owner answers pending ([owner-pending](../../../_docs/roster/owner-pending-2026-11-10.md) items 8, 9): grating lines/mm and slit; the OV9281 module and whether its IR-cut is removable.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
