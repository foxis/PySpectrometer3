# SPM-003 — Measurement CSV saves raw counts plus explicit T and A columns

- **ID:** SPM-003
- **Title:** Measurement CSV saves raw counts plus explicit T and A columns
- **Status:** in_progress
- **Kind:** bug
- **Priority:** P0 — saved data is corrupted twice when it is reloaded.
- **Milestone:** T1
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** improvements #7; ideation §4 export
- **Dependencies:** none
- **Updated:** 2026-11-10

## Problem

[improvements.md](../analysis/improvements.md) #7: the Measurement CSV "Measured" column holds already-corrected values (A/4 with ABS on); Load+ and the CSV viewer then correct them a second time (`src/pyspectrometer/modes/measurement.py:274-280`; `src/pyspectrometer/spectrometer.py:356-360`; `src/pyspectrometer/export/csv_exporter.py:378-379`). The Raman and Colour Science modes already save raw values plus explicit columns.

## Scope

1. Measurement CSV columns: raw sample counts, dark, white, `T`, `A`, each labelled with its unit.
2. Load+ and the viewer read the raw column and recompute, never correcting a corrected value.
3. Files written before the fix are recognised (header) and loaded without a second correction, or refused with a message.

## Non-goals

The full metadata header and JSON sidecar (SPM-031).

## Acceptance criteria

- [ ] Pytest: save → Load+ → save again gives byte-identical numeric columns.
- [ ] Pytest: with ABS on, the saved `A` column equals −log₁₀ `T` and the raw column is unchanged by ABS.
- [ ] An old-format file loads without a second correction or is refused with the reason.
- [ ] `ruff` clean, full `pytest` green.

## Verification procedure

Pytest round-trip (SPEC-5 method).

## Blockers

None for the code: the spectrometer peer is fixing it under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (host-tested, branch `improvements`, one commit per item `[SPEC-5 #n]`, verify checks in batches).

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). In progress under [SPEC-5](../../../_docs/roster/tasks/SPEC-5-tier1-fixes.md) (spectrometer, host-tested on branch `improvements`).
