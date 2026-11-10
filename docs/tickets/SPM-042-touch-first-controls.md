# SPM-042 — Touch-first controls: larger labelled targets, no Tk dialogs, keyboard wired or removed

- **ID:** SPM-042
- **Title:** Touch-first controls: larger labelled targets, no Tk dialogs, keyboard wired or removed
- **Status:** blocked
- **Kind:** feature
- **Priority:** P2 — 2.4 mm icon buttons and keyboard-only dialogs on a touch-only box.
- **Milestone:** T2
- **Release:** Python app
- **Owner:** spectrometer
- **Sources:** UX-19 A8, A9, A11; improvements #33 (Python part), #37
- **Dependencies:** [SPM-031](SPM-031-reproducibility-metadata-and-export.md)
- **Updated:** 2026-11-10

## Problem

- [UX-19](../../../_docs/roster/ux/UX-19-spectrometer.md) **A8** (major): ~22 px (≈ 2.4 mm, SPEC-1's inference from pixel density) icon-only buttons, 30–40 per mode, 10 px marker grab radius, hover-only hints. **A9** (major): Tk dialogs on Save, SVG, PDF and Load+ need a keyboard and block the render loop (`utils/dialog.py:4-75`). **A11** (minor): README and `--help` list keys that never fire.
- [improvements.md](../analysis/improvements.md) **#37:** no button callbacks are registered for keys and `input/keyboard.py` is dead code (`src/pyspectrometer/gui/control_bar.py:165-171,402-411`).

## Scope

1. Fewer, labelled targets ≥ 7 mm, paged per task (capture / references / view / file).
2. Saves auto-named (timestamp + ms + mode + procedure, SPM-031); the label can be added later or picked from recent labels; no modal Tk dialog in the render loop; file picking goes through the trace list (SPM-032).
3. Keyboard shortcuts wired, or the README and `--help` key tables removed.

## Non-goals

The Go UI (SPM-063).

## Acceptance criteria

- [ ] No mode opens a Tk dialog during measurement.
- [ ] Every control on screen has a label and a target of at least 7 mm on the 3.5" panel.
- [ ] Each key listed in the help works, or the list is gone.

## Verification procedure

The owner's walk-through on the box.

## Blockers

SPM-031.

## Implementation evidence

## Log

- 2026-11-10: Proposed by product from SPEC-1's improvement list, ideation's SPEC-2 note and ux's UX-19 (task SPEC-4-product, Leader msg m-31eac0abcd56). Blocked: see Blockers.
