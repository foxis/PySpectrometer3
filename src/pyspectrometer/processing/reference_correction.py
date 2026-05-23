"""Reference spectrum correction (dark/white)."""

import numpy as np


def subtract_dark(intensity: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """Per-element dark subtraction, clipped to zero."""
    result = intensity.astype(np.float64) - np.asarray(dark, dtype=np.float64)
    return np.maximum(result, 0).astype(np.float32)


def apply_white_correction(
    intensity: np.ndarray,
    white: np.ndarray,
    dark: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize by white reference: ``intensity / (white - dark)``.

    Use when dark was already subtracted from *intensity* (e.g. Acc mode
    per-frame subtraction). Pass *dark* so the denominator is adjusted.
    """
    white_arr = np.asarray(white, dtype=np.float64)
    if dark is not None:
        white_arr = white_arr - np.asarray(dark, dtype=np.float64)
    white_arr = np.maximum(white_arr, 1e-10)
    result = intensity.astype(np.float64) / white_arr
    return np.clip(result, 0, 1).astype(np.float32)


def apply_dark_white_correction(
    intensity: np.ndarray,
    dark: np.ndarray | None,
    white: np.ndarray | None,
) -> np.ndarray:
    """Dark subtraction then white normalization: ``(S - D) / (W - D)``.

    For modes without accumulation, or with linear accumulation (avg).
    """
    result = intensity.astype(np.float32)

    if dark is not None:
        result = subtract_dark(result, dark)

    if white is not None:
        result = apply_white_correction(result, white, dark)

    return np.clip(result, 0, 1).astype(np.float32)
