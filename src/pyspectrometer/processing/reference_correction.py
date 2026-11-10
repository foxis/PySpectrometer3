"""Reference spectrum correction (dark/white).

Values are never clipped here: noise around zero must average out for dense
filters, and T > 1 is real (a lens concentrating light, fluorescence). Clip only
when drawing.
"""

import numpy as np

# Smallest white − dark (0–1 frame units, ≈ one 10-bit count) that carries a reference
# signal. Below it the ratio is undefined and reported as 0.
MIN_REFERENCE_SIGNAL = 1e-3


def subtract_dark(intensity: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """Per-element dark subtraction (unclipped)."""
    result = intensity.astype(np.float64) - np.asarray(dark, dtype=np.float64)
    return result.astype(np.float32)


def apply_white_correction(
    intensity: np.ndarray,
    white: np.ndarray,
    dark: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize by white reference: ``intensity / (white - dark)``.

    Use when dark was already subtracted from *intensity*. Pass *dark* so the
    denominator is adjusted. Pixels where the reference has no signal
    (``white - dark <= MIN_REFERENCE_SIGNAL``) are 0.
    """
    denom = np.asarray(white, dtype=np.float64)
    if dark is not None:
        denom = denom - np.asarray(dark, dtype=np.float64)
    numer = intensity.astype(np.float64)
    result = np.zeros_like(numer)
    valid = denom > MIN_REFERENCE_SIGNAL
    result[valid] = numer[valid] / denom[valid]
    return result.astype(np.float32)


def apply_dark_white_correction(
    intensity: np.ndarray,
    dark: np.ndarray | None,
    white: np.ndarray | None,
) -> np.ndarray:
    """Dark subtraction then white normalization: ``(S - D) / (W - D)``."""
    result = intensity.astype(np.float32)

    if dark is not None:
        result = subtract_dark(result, dark)

    if white is not None:
        result = apply_white_correction(result, white, dark)

    return result.astype(np.float32)


def transmittance_and_absorbance(
    measured: np.ndarray,
    dark: np.ndarray | None,
    white: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pixel T = (S − D)/(W − D), A = −log10(T) and the mask of pixels with a reference.

    T is unclipped (T > 1 gives A < 0). A uses a 1e-10 floor on T only to stay finite.
    Pixels where ``white - dark <= MIN_REFERENCE_SIGNAL`` have no reference: T = 0 and
    ``valid`` is False there.
    """
    n = min(len(measured), len(white))
    s = np.asarray(measured[:n], dtype=np.float64)
    w = np.asarray(white[:n], dtype=np.float64)
    d = None if dark is None else np.asarray(dark[:n], dtype=np.float64)
    t = apply_dark_white_correction(s, d, w).astype(np.float64)
    valid = (w - (d if d is not None else 0.0)) > MIN_REFERENCE_SIGNAL
    a = -np.log10(np.maximum(t, 1e-10))
    return t, a, valid
