"""Shared helpers for building dark/white/measured raw overlay polylines."""

import numpy as np


def build_raw_overlays(
    measured: np.ndarray | None,
    dark: np.ndarray | None,
    white: np.ndarray | None,
    n_wavelengths: int,
) -> list[tuple[np.ndarray, tuple[int, int, int]]]:
    """Normalized (0-1, BGR) polylines for dark, white, and measured spectra.

    All three traces share a common max so their relative magnitudes are
    visually comparable.
    """
    if n_wavelengths == 0:
        return []

    spectra: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    if dark is not None:
        spectra.append((np.asarray(dark, dtype=np.float64)[:n_wavelengths], (40, 40, 40)))
    if white is not None:
        spectra.append((np.asarray(white, dtype=np.float64)[:n_wavelengths], (200, 120, 0)))
    if measured is not None:
        spectra.append((np.asarray(measured, dtype=np.float64)[:n_wavelengths], (0, 0, 200)))
    if not spectra:
        return []

    global_max = max(float(np.max(s[0])) for s in spectra)
    global_max = max(global_max, 1.0)
    return [
        (np.clip(arr / global_max, 0, 1).astype(np.float32), color)
        for arr, color in spectra
    ]
