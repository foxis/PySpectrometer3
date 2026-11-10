"""Extremum detection: re-export from peak_detection, add reference helpers."""

from __future__ import annotations

import numpy as np

from ...data.reference_spectra import REFERENCE_WL_MAX, REFERENCE_WL_MIN

from ..peak_detection import DEFAULT_MAX_EXTREMUMS, extract_extremums
from ...core.spectrum import Extremum

DEFAULT_MAX_COUNT = DEFAULT_MAX_EXTREMUMS


def extract(
    intensity,
    positions,
    *,
    position_px=None,
    max_count=DEFAULT_MAX_COUNT,
) -> list[Extremum]:
    """Thin wrapper: use peak_detection extract_extremums."""
    return extract_extremums(
        intensity,
        positions,
        position_px=position_px,
        max_count=max_count,
    )


def from_known_lines(
    wavelengths: list[float],
    intensities: list[float],
) -> list[Extremum]:
    """Build Extremum list from known spectral lines (reference)."""
    if not wavelengths or not intensities:
        return []
    max_int = max(intensities) if intensities else 1.0
    result: list[Extremum] = []
    for i, (wl, inten) in enumerate(zip(wavelengths, intensities)):
        h_norm = inten / max_int if max_int > 0 else 0.5
        result.append(
            Extremum(
                index=i,
                position=float(wl),
                position_px=None,
                height=h_norm,
                width=5.0,
                is_dip=False,
            )
        )
    return result


def refine_index(signal: np.ndarray, index: int, is_dip: bool = False) -> float:
    """Sub-sample position of a peak (or dip) found at integer *index*.

    Three-point fit around the sample: a parabola on log intensity for positive
    peaks (exact for a Gaussian line), a plain parabola otherwise. The offset is
    limited to ±0.5 sample, so a fit never moves the feature to a neighbour.
    """
    y = np.asarray(signal, dtype=np.float64)
    i = int(index)
    if i <= 0 or i >= y.size - 1:
        return float(i)
    a, b, c = (-y[i - 1 : i + 2]) if is_dip else y[i - 1 : i + 2]
    if not is_dip and min(a, b, c) > 0:
        a, b, c = np.log(a), np.log(b), np.log(c)
    denom = a - 2.0 * b + c
    if denom >= 0:  # not a local maximum of the fitted curve
        return float(i)
    offset = 0.5 * (a - c) / denom
    return float(i + max(-0.5, min(0.5, offset)))


def valid_positions(wavelengths: np.ndarray | None, n: int) -> np.ndarray:
    """Valid monotonic wavelength positions or linear default range."""
    if wavelengths is None or len(wavelengths) < 2:
        return np.linspace(REFERENCE_WL_MIN, REFERENCE_WL_MAX, n)
    wl = np.asarray(wavelengths)
    if wl.size != n:
        return np.linspace(REFERENCE_WL_MIN, REFERENCE_WL_MAX, n)
    ok = bool(np.all(np.diff(wl) > 0) and 200 < wl.min() < wl.max() < 1200)
    return wl if ok else np.linspace(REFERENCE_WL_MIN, REFERENCE_WL_MAX, n)
