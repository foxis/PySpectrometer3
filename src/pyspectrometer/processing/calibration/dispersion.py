"""Pixel → wavelength dispersion fit, shared by calibration and auto-calibration.

Models:

- ``poly2`` (default): centred polynomial λ = a + b·u + c·u², u = (x − x̄)/s. Right for a
  grating, whose map is near-linear with a small quadratic term (lens, geometry).
- ``cauchy``: inverse Cauchy 1/λ² = poly₂(x), the prism dispersion family.

Every fitted axis must be strictly monotonic over the whole sensor; otherwise PCHIP inside
the calibration points and linear slope extrapolation outside are used.
"""

from __future__ import annotations

import numpy as np

try:
    from scipy.interpolate import PchipInterpolator

    _PCHIP_AVAILABLE = True
except ImportError:
    _PCHIP_AVAILABLE = False

FIT_MODELS = ("poly2", "cauchy")
DEFAULT_FIT_MODEL = "poly2"

MODEL_LABELS = {
    "poly2": "Polynomial deg 2 (grating)",
    "cauchy": "Cauchy (prism)",
    "pchip": "PCHIP interpolation",
    "linear": "Linear interpolation",
}


def fit_dispersion(
    pixels: np.ndarray,
    wavelengths: np.ndarray,
    n_pixels: int,
    model: str = DEFAULT_FIT_MODEL,
) -> tuple[np.ndarray, str]:
    """Fit calibration points and evaluate over pixels 0..n_pixels-1.

    Returns ``(wavelength per pixel, method used)``; the method is *model* unless the
    fit was not strictly monotonic or there were too few points.
    """
    if model not in FIT_MODELS:
        raise ValueError(f"Unknown fit model {model!r}; expected one of {FIT_MODELS}")
    order = np.argsort(np.asarray(pixels, dtype=np.float64))
    px = np.asarray(pixels, dtype=np.float64)[order]
    wl = np.asarray(wavelengths, dtype=np.float64)[order]

    d_wl = np.diff(wl)
    if len(px) >= 2 and (np.any(d_wl == 0) or (np.any(d_wl > 0) and np.any(d_wl < 0))):
        print("Cal points not strictly monotonic; using linear interpolation.")
        return np.interp(np.arange(n_pixels, dtype=np.float64), px, wl), "linear"
    if len(px) < 3:
        return linear_extrapolated(px, wl, n_pixels), "linear"

    grid = np.arange(n_pixels, dtype=np.float64)
    full = _centred_poly2(px, wl, grid) if model == "poly2" else _inverse_cauchy(px, wl, grid)
    if full is not None:
        bad = first_monotonicity_violation(full)
        if bad is None:
            return full, model
        print(
            f"{MODEL_LABELS[model]} fit is not strictly monotonic at pixel {bad}->{bad + 1}: "
            f"wl={float(full[bad]):.3f} nm -> {float(full[bad + 1]):.3f} nm "
            "(steps must keep one sign and stay > 1/4 of the median step); "
            "falling back to interpolation."
        )
    return _interpolated(px, wl, n_pixels)


def fit_cal_points(
    cal_points: list[tuple[int, float]],
    n_pixels: int,
    model: str = DEFAULT_FIT_MODEL,
) -> np.ndarray:
    """``fit_dispersion`` for ``(pixel, wavelength)`` pairs; wavelength array only."""
    px = np.array([p for p, _ in cal_points], dtype=np.float64)
    wl = np.array([w for _, w in cal_points], dtype=np.float64)
    return fit_dispersion(px, wl, n_pixels, model)[0]


def first_monotonicity_violation(values: np.ndarray) -> int | None:
    """Index of the first step that breaks strict monotonicity, else None.

    Every step must have the sign of the median step and exceed a quarter of the median
    step's size: a fixed nm tolerance either passes a turning axis (when it exceeds the
    dispersion) or fails real data (when it is tiny).
    """
    d = np.diff(np.asarray(values, dtype=np.float64))
    if d.size == 0:
        return None
    median = float(np.median(d))
    if median == 0.0:
        return 0
    bad = np.flatnonzero(d * np.sign(median) <= 0.25 * abs(median))
    return int(bad[0]) if bad.size else None


def linear_extrapolated(px: np.ndarray, wl: np.ndarray, n_pixels: int) -> np.ndarray:
    """Linear interpolation inside the points, end-segment slope outside."""
    grid = np.arange(n_pixels, dtype=np.float64)
    out = np.interp(grid, px, wl)
    if len(px) < 2:
        return out
    slope_lo = (wl[1] - wl[0]) / (px[1] - px[0]) if px[1] != px[0] else 0.0
    slope_hi = (wl[-1] - wl[-2]) / (px[-1] - px[-2]) if px[-1] != px[-2] else 0.0
    lo, hi = grid < px[0], grid > px[-1]
    out[lo] = wl[0] + (grid[lo] - px[0]) * slope_lo
    out[hi] = wl[-1] + (grid[hi] - px[-1]) * slope_hi
    return out


def _centred_poly2(px: np.ndarray, wl: np.ndarray, grid: np.ndarray) -> np.ndarray | None:
    centre = float(np.mean(px))
    scale = float(np.ptp(px)) / 2.0 or 1.0
    try:
        coeffs = np.polyfit((px - centre) / scale, wl, min(2, len(px) - 1))
    except np.linalg.LinAlgError:
        return None
    return np.polyval(coeffs, (grid - centre) / scale)


def _inverse_cauchy(px: np.ndarray, wl: np.ndarray, grid: np.ndarray) -> np.ndarray | None:
    inv_wl_sq = 1.0 / ((wl * 1e-3) ** 2)  # µm⁻²
    try:
        coeffs = np.polyfit(px, inv_wl_sq, min(2, len(px) - 1))
    except np.linalg.LinAlgError:
        return None
    pred = np.polyval(coeffs, grid)
    if np.any(pred <= 1e-12):
        print("Cauchy fit produced non-positive values; falling back to interpolation.")
        return None
    return 1000.0 / np.sqrt(pred)


def _interpolated(px: np.ndarray, wl: np.ndarray, n_pixels: int) -> tuple[np.ndarray, str]:
    out = linear_extrapolated(px, wl, n_pixels)
    if _PCHIP_AVAILABLE and len(px) >= 3:
        grid = np.arange(n_pixels, dtype=np.float64)
        inside = (grid >= px[0]) & (grid <= px[-1])
        candidate = out.copy()
        candidate[inside] = PchipInterpolator(px, wl, extrapolate=False)(grid[inside])
        if first_monotonicity_violation(candidate) is None:
            return candidate, "pchip"
    return out, "linear"
