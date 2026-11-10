"""Standalone wavelength calibration.

Accepts measured spectrum (pixels, intensity) and reference SPD (nm, intensity).
Returns calibration points (measured sub-pixel position, wavelength). No CSV, no
reference data import. Measured features are found on a smoothed spectrum and kept only
above a noise-based SNR; calibrate_spectrum_anchors matches them to reference features.
An axis that fails validation (too few lines, narrow span, unexplained strong features,
no resemblance to the reference) is refused with a message instead of being returned.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import peak_prominences, peak_widths

from ..data.reference_spectra import REFERENCE_WL_MAX, REFERENCE_WL_MIN
from .calibration import calibrate_spectrum_anchors, extract
from .calibration.dispersion import fit_dispersion
from .calibration.extremum import refine_index, valid_positions

# Noise gate for measured spectra (see smooth_with_noise). A feature must stand
# MIN_FEATURE_SNR noise sigmas above its surroundings; fewer than MIN_FEATURES such
# features means the capture is too noisy to match reliably.
SMOOTH_SIGMA_PX = 1.5
NOMINAL_NM_PER_PX = 0.3
MIN_FEATURE_SNR = 8.0
MIN_FEATURES = 4


def smooth_with_noise(signal: np.ndarray, sigma_px: float = SMOOTH_SIGMA_PX) -> tuple[np.ndarray, float]:
    """Gaussian-smoothed signal and its noise sigma.

    The raw per-pixel noise is estimated robustly from first differences (MAD; lines are
    smooth on the pixel scale, noise is not) and scaled by the kernel's noise gain.
    Symmetric smoothing keeps line centres in place.
    """
    d = np.diff(signal)
    raw_sigma = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2.0)
    if sigma_px <= 0:
        return np.asarray(signal, dtype=np.float64), raw_sigma
    half = max(1, int(round(4 * sigma_px)))
    x = np.arange(-half, half + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_px) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(signal, half, mode="reflect")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed, raw_sigma * float(np.sqrt(np.sum(kernel**2)))


def _prominence(signal: np.ndarray, index: int, is_dip: bool) -> float:
    y = -signal if is_dip else signal
    return float(peak_prominences(y, [int(index)])[0][0])


# Axis acceptance: matched lines must span this fraction of the sensor, and this fraction
# of the strongest measured features must land within EXPLAIN_TOL_NM of a reference feature.
MIN_SPAN_FRACTION = 0.25
MIN_EXPLAINED_FRACTION = 0.75
# Pearson correlation between the measured spectrum and the reference drawn through the
# fitted axis. Lenient on purpose: real line widths and sensor response lower it on a
# correct axis; a wrong match drops it far further.
MIN_SHAPE_CORRELATION = 0.5
EXPLAIN_TOL_NM = 2.0
_STRONGEST_FEATURES = 8
# Search half-window (nm) when re-centring a matched line on the broadened reference.
BLEND_NM = 3.0


def _is_line_source(spd: np.ndarray) -> bool:
    """Emission lines on a dark background (Hg, Ne, lasers): baseline near zero."""
    peak = float(np.max(spd))
    return peak > 0 and float(np.median(spd)) < 0.02 * peak


def _axis_problem(
    points: list[tuple[float, float]],
    n_pixels: int,
    meas_px: np.ndarray,
    meas_is_dip: np.ndarray,
    ref_wl: np.ndarray,
    ref_is_dip: np.ndarray,
    measured: np.ndarray,
    ref_grid: np.ndarray,
    ref_spd: np.ndarray,
) -> str | None:
    """Why the axis implied by *points* can't be trusted, or None if it can.

    A wrong match still fits a smooth curve; what it can't do is (a) explain the other
    strong measured features, or (b) make the reference spectrum, drawn through the axis
    into pixels, look like the measured one. ``meas_px`` is ordered by sharpness.
    """
    if len(points) < MIN_FEATURES:
        return f"only {len(points)} lines matched (need {MIN_FEATURES})"
    px = np.array([p for p, _ in points], dtype=np.float64)
    wl = np.array([w for _, w in points], dtype=np.float64)
    span = float(px.max() - px.min()) / max(n_pixels - 1, 1)
    if span < MIN_SPAN_FRACTION:
        return f"matched lines cover only {100 * span:.0f} % of the sensor"
    axis, method = fit_dispersion(px, wl, n_pixels, "poly2")
    if method != "poly2":
        return "matched lines are not consistent with a smooth wavelength axis"
    grid = np.arange(n_pixels, dtype=np.float64)
    inside = (axis >= ref_grid[0]) & (axis <= ref_grid[-1])
    if np.count_nonzero(inside) > 10:
        corr = float(np.corrcoef(measured[inside], np.interp(axis[inside], ref_grid, ref_spd))[0, 1])
        if not corr >= MIN_SHAPE_CORRELATION:
            return (
                f"the reference drawn through the fitted axis does not resemble the measured "
                f"spectrum (correlation {corr:.2f} < {MIN_SHAPE_CORRELATION:.2f})"
            )
    considered = explained = 0
    for p, is_dip in list(zip(meas_px, meas_is_dip))[:_STRONGEST_FEATURES]:
        lam = float(np.interp(p, grid, axis))
        same = ref_wl[ref_is_dip == is_dip]
        if same.size == 0 or not (same.min() - EXPLAIN_TOL_NM <= lam <= same.max() + EXPLAIN_TOL_NM):
            continue
        considered += 1
        explained += int(float(np.min(np.abs(same - lam))) <= EXPLAIN_TOL_NM)
    if considered and explained < MIN_EXPLAINED_FRACTION * considered:
        return (
            f"the fitted axis explains only {explained} of {considered} strong measured "
            "features (likely a wrong match)"
        )
    return None


def calibrate(
    measured_intensity: np.ndarray,
    reference_wl: np.ndarray,
    reference_intensity: np.ndarray,
    *,
    max_extremums: int = 30,
) -> list[tuple[float, float]]:
    """Calibrate pixels to wavelengths from measured and reference spectra.

    Standalone: pass measured intensity (per pixel) and reference SPD (nm, intensity).
    Uses SPD-based peak/dip matching (calibrate_spectrum_anchors) on noise-gated,
    sub-pixel features; returns [] (with a printed reason) when the signal is too noisy
    or the resulting axis can't be validated.

    Args:
        measured_intensity: Intensity per pixel (0..n-1)
        reference_wl: Reference wavelengths (nm)
        reference_intensity: Reference SPD at those wavelengths
        max_extremums: Max peaks/dips for feature extraction

    Returns:
        List of (pixel, wavelength) calibration points, or [] on failure
    """
    n = len(measured_intensity)
    if n < 10 or len(reference_wl) < 4:
        return []

    ref_wl = np.asarray(reference_wl, dtype=np.float64)
    ref_int = np.asarray(reference_intensity, dtype=np.float64)
    if ref_wl.size != ref_int.size or ref_wl.size < 4:
        return []

    # Reference on a 0.25 nm grid, smoothed like the measured spectrum (at a nominal
    # 0.3 nm/px), so lines the measured spectrum blends (Hg 577/579) blend the same way.
    wl_ref = np.linspace(REFERENCE_WL_MIN, REFERENCE_WL_MAX, 1921)
    ref_step = float(wl_ref[1] - wl_ref[0])
    ref_spd, _ = smooth_with_noise(
        np.interp(wl_ref, ref_wl, ref_int), SMOOTH_SIGMA_PX * NOMINAL_NM_PER_PX / ref_step
    )
    pos = valid_positions(None, n)

    # Noise gate: smooth, then keep only measured features well above the noise floor, so
    # noise spikes never outrank real lines and a too-noisy capture is refused instead of
    # producing a wrong axis.
    raw = np.asarray(measured_intensity, dtype=np.float64)
    smoothed, noise = smooth_with_noise(raw)
    meas = [
        e
        for e in extract(smoothed, pos, position_px=np.arange(n, dtype=np.intp), max_count=n)
        if e.position_px is not None and _prominence(smoothed, e.index, e.is_dip) >= MIN_FEATURE_SNR * noise
    ]
    if len(meas) < MIN_FEATURES:
        peak = float(np.max(smoothed) - np.median(smoothed)) or 1.0
        print(
            f"[CAL] Auto-calibration refused: signal too noisy ({len(meas)} features above "
            f"SNR {MIN_FEATURE_SNR:.0f}, noise {100 * noise / peak:.2f} % of peak after smoothing). "
            "Average more frames (Avg) or raise exposure."
        )
        return []
    meas.sort(key=lambda e: -abs(e.height) / max(e.width, 1e-9))
    ref_ext = extract(ref_spd, wl_ref, position_px=None, max_count=max_extremums)
    if _is_line_source(ref_spd):
        # Minima between emission lines are not physical features; never match on them.
        meas = [e for e in meas if not e.is_dip]
        ref_ext = [e for e in ref_ext if not e.is_dip]
    meas = meas[:max_extremums]

    # Sub-pixel feature positions: measured in pixels, reference on the uniform wl_ref grid.
    meas_px = np.array(
        [refine_index(smoothed, e.position_px, e.is_dip) for e in meas], dtype=np.float64
    )
    meas_int = np.array([abs(e.height) for e in meas], dtype=np.float64)
    meas_is_dip = np.array([e.is_dip for e in meas], dtype=bool)
    step = float(wl_ref[1] - wl_ref[0])
    ref_feat_wl = np.array(
        [wl_ref[0] + step * refine_index(ref_spd, e.index, e.is_dip) for e in ref_ext],
        dtype=np.float64,
    )
    ref_int_arr = np.array([abs(e.height) for e in ref_ext], dtype=np.float64)
    ref_is_dip = np.array([e.is_dip for e in ref_ext], dtype=bool)

    points: list[tuple[float, float]] = []
    if len(meas_px) >= 2 and len(ref_feat_wl) >= 2:
        result = calibrate_spectrum_anchors(
            n,
            meas_pixels=meas_px,
            meas_is_dip=meas_is_dip,
            meas_intensities=meas_int,
            ref_feat_wl=ref_feat_wl,
            ref_feat_is_dip=ref_is_dip,
            ref_feat_intensities=ref_int_arr,
        )
        if result is not None and len(result.cal_points) >= 4:
            points = [(float(p), float(w)) for p, w in result.cal_points]
            points = _recentre_at_measured_resolution(points, n, smoothed, wl_ref, ref_spd)
    problem = _axis_problem(
        points, n, meas_px, meas_is_dip, ref_feat_wl, ref_is_dip, smoothed, wl_ref, ref_spd
    )
    if problem is not None:
        print(f"[CAL] Auto-calibration refused: {problem}. Check the lamp/reference choice, "
              "average more frames (Avg) or raise exposure.")
        return []
    return points


def _recentre_at_measured_resolution(
    points: list[tuple[float, float]],
    n_pixels: int,
    measured: np.ndarray,
    ref_grid: np.ndarray,
    ref_spd: np.ndarray,
) -> list[tuple[float, float]]:
    """Settle each matched peak on the right reference maximum at the instrument's resolution.

    Close lines (Hg 576.96/579.07) are a trap: the measured spectrum may show them as one
    peak sitting on either line, and first-pass matching picks whichever was nearer a rough
    prediction. Here the reference is broadened to the instrument's line width (median over
    matched peaks of √(FWHM_measured² − FWHM_reference²)), and each peak takes the
    reference maximum within ``BLEND_NM`` that is nearest to where the *other* points put
    it (leave-one-out fit). Isolated lines stay put; dips are left as matched.
    """
    px = np.array([p for p, _ in points], dtype=np.float64)
    wl = np.array([w for _, w in points], dtype=np.float64)
    axis, _ = fit_dispersion(px, wl, n_pixels, "poly2")
    slope = np.gradient(axis)
    step = float(ref_grid[1] - ref_grid[0])
    peaks: list[tuple[int, int]] = []  # (point index, reference index)
    extra: list[float] = []
    for idx, (p, w) in enumerate(points):
        i_m = int(round(p))
        j_r = int(round((w - ref_grid[0]) / step))
        if not (0 < i_m < n_pixels - 1 and 0 < j_r < ref_grid.size - 1):
            continue
        if measured[i_m] < measured[i_m - 1] or measured[i_m] < measured[i_m + 1]:
            continue  # a dip
        fwhm_meas = float(peak_widths(measured, [i_m], rel_height=0.5)[0][0]) * abs(slope[i_m])
        fwhm_ref = float(peak_widths(ref_spd, [j_r], rel_height=0.5)[0][0]) * step
        extra.append(np.sqrt(max(fwhm_meas**2 - fwhm_ref**2, 0.0)) / 2.3548)
        peaks.append((idx, j_r))
    if not peaks:
        return points
    sigma = float(np.median(extra)) / step
    broad = smooth_with_noise(ref_spd, sigma)[0] if sigma >= 0.5 else ref_spd
    half = int(round(BLEND_NM / step))
    out = list(points)
    for idx, j_r in peaks:
        others = np.arange(len(points)) != idx
        deg = min(2, int(np.count_nonzero(others)) - 1)
        predicted = float(np.polyval(np.polyfit(px[others], wl[others], deg), px[idx]))
        lo, hi = max(1, j_r - half), min(ref_grid.size - 2, j_r + half)
        maxima = [k for k in range(lo, hi + 1) if broad[k] >= broad[k - 1] and broad[k] >= broad[k + 1]]
        if maxima:
            lam = [ref_grid[0] + step * refine_index(broad, k) for k in maxima]
            out[idx] = (float(px[idx]), float(min(lam, key=lambda v: abs(v - predicted))))
    return out
