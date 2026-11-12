"""Standalone wavelength calibration.

Accepts measured spectrum (pixels, intensity) and reference SPD (nm, intensity).
Returns calibration points (measured sub-pixel position, wavelength). No CSV, no
reference data import. Measured features are found on a smoothed spectrum and kept only
above a noise-based SNR, with a noise-stable centre and line-like width. Candidate axes
(calibrate_spectrum_anchors plus intensity-free pair hypotheses) are matched line by line;
an axis that fails validation (too few lines, narrow span, a line off the smooth axis,
unexplained strong features, no resemblance to the reference) is refused with a message
instead of being returned.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import peak_prominences, peak_widths

from ..core.calibration import MIN_CAL_RANGE_NM
from ..data.reference_spectra import REFERENCE_WL_MAX, REFERENCE_WL_MIN
from .calibration import calibrate_spectrum_anchors, extract
from .calibration.dispersion import fit_dispersion
from .calibration.extremum import refine_index, valid_positions
from .calibration.hough_matching import (
    _dedupe_cal_points,
    _filter_non_crossing,
    _match_measured_to_reference,
)

# Noise gate for measured spectra (see smooth_with_noise). A feature must stand
# MIN_FEATURE_SNR noise sigmas above its surroundings; fewer than MIN_FEATURES such
# features means the capture is too noisy to match reliably.
SMOOTH_SIGMA_PX = 1.5
# Visible span a full sensor row typically covers; nominal nm/px = span / width, so the
# reference is smoothed alike at 1280 px (~0.29 nm/px) and 640 px (~0.58 nm/px).
# Defence in depth: no synthetic case depends on it (`_scratch/spectrometer/SPEC-5/
# probe_nominal.py`: a fixed 0.3 nm/px gives the same worst axis error within 0.02 nm at
# 480-1280 px). Synthetic-tuned, NOT rig-verified: check against the span of a real
# Hg/FL12 capture.
NOMINAL_SPAN_NM = 370.0
MIN_FEATURE_SNR = 8.0
MIN_FEATURES = 4
# Positional gate: noise / peak curvature estimates how far noise can move a feature's
# centre; features less certain than this (px) are not used. Features with a FWHM over
# BAND_WIDTH_RATIO x the median FWHM are bands, whose centre the sensor response and
# gamma shift; they are not used either. Both synthetic-tuned (SPEC-5 B4/B5 probes), NOT
# rig-verified: check that a real Hg/FL12 capture keeps its lines through both gates.
MAX_POSITION_SIGMA_PX = 0.8
BAND_WIDTH_RATIO = 3.0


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


def _line_shape(signal: np.ndarray, index: int, is_dip: bool) -> tuple[float, float]:
    """``(peak curvature, FWHM in px)`` of the feature at *index*.

    The curvature (3-point) sets how far noise can move the centre; the FWHM (at half
    prominence) tells lines from bands and stays finite for a flat-topped blend.
    """
    i = int(index)
    if i <= 0 or i >= signal.size - 1:
        return 0.0, np.inf
    y = -signal if is_dip else signal
    curvature = float(2.0 * y[i] - y[i - 1] - y[i + 1])
    return max(curvature, 0.0), float(peak_widths(y, [i], rel_height=0.5)[0][0])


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
# Also caps the broadening searched for a partly resolved pair. Synthetic-tuned, NOT
# rig-verified: check the Hg 577/579 point of a real capture.
BLEND_NM = 3.0
# Matched lines may scatter at most this far (nm) about a smooth axis (degree 2, or 3 with
# six or more lines); beyond it a line is mismatched and the axis is refused.
# Synthetic-tuned, NOT rig-verified: check the residuals of a real Hg/FL12 calibration.
MAX_POINT_RESIDUAL_NM = 1.0
# Coarse axis search (_candidate_axes): strongest features paired, plausible linear axes
# (nm/px, nm at pixel 0), score tolerance and how many distinct axes are refined.
# Candidate axes outside 0.1-1.0 nm/px, or with nm at pixel 0 outside 150-600, are not
# searched (the anchor search, calibrate_spectrum_anchors, has its own range).
_CANDIDATE_TOP_MEASURED = 12
_CANDIDATE_TOP_REFERENCE = 15
_SLOPE_RANGE = (0.1, 1.0)
_OFFSET_RANGE = (150.0, 600.0)
_CANDIDATE_TOL_NM = 3.0
_CANDIDATES_KEPT = 20


def _is_line_source(spd: np.ndarray) -> bool:
    """Emission lines on a dark background (Hg, Ne, lasers): baseline near zero."""
    peak = float(np.max(spd))
    return peak > 0 and float(np.median(spd)) < 0.02 * peak


def _assess_axis(
    points: list[tuple[float, float]],
    n_pixels: int,
    meas_px: np.ndarray,
    meas_is_dip: np.ndarray,
    ref_wl: np.ndarray,
    ref_is_dip: np.ndarray,
    measured: np.ndarray,
    ref_grid: np.ndarray,
    ref_spd: np.ndarray,
) -> tuple[str | None, float]:
    """``(why the axis can't be trusted or None, shape correlation)`` for *points*.

    A wrong match still fits a smooth curve; what it can't do is (a) keep every matched
    line close to that curve, (b) explain the other strong measured features, or (c) make
    the reference spectrum, drawn through the axis into pixels, look like the measured
    one. ``meas_px`` is ordered by sharpness.
    """
    if len(points) < MIN_FEATURES:
        return f"only {len(points)} lines matched (need {MIN_FEATURES})", -1.0
    px = np.array([p for p, _ in points], dtype=np.float64)
    wl = np.array([w for _, w in points], dtype=np.float64)
    span = float(px.max() - px.min()) / max(n_pixels - 1, 1)
    if span < MIN_SPAN_FRACTION:
        return f"matched lines cover only {100 * span:.0f} % of the sensor", -1.0
    wl_range = float(wl.max() - wl.min())
    if wl_range < MIN_CAL_RANGE_NM:
        return f"matched lines span only {wl_range:.0f} nm (need {MIN_CAL_RANGE_NM:.0f}+ nm)", -1.0
    axis, method = fit_dispersion(px, wl, n_pixels, "poly2")
    if method != "poly2":
        return "matched lines are not consistent with a smooth wavelength axis", -1.0
    centred = (px - px.mean()) / (float(np.ptp(px)) / 2.0 or 1.0)
    deg = 3 if len(px) >= 6 else 2
    residual = float(np.max(np.abs(np.polyval(np.polyfit(centred, wl, deg), centred) - wl)))
    if residual > MAX_POINT_RESIDUAL_NM:
        return (
            f"a matched line is {residual:.2f} nm off the smooth axis through the others "
            f"(limit {MAX_POINT_RESIDUAL_NM:.1f} nm; likely a wrong match)"
        ), -1.0
    grid = np.arange(n_pixels, dtype=np.float64)
    corr = -1.0
    inside = (axis >= ref_grid[0]) & (axis <= ref_grid[-1])
    if np.count_nonzero(inside) > 10:
        corr = float(np.corrcoef(measured[inside], np.interp(axis[inside], ref_grid, ref_spd))[0, 1])
        if not corr >= MIN_SHAPE_CORRELATION:
            return (
                f"the reference drawn through the fitted axis does not resemble the measured "
                f"spectrum (correlation {corr:.2f} < {MIN_SHAPE_CORRELATION:.2f})"
            ), corr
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
        ), corr
    return None, corr


def _candidate_axes(
    meas_px: np.ndarray,
    meas_is_dip: np.ndarray,
    meas_strength: np.ndarray,
    ref_wl: np.ndarray,
    ref_is_dip: np.ndarray,
    ref_strength: np.ndarray,
    n_pixels: int,
) -> list[tuple[float, float]]:
    """Linear axes ``(nm/px, nm at px 0)`` from pairs of strong features, best first.

    Each pair of measured features paired with each pair of same-type reference features
    proposes a line; a line scores by how many measured features land near some
    reference feature. Line heights are not used: the sensor response, gamma or a
    different line width reshape them, while positions survive.
    """
    mi = np.argsort(-meas_strength)[:_CANDIDATE_TOP_MEASURED]
    ri = np.argsort(-ref_strength)[:_CANDIDATE_TOP_REFERENCE]
    slopes: list[float] = []
    offsets: list[float] = []
    for a in range(len(mi)):
        for b in range(a + 1, len(mi)):
            i, j = sorted((int(mi[a]), int(mi[b])), key=lambda k: meas_px[k])
            dp = float(meas_px[j] - meas_px[i])
            if dp < 5.0:
                continue
            for c in range(len(ri)):
                for d in range(c + 1, len(ri)):
                    r1, r2 = sorted((int(ri[c]), int(ri[d])), key=lambda k: ref_wl[k])
                    if meas_is_dip[i] != ref_is_dip[r1] or meas_is_dip[j] != ref_is_dip[r2]:
                        continue
                    slope = float(ref_wl[r2] - ref_wl[r1]) / dp
                    offset = float(ref_wl[r1]) - slope * float(meas_px[i])
                    if _SLOPE_RANGE[0] <= slope <= _SLOPE_RANGE[1] and _OFFSET_RANGE[0] <= offset <= _OFFSET_RANGE[1]:
                        slopes.append(slope)
                        offsets.append(offset)
    if not slopes:
        return []
    m = np.asarray(slopes)[:, None]
    c = np.asarray(offsets)[:, None]
    predicted = m * meas_px[None, :] + c
    dist = np.full(predicted.shape, np.inf)
    for dip in (False, True):
        refs = ref_wl[ref_is_dip == dip]
        cols = meas_is_dip == dip
        if refs.size and np.any(cols):
            dist[:, cols] = np.min(np.abs(predicted[:, cols, None] - refs[None, None, :]), axis=2)
    score = np.sum(np.exp(-0.5 * (dist / _CANDIDATE_TOL_NM) ** 2), axis=1)
    chosen: list[tuple[float, float]] = []
    for k in np.argsort(-score):
        mk, ck = float(slopes[k]), float(offsets[k])
        if all(abs(ck - c2) > 2.0 or abs(mk - m2) * n_pixels > 2.0 for m2, c2 in chosen):
            chosen.append((mk, ck))
        if len(chosen) >= _CANDIDATES_KEPT:
            break
    return chosen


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

    # Reference on a 0.25 nm grid, smoothed like the measured spectrum (at the nominal
    # nm/px of this sensor width), so lines the measured spectrum blends (Hg 577/579)
    # blend the same way.
    wl_ref = np.linspace(REFERENCE_WL_MIN, REFERENCE_WL_MAX, 1921)
    ref_step = float(wl_ref[1] - wl_ref[0])
    nominal_nm_per_px = NOMINAL_SPAN_NM / (n - 1)
    ref_spd, _ = smooth_with_noise(
        np.interp(wl_ref, ref_wl, ref_int), SMOOTH_SIGMA_PX * nominal_nm_per_px / ref_step
    )
    pos = valid_positions(None, n)

    # Noise gate: smooth, then keep only measured features well above the noise floor and
    # with a centre noise can't move by more than MAX_POSITION_SIGMA_PX, so noise spikes
    # and shallow humps never outrank real lines and a too-noisy capture is refused
    # instead of producing a wrong axis.
    raw = np.asarray(measured_intensity, dtype=np.float64)
    smoothed, noise = smooth_with_noise(raw)
    meas = []
    width_px: dict[int, float] = {}
    for e in extract(smoothed, pos, position_px=np.arange(n, dtype=np.intp), max_count=n):
        if e.position_px is None:
            continue
        prominence = _prominence(smoothed, e.index, e.is_dip)
        curvature, width = _line_shape(smoothed, e.index, e.is_dip)
        if prominence >= MIN_FEATURE_SNR * noise and noise <= MAX_POSITION_SIGMA_PX * curvature:
            meas.append(e)
            width_px[e.index] = width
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
    if meas:
        typical = float(np.median([width_px[e.index] for e in meas]))
        meas = [e for e in meas if width_px[e.index] <= BAND_WIDTH_RATIO * typical]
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

    # Candidate axes: the anchor search, then intensity-free pair hypotheses. Each is
    # matched line by line and assessed; the best trusted axis wins (most lines, then
    # closest shape), otherwise the most-matched candidate's problem is reported.
    candidates: list[list[tuple[float, float]]] = []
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
        if result is not None:
            candidates.append([(float(p), float(w)) for p, w in result.cal_points])
        for slope, offset in _candidate_axes(
            meas_px, meas_is_dip, meas_int, ref_feat_wl, ref_is_dip, ref_int_arr, n
        ):
            pairs = _match_measured_to_reference(
                meas_px, meas_is_dip, ref_feat_wl, ref_is_dip, slope, offset
            )
            candidates.append(_filter_non_crossing(_dedupe_cal_points(sorted(pairs))))

    best: tuple[tuple[bool, int, float], list[tuple[float, float]], str | None] | None = None
    for cand in candidates:
        points = cand
        if len(points) >= MIN_FEATURES:
            points = _recentre_at_measured_resolution(points, n, smoothed, noise, wl_ref, ref_spd)
        problem, corr = _assess_axis(
            points, n, meas_px, meas_is_dip, ref_feat_wl, ref_is_dip, smoothed, wl_ref, ref_spd
        )
        key = (problem is None, len(points), corr)
        if best is None or key > best[0]:
            best = (key, points, problem)
    problem = best[2] if best is not None else f"only 0 lines matched (need {MIN_FEATURES})"
    if problem is not None:
        print(f"[CAL] Auto-calibration refused: {problem}. Check the lamp/reference choice, "
              "average more frames (Avg) or raise exposure.")
        return []
    return best[1]


def _recentre_at_measured_resolution(
    points: list[tuple[float, float]],
    n_pixels: int,
    measured: np.ndarray,
    noise: float,
    ref_grid: np.ndarray,
    ref_spd: np.ndarray,
) -> list[tuple[float, float]]:
    """Settle each matched peak on the right reference maximum at the instrument's resolution.

    Close lines (Hg 576.96/579.07) are a trap: the measured spectrum may show them as one
    peak sitting on either line, and first-pass matching picks whichever was nearer a rough
    prediction. A measured peak with no other significant peak within ``BLEND_NM`` may be
    such a blend: it is placed on the reference broadened to the instrument's line width
    (median over matched peaks of √(FWHM_measured² − FWHM_reference²)). A peak whose
    neighbour line shows separately is resolved, but still pulled toward its neighbour when
    the two overlap: it is placed on the reference broadened until its two maxima sit as far
    apart as the measured ones (maxima positions survive gamma, measured widths don't).
    Either way it takes the reference maximum within ``BLEND_NM`` that is nearest to where
    the *other* points put it (leave-one-out fit). Isolated lines stay put; dips are left
    as matched.
    """
    px = np.array([p for p, _ in points], dtype=np.float64)
    wl = np.array([w for _, w in points], dtype=np.float64)
    axis, _ = fit_dispersion(px, wl, n_pixels, "poly2")
    slope = np.gradient(axis)
    step = float(ref_grid[1] - ref_grid[0])
    peaks: list[tuple[int, int, float | None]] = []  # (point index, reference index, neighbour px)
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
        reach = int(np.ceil(BLEND_NM / max(abs(float(slope[i_m])), 1e-9)))
        lo, hi = max(1, i_m - reach), min(n_pixels - 2, i_m + reach)
        neighbours = [
            k
            for k in range(lo, hi + 1)
            if k != i_m
            and measured[k] >= measured[k - 1]
            and measured[k] >= measured[k + 1]
            and _prominence(measured, k, False) >= MIN_FEATURE_SNR * noise
        ]
        neighbour = max(neighbours, key=lambda k: measured[k], default=None)
        peaks.append((idx, j_r, None if neighbour is None else refine_index(measured, neighbour)))
    if not peaks:
        return points
    sigma = float(np.median(extra)) / step
    broad = smooth_with_noise(ref_spd, sigma)[0] if sigma >= 0.5 else ref_spd
    half = int(round(BLEND_NM / step))
    out = list(points)
    grid = np.arange(n_pixels, dtype=np.float64)
    for idx, j_r, neighbour in peaks:
        others = np.arange(len(points)) != idx
        deg = min(2, int(np.count_nonzero(others)) - 1)
        predicted = float(np.polyval(np.polyfit(px[others], wl[others], deg), px[idx]))
        lo, hi = max(1, j_r - half), min(ref_grid.size - 2, j_r + half)
        if neighbour is None:
            lam = _maxima_wl(broad, lo, hi, ref_grid)
        else:
            apparent = abs(float(np.interp(neighbour, grid, axis) - np.interp(px[idx], grid, axis)))
            lam = _maxima_at_separation(ref_spd, lo, hi, ref_grid, apparent)
        if lam:
            out[idx] = (float(px[idx]), float(min(lam, key=lambda v: abs(v - predicted))))
    return out


def _maxima_wl(spd: np.ndarray, lo: int, hi: int, ref_grid: np.ndarray) -> list[float]:
    """Sub-sample wavelengths of the local maxima of *spd* at indices lo..hi."""
    step = float(ref_grid[1] - ref_grid[0])
    return [
        float(ref_grid[0] + step * refine_index(spd, k))
        for k in range(lo, hi + 1)
        if spd[k] >= spd[k - 1] and spd[k] >= spd[k + 1]
    ]


def _maxima_at_separation(
    ref_spd: np.ndarray, lo: int, hi: int, ref_grid: np.ndarray, apparent_nm: float
) -> list[float]:
    """Maxima in lo..hi of *ref_spd* broadened until its two strongest maxima there are
    *apparent_nm* apart (the measured separation of a resolved, overlapping pair)."""
    step = float(ref_grid[1] - ref_grid[0])
    pad = int(np.ceil(4 * BLEND_NM / step)) + 1
    a, b = max(0, lo - pad), min(ref_spd.size, hi + pad + 1)
    segment = ref_spd[a:b]
    best: list[float] = _maxima_wl(ref_spd, lo, hi, ref_grid)
    best_gap = np.inf
    for sigma_nm in np.arange(0.0, BLEND_NM, 0.05):
        s = sigma_nm / step
        local = smooth_with_noise(segment, s)[0] if s >= 0.5 else segment
        idx = [k for k in range(lo - a, hi - a + 1) if 0 < k < local.size - 1 and local[k] >= local[k - 1] and local[k] >= local[k + 1]]
        if len(idx) < 2:
            break
        top = sorted(idx, key=lambda k: -local[k])[:2]
        lam = [float(ref_grid[0] + step * (a + refine_index(local, k))) for k in top]
        gap = abs(abs(lam[0] - lam[1]) - apparent_nm)
        if gap < best_gap:
            best, best_gap = lam, gap
    return best
