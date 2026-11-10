"""Auto-calibration must return measured peak positions, not points synthesised on a line.

Why: a grating + camera lens is slightly non-linear across the sensor. If calibration points
are placed on the best straight line (plus made-up anchors at the sensor edges), the
non-linearity can never be fitted, whatever model is used afterwards.
"""

from __future__ import annotations

import numpy as np
import pytest

from ..data.reference_spectra import ReferenceSource, get_reference_spectrum
from ..processing.auto_calibrator import calibrate

N_PIXELS = 1280


def _true_wavelength(px: np.ndarray) -> np.ndarray:
    """Synthetic grating-like dispersion: ~0.26 nm/px with visible curvature."""
    return 395.0 + 0.24 * px + 3.0e-5 * px**2


def _measured_through_dispersion(source: ReferenceSource) -> np.ndarray:
    """What the camera sees: the reference SPD resampled through the true dispersion."""
    wl_fine = np.linspace(300.0, 800.0, 5001)
    spd_fine = get_reference_spectrum(source, wl_fine)
    measured = np.interp(_true_wavelength(np.arange(N_PIXELS, dtype=np.float64)), wl_fine, spd_fine)
    return (measured / measured.max()).astype(np.float64)


@pytest.mark.parametrize("source", [ReferenceSource.FL12, ReferenceSource.HG])
def test_auto_cal_points_lie_on_the_true_dispersion(source: ReferenceSource) -> None:
    measured = _measured_through_dispersion(source)
    ref_wl = np.linspace(300.0, 780.0, 961)
    ref_int = get_reference_spectrum(source, ref_wl)

    points = calibrate(measured, ref_wl, ref_int)

    assert len(points) >= 4
    px = np.array([p for p, _ in points], dtype=np.float64)
    wl = np.array([w for _, w in points], dtype=np.float64)
    err = np.abs(_true_wavelength(px) - wl)
    # One pixel is ~0.3 nm; the reference features sit on a ~1 nm grid.
    assert float(err.max()) <= 1.0, list(zip(px.tolist(), wl.tolist(), err.round(2).tolist()))


def _auto_points(source: ReferenceSource) -> list[tuple[float, float]]:
    ref_wl = np.linspace(300.0, 780.0, 961)
    return calibrate(
        _measured_through_dispersion(source), ref_wl, get_reference_spectrum(source, ref_wl)
    )


def test_isolated_hg_lines_are_located_to_a_fraction_of_a_pixel() -> None:
    """Whole-pixel peaks are up to ±0.5 px (≈ ±0.15 nm) off; centroids must do far better."""
    points = _auto_points(ReferenceSource.HG)
    isolated = [(p, w) for p, w in points if min(abs(w - line) for line in (404.66, 435.83, 546.07)) < 0.3]
    assert len(isolated) == 3
    for p, w in isolated:
        assert abs(float(_true_wavelength(np.float64(p))) - w) <= 0.02, (p, w)


@pytest.mark.parametrize("source", [ReferenceSource.FL12, ReferenceSource.HG])
def test_calibrated_axis_error_inside_the_lines(source: ReferenceSource) -> None:
    """End to end through the production fit (default model): auto-cal → wavelength axis.

    Whole-pixel points left 0.21-0.28 nm here; sub-pixel points must stay under 0.15 nm.
    """
    from ..config import Config
    from ..core.calibration import Calibration

    points = _auto_points(source)
    cal = Calibration(N_PIXELS, Config())
    assert cal.recalibrate([p for p, _ in points], [w for _, w in points])
    lo, hi = cal.calibrated_pixel_range
    truth = _true_wavelength(np.arange(N_PIXELS, dtype=np.float64))
    assert float(np.abs(cal.wavelengths - truth)[lo : hi + 1].max()) <= 0.15
