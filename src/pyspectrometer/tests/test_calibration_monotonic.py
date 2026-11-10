"""The fitted wavelength axis must be strictly monotonic over the whole sensor.

Why: with four Hg lines in the left half of a 1280 px sensor, the inverse-Cauchy fit turns
back beyond the lines (px 1279 → ~524 nm instead of ~780 nm). The guard accepted it
because its 0.5 nm/step tolerance exceeds the ~0.3 nm/px dispersion.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..core.calibration import Calibration

WIDTH = 1280
HG_LINES = (404.6563, 435.8328, 546.0735, 576.9598)


def _calibrate_with_hg(slope: float = 0.3, offset: float = 396.0) -> Calibration:
    """Lines placed by a linear truth λ = offset + slope·px."""
    pixels = [int(round((w - offset) / slope)) for w in HG_LINES]
    cal = Calibration(WIDTH, Config())
    assert cal.recalibrate(pixels, list(HG_LINES))
    return cal


def test_fitted_axis_is_monotonic_across_the_sensor() -> None:
    wl = _calibrate_with_hg().wavelengths
    steps = np.diff(wl)
    assert np.all(steps > 0), f"axis turns at px {int(np.argmin(steps))}: {wl[-1]:.1f} nm at the end"
    # Never collapses either: every step stays a sizeable fraction of the typical step.
    assert float(steps.min()) > 0.25 * float(np.median(steps))


def test_calibration_reports_the_range_covered_by_lines() -> None:
    cal = _calibrate_with_hg()
    lo, hi = cal.calibrated_pixel_range
    assert (lo, hi) == (int(round((HG_LINES[0] - 396.0) / 0.3)), int(round((HG_LINES[-1] - 396.0) / 0.3)))


def test_stored_calibration_is_not_applied_after_a_width_change() -> None:
    """Spectrometer passes use_stored=False when the camera width differs from the config."""
    cfg = Config()
    cfg.calibration.cal_pixels = [30, 134, 501, 604]
    cfg.calibration.cal_wavelengths = list(HG_LINES)
    stored = Calibration(WIDTH, cfg).load()
    assert stored.is_accurate

    fresh = Calibration(WIDTH, cfg).load(use_stored=False)
    assert not fresh.is_accurate
    assert not np.allclose(fresh.wavelengths, stored.wavelengths)
    assert cfg.calibration.cal_pixels == [30, 134, 501, 604]
