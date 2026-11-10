"""Wavelength fit model: centred degree-2 polynomial by default, inverse Cauchy selectable.

Why: the rig uses a grating, whose pixel → wavelength map is near-linear with a small
quadratic term. The inverse-Cauchy (prism) family cannot follow it: on correct points from
a curved grating-like axis it was 9 nm off inside the calibrated range.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..core.calibration import Calibration

WIDTH = 1280
PX = np.arange(WIDTH, dtype=np.float64)


def _grating_truth(px: np.ndarray) -> np.ndarray:
    return 395.0 + 0.24 * px + 3.0e-5 * px**2


def _prism_truth(px: np.ndarray) -> np.ndarray:
    """λ = 1/√(a + b·x + c·x²) in µm, i.e. exactly the inverse-Cauchy family."""
    inv_sq = 6.4 - 2.6e-3 * px + 4.0e-7 * px**2
    return 1000.0 / np.sqrt(inv_sq)


def _fit(truth, pixels: list[int], model: str | None = None) -> Calibration:
    cfg = Config()
    if model is not None:
        cfg.calibration.fit_model = model
    cal = Calibration(WIDTH, cfg)
    assert cal.recalibrate(pixels, [float(truth(np.float64(p))) for p in pixels])
    return cal


LINES_PX = [41, 167, 367, 495, 586, 690, 830, 1000, 1148]


def test_default_model_follows_a_grating_axis() -> None:
    cal = _fit(_grating_truth, LINES_PX)
    err = np.abs(cal.wavelengths - _grating_truth(PX))
    lo, hi = cal.calibrated_pixel_range
    assert float(err[lo : hi + 1].max()) < 0.3
    assert float(err.max()) < 0.5
    assert cal.result.detail_message == "Polynomial deg 2 (grating)"


def test_cauchy_model_stays_available_for_prisms() -> None:
    cal = _fit(_prism_truth, LINES_PX, model="cauchy")
    lo, hi = cal.calibrated_pixel_range
    err = np.abs(cal.wavelengths - _prism_truth(PX))[lo : hi + 1]
    assert float(err.max()) < 0.05
    assert cal.result.detail_message == "Cauchy (prism)"


def test_fit_model_round_trips_through_the_config_file(tmp_path) -> None:
    from ..config import load_config, save_config

    cfg = Config()
    cfg.calibration.fit_model = "cauchy"
    path = tmp_path / "c.toml"
    assert save_config(cfg, path)
    assert load_config(path)[0].calibration.fit_model == "cauchy"


def test_sub_pixel_calibration_points_survive_save_and_load(tmp_path) -> None:
    from ..config import load_config, save_config

    cfg = Config()
    cfg.calibration.cal_pixels = [40.05, 166.7, 586.47, 697.41]
    path = tmp_path / "c.toml"
    assert save_config(cfg, path)
    assert load_config(path)[0].calibration.cal_pixels == [40.05, 166.7, 586.47, 697.41]
