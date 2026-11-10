"""Measurement-chain invariants on synthetic spectra (no camera).

Why: transmittance/reflectance/OD are ratios of spectra taken at the same exposure, so
the instrument response cancels; anything applied on top of the ratio (sensitivity
correction, renormalisation, clipping) corrupts the owner's ND-filter and lens results.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..modes.measurement import MeasurementMode
from ..processing.sensitivity_correction import SensitivityCorrection

WL = np.linspace(400.0, 700.0, 301)
DARK = np.full_like(WL, 0.02)
# Lamp × instrument response as seen by the camera (smooth, peaked, never zero).
LAMP = 0.05 + 0.7 * np.exp(-0.5 * ((WL - 560.0) / 70.0) ** 2)


def _rising_curve_engine() -> SensitivityCorrection:
    eng = SensitivityCorrection(None)
    eng.set_custom_curve(WL, 0.4 + 0.6 * (WL - WL[0]) / (WL[-1] - WL[0]))
    return eng


def _ctx(engine: SensitivityCorrection, enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(sensitivity_correction_enabled=enabled, sensitivity_engine=engine)


def _measurement_with_refs(white: np.ndarray | None) -> MeasurementMode:
    mode = MeasurementMode()
    mode.meas_state.dark_spectrum = DARK.copy()
    mode.meas_state.white_spectrum = None if white is None else white.copy()
    return mode


def test_flat_nd_transmittance_displays_flat_with_sensitivity_on() -> None:
    """A neutral 10 % filter must read T = 0.10 at every wavelength, S toggle on."""
    white = DARK + LAMP
    sample = DARK + 0.1 * LAMP
    mode = _measurement_with_refs(white)
    ctx = _ctx(_rising_curve_engine())

    t = mode.process_spectrum(sample, WL)
    shown = mode.apply_sensitivity(t, WL, ctx)

    np.testing.assert_allclose(shown, 0.1, atol=1e-6)
    assert mode.sensitivity_applies(ctx) is False


def test_emissive_sensitivity_keeps_absolute_level() -> None:
    """Without a white reference, S reshapes but must not rescale each frame to peak 1."""
    mode = _measurement_with_refs(None)
    mode.meas_state.dark_spectrum = None
    ctx = _ctx(_rising_curve_engine())

    bright = mode.apply_sensitivity(mode.process_spectrum(LAMP, WL), WL, ctx)
    dim = mode.apply_sensitivity(mode.process_spectrum(0.1 * LAMP, WL), WL, ctx)

    assert mode.sensitivity_applies(ctx) is True
    np.testing.assert_allclose(dim, 0.1 * bright, rtol=1e-5)
    # Divided by the peak-normalised curve: weakest response (0.4 at 400 nm) boosts 2.5×.
    np.testing.assert_allclose(bright[0], LAMP[0] / 0.4, rtol=1e-5)
