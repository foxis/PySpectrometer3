"""Measurement-chain invariants on synthetic spectra (no camera).

Why: transmittance/reflectance/OD are ratios of spectra taken at the same exposure, so
the instrument response cancels; anything applied on top of the ratio (sensitivity
correction, renormalisation, clipping) corrupts the owner's ND-filter and lens results.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..core.spectrum import SpectrumData
from ..modes.measurement import MeasurementMode
from ..processing.normalization import NormalizationProcessor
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


def _normalized_by_pipeline(mode: MeasurementMode, intensity: np.ndarray, how: str) -> np.ndarray:
    proc = NormalizationProcessor()
    proc.mode = how
    mode.set_normalization(proc)
    proc.set_viewport_range(0, len(intensity))
    return proc.process(SpectrumData(intensity=intensity, wavelengths=WL)).intensity


def test_normalisation_leaves_ratio_outputs_untouched() -> None:
    """'max'/'log' must not rescale T: an ND2 (T = 0.01) stays 0.01, so OD stays 2."""
    white = DARK + LAMP
    sample = DARK + 0.01 * LAMP
    for how in ("max", "log"):
        mode = _measurement_with_refs(white)
        t = mode.process_spectrum(sample, WL)
        out = _normalized_by_pipeline(mode, t, how)
        np.testing.assert_allclose(-np.log10(out), 2.0, atol=1e-5)


def test_normalisation_still_scales_emissive_traces() -> None:
    """Display normalisation stays available for emissive spectra (no white reference)."""
    mode = _measurement_with_refs(None)
    out = _normalized_by_pipeline(mode, 0.3 * LAMP, "max")
    assert float(np.max(out)) == 1.0


def _acc_capture(mode, frame: np.ndarray, n: int) -> np.ndarray:
    """Restart accumulation, feed *n* identical frames, return the last output."""
    if mode.state.integration_mode == "acc":
        mode.toggle_accumulation()
    mode.toggle_accumulation()
    out = None
    for _ in range(n):
        out = mode.process_spectrum(frame, WL)
    return out


def test_acc_mode_ratio_is_independent_of_frame_counts() -> None:
    """References and sample accumulated over different N must still give the true T."""
    mode = _measurement_with_refs(None)
    mode.meas_state.dark_spectrum = None
    _acc_capture(mode, DARK, 5)
    mode.meas_state.dark_spectrum = mode._last_measured_pre_correction.copy()
    _acc_capture(mode, DARK + LAMP, 3)
    mode.meas_state.white_spectrum = mode._last_measured_pre_correction.copy()

    t = _acc_capture(mode, DARK + 0.25 * LAMP, 7)

    np.testing.assert_allclose(t, 0.25, atol=1e-6)


def test_acc_mode_emissive_display_is_dark_subtracted_sum() -> None:
    """Acc keeps its purpose for weak emissive signals: N × (S − D) on screen."""
    mode = _measurement_with_refs(None)
    out = _acc_capture(mode, DARK + 0.05 * LAMP, 6)
    np.testing.assert_allclose(out, 6 * 0.05 * LAMP, rtol=1e-5)


def test_raman_acc_sum_is_not_clipped_at_one() -> None:
    from ..modes.raman import RamanMode

    mode = RamanMode()
    mode.raman_state.dark_spectrum = DARK.copy()
    out = _acc_capture(mode, DARK + 0.5 * LAMP, 4)
    np.testing.assert_allclose(out, 4 * 0.5 * LAMP, rtol=1e-5)


BAND = (WL >= 500.0) & (WL <= 620.0)


def test_dense_nd_transmittance_is_not_biased_by_clipping() -> None:
    """Noisy live frames of an ND3: the band mean of T must stay at 0.001, not drift up."""
    rng = np.random.default_rng(7)
    mode = _measurement_with_refs(DARK + LAMP)
    t_true = 0.001
    outs = [
        mode.process_spectrum(DARK + t_true * LAMP + rng.normal(0.0, 0.002, WL.size), WL)[BAND]
        for _ in range(50)
    ]
    assert abs(float(np.mean(outs)) - t_true) < 2.5e-4


def test_transmittance_above_one_is_kept() -> None:
    """A lens that concentrates light into the fibre gives T > 1; that is data, not noise."""
    mode = _measurement_with_refs(DARK + LAMP)
    t = mode.process_spectrum(DARK + 1.05 * LAMP, WL)
    np.testing.assert_allclose(t, 1.05, atol=1e-6)


def test_extracted_dark_frames_average_to_zero() -> None:
    """Bias-subtracted dark frames must average to 0, not to a positive clipped mean."""
    from ..processing.extraction import ExtractionMethod, SpectrumExtractor

    rng = np.random.default_rng(3)
    h, w = 64, 256
    ex = SpectrumExtractor(
        frame_width=w,
        frame_height=h,
        method=ExtractionMethod.MEDIAN,
        perpendicular_width=8,
        spectrum_y_center=h // 2,
        frame_black_strip_height=8,
    )
    means = [
        float(np.mean(ex.extract(rng.normal(64.0, 2.0, (h, w)), max_val=1023.0).intensity))
        for _ in range(20)
    ]
    assert abs(float(np.mean(means))) < 2e-4


def test_waterfall_draws_unclipped_traces(monkeypatch) -> None:
    """Negative noise and T > 1 reach the display now; drawing must clamp, not crash."""
    from ..display import waterfall as waterfall_module

    # conftest replaces cv2 with a mock; contrast/brightness are irrelevant here.
    monkeypatch.setattr(waterfall_module.cv2, "addWeighted", lambda a, *_: a)
    wf = waterfall_module.WaterfallDisplay(width=WL.size, height=8)
    trace = np.linspace(-0.2, 1.5, WL.size).astype(np.float32)
    wf.update(SpectrumData(intensity=trace, wavelengths=WL))
    assert wf.render().shape[1] == WL.size


def test_datasheet_sensor_curve_loads_from_any_working_directory(tmp_path, monkeypatch) -> None:
    """Started by systemd or from another folder, the bundled curve must still load."""
    monkeypatch.chdir(tmp_path)
    eng = SensitivityCorrection(None)
    assert eng.interpolate(np.array([550.0])) is not None
