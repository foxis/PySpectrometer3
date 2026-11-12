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


_DISPERSIONS = {
    "curved+": lambda x: 395.0 + 0.24 * x + 3.0e-5 * x**2,
    "curved-": lambda x: 380.0 + 0.32 * x - 3.0e-5 * x**2,
    "shifted": lambda x: 390.37 + 0.27 * x + 1.0e-5 * x**2,
    "cubic": lambda x: 385.0 + 0.30 * x - 2.0e-5 * x**2 + 1.2e-8 * x**3,
}


def _camera_spectrum(source, truth, rng, *, peak_dn=800.0, e_per_dn=8.0, read_dn=2.0, rows=20):
    """Extracted spectrum as the rig produces it: 20 sensor rows averaged, each pixel with
    shot noise (Poisson in electrons, ~8 e-/DN) and 2 DN read noise, 10-bit full scale.

    At an 800 DN peak this is ~0.3 % noise per pixel after averaging, where auto-cal
    used to return wrong axes.
    """
    wl_fine = np.linspace(300.0, 800.0, 5001)
    spd = np.interp(truth(np.arange(N_PIXELS, dtype=np.float64)), wl_fine, get_reference_spectrum(source, wl_fine))
    dn = spd / spd.max() * peak_dn
    frames = rng.poisson(np.tile(dn * e_per_dn, (rows, 1))) / e_per_dn
    frames = frames + rng.normal(0.0, read_dn, frames.shape)
    return frames.mean(axis=0) / 1023.0


@pytest.mark.parametrize("source", [ReferenceSource.HG, ReferenceSource.FL12])
@pytest.mark.parametrize("dispersion", sorted(_DISPERSIONS))
def test_auto_cal_holds_at_camera_noise(source: ReferenceSource, dispersion: str) -> None:
    """Realistic noise must give a right axis (never a confidently wrong one)."""
    from ..config import Config
    from ..core.calibration import Calibration

    truth = _DISPERSIONS[dispersion]
    rng = np.random.default_rng(sorted(_DISPERSIONS).index(dispersion) + 10 * source.value)
    ref_wl = np.linspace(300.0, 780.0, 961)
    for _ in range(2):
        points = calibrate(_camera_spectrum(source, truth, rng), ref_wl, get_reference_spectrum(source, ref_wl))
        assert len(points) >= 4, "refused at a noise level the rig reaches"
        cal = Calibration(N_PIXELS, Config())
        assert cal.recalibrate([p for p, _ in points], [w for _, w in points])
        lo, hi = cal.calibrated_pixel_range
        err = np.abs(cal.wavelengths - truth(np.arange(N_PIXELS, dtype=np.float64)))[lo : hi + 1]
        assert float(err.max()) <= 1.0


def test_auto_cal_refuses_a_signal_buried_in_noise(capsys) -> None:
    """Too little light in a single row (peak 6 DN, 2 DN read noise): say so, not fit noise."""
    rng = np.random.default_rng(5)
    measured = _camera_spectrum(ReferenceSource.HG, _true_wavelength, rng, peak_dn=6.0, rows=1)
    ref_wl = np.linspace(300.0, 780.0, 961)

    assert calibrate(measured, ref_wl, get_reference_spectrum(ReferenceSource.HG, ref_wl)) == []
    assert "signal too noisy" in capsys.readouterr().out


def _axis_error_nm(points: list[tuple[float, float]], truth_wl: np.ndarray) -> float:
    """Worst error of the production axis (default fit) between the outermost points."""
    from ..config import Config
    from ..core.calibration import Calibration

    cal = Calibration(truth_wl.size, Config())
    assert cal.recalibrate([p for p, _ in points], [w for _, w in points])
    lo, hi = cal.calibrated_pixel_range
    return float(np.abs(cal.wavelengths - truth_wl)[lo : hi + 1].max())


def _random_cubic_axis(n: int, rng: np.random.Generator) -> np.ndarray:
    """A dispersion somewhere in 375-755 nm across *n* pixels, with random curvature."""
    p = np.arange(n, dtype=np.float64)
    c0 = 380.0 + rng.uniform(-5.0, 5.0)
    c1 = (750.0 - c0) / (n - 1) * rng.uniform(0.95, 1.05)
    return c0 + c1 * p + rng.uniform(-5.0, 5.0) * (p / n) ** 2 + rng.uniform(-2.0, 2.0) * (p / n) ** 3


def _seen_by_sensor(source: ReferenceSource, truth_wl: np.ndarray, *, response: bool, gamma: bool) -> np.ndarray:
    """Reference SPD through the dispersion, optionally times a band-limited sensor response
    (Gaussian, 550 nm centre, 85 nm sigma) and a display gamma of 2.2, peak 1."""
    wl_fine = np.linspace(300.0, 800.0, 5001)
    m = np.interp(truth_wl, wl_fine, get_reference_spectrum(source, wl_fine))
    if response:
        m = m * np.exp(-0.5 * ((truth_wl - 550.0) / 85.0) ** 2)
    m = m / m.max()
    return np.power(np.maximum(m, 1e-10), 1.0 / 2.2) if gamma else m


@pytest.mark.parametrize("gamma", [False, True], ids=["linear", "gamma"])
@pytest.mark.parametrize("response", [False, True], ids=["flat", "band-limited"])
@pytest.mark.parametrize("n_pixels", [640, 1280])
@pytest.mark.parametrize("source", [ReferenceSource.HG, ReferenceSource.FL12])
def test_auto_cal_finds_the_axis_at_any_sensor_width_and_response(
    source: ReferenceSource, n_pixels: int, response: bool, gamma: bool
) -> None:
    """640 px (the OV9281's 640x400 mode, ~0.58 nm/px), a band-limited sensor response and
    gamma all leave the lines where they are: a usable capture must calibrate tightly."""
    rng = np.random.default_rng(42)
    ref_wl = np.linspace(300.0, 780.0, 961)
    for _ in range(2):
        truth = _random_cubic_axis(n_pixels, rng)
        measured = _seen_by_sensor(source, truth, response=response, gamma=gamma)
        points = calibrate(measured, ref_wl, get_reference_spectrum(source, ref_wl))
        assert len(points) >= 4, "refused a clean capture"
        assert _axis_error_nm(points, truth) <= 0.5


@pytest.mark.parametrize("noise", [0.003, 0.01], ids=["0.3%", "1%"])
@pytest.mark.parametrize("dispersion", sorted(_DISPERSIONS))
@pytest.mark.parametrize("source", [ReferenceSource.HG, ReferenceSource.FL12])
def test_auto_cal_refuses_rather_than_return_an_axis_off_by_a_nanometre(
    source: ReferenceSource, dispersion: str, noise: float
) -> None:
    """White noise per pixel: either no axis or a right one. Shallow, broad FL12 humps whose
    centre noise moves by several pixels once passed the gate as a 2.8 nm wrong axis."""
    truth = _DISPERSIONS[dispersion](np.arange(N_PIXELS, dtype=np.float64))
    rng = np.random.default_rng(7)
    ref_wl = np.linspace(300.0, 780.0, 961)
    clean = _seen_by_sensor(source, truth, response=False, gamma=False)
    for _ in range(3):
        points = calibrate(clean + rng.normal(0.0, noise, clean.size), ref_wl, get_reference_spectrum(source, ref_wl))
        if points:
            assert _axis_error_nm(points, truth) <= 1.0


def test_a_matched_line_off_the_smooth_axis_is_refused() -> None:
    """One mismatched line 1.5 nm off an otherwise right axis must refuse, not bend the fit."""
    from ..processing.auto_calibrator import _assess_axis

    truth = _true_wavelength(np.arange(N_PIXELS, dtype=np.float64))
    measured = _measured_through_dispersion(ReferenceSource.FL12)
    ref_grid = np.linspace(300.0, 780.0, 1921)
    ref_spd = get_reference_spectrum(ReferenceSource.FL12, ref_grid)
    px = np.array([70.0, 160.0, 330.0, 480.0, 560.0, 640.0, 760.0, 880.0, 1000.0, 1150.0])
    wl = np.interp(px, np.arange(N_PIXELS, dtype=np.float64), truth)
    no_dips = np.zeros(px.size, dtype=bool)

    def problem(wavelengths: np.ndarray) -> str | None:
        points = list(zip(px.tolist(), wavelengths.tolist()))
        return _assess_axis(points, N_PIXELS, px, no_dips, wavelengths, no_dips, measured, ref_grid, ref_spd)[0]

    assert problem(wl) is None
    off = wl.copy()
    off[4] += 1.5
    assert "nm off the smooth axis" in (problem(off) or "")


def test_matched_lines_must_span_the_calibration_minimum() -> None:
    """Points the app's calibration would reject (< 100 nm) are refused at matching time, so a
    narrow wrong match can't win over a refusal; 110 nm passes this check."""
    from ..processing.auto_calibrator import _assess_axis

    measured = _measured_through_dispersion(ReferenceSource.FL12)
    ref_grid = np.linspace(300.0, 780.0, 1921)
    ref_spd = get_reference_spectrum(ReferenceSource.FL12, ref_grid)
    px = np.array([100.0, 350.0, 600.0, 850.0, 1100.0])
    no_dips = np.zeros(px.size, dtype=bool)

    def problem(nm_per_px: float) -> str:
        wl = 450.0 + nm_per_px * px
        points = list(zip(px.tolist(), wl.tolist()))
        return _assess_axis(points, N_PIXELS, px, no_dips, wl, no_dips, measured, ref_grid, ref_spd)[0] or ""

    assert "matched lines span only 90 nm" in problem(0.09)
    assert "matched lines span only" not in problem(0.11)


@pytest.mark.parametrize("response_and_gamma", [False, True], ids=["flat", "response+gamma"])
@pytest.mark.parametrize(("n_pixels", "nm_per_px"), [(1280, 0.60), (800, 0.95)])
def test_auto_cal_handles_a_wide_axis(n_pixels: int, nm_per_px: float, response_and_gamma: bool) -> None:
    """A wide-band rig (330 nm upward, 0.6-0.95 nm/px, ~760 nm across the row) must calibrate or
    refuse; never return points the app's calibration would then reject or misplace."""
    x = np.arange(n_pixels, dtype=np.float64)
    truth = 330.0 + nm_per_px * x
    measured = _seen_by_sensor(ReferenceSource.FL12, truth, response=response_and_gamma, gamma=response_and_gamma)
    ref_wl = np.linspace(300.0, 780.0, 961)
    points = calibrate(measured, ref_wl, get_reference_spectrum(ReferenceSource.FL12, ref_wl))
    if points:
        assert max(w for _, w in points) - min(w for _, w in points) >= 100.0
        assert _axis_error_nm(points, truth) <= 1.0


@pytest.mark.parametrize("n_pixels", [480, 800])
@pytest.mark.parametrize("source", [ReferenceSource.HG, ReferenceSource.FL12])
def test_auto_cal_never_returns_a_wrong_axis_on_a_coarse_sensor_row(source: ReferenceSource, n_pixels: int) -> None:
    """480 or 800 px across the visible range (0.46-0.77 nm/px) through response and gamma:
    refuse or be right. At 480 px an FL12 capture once came back as 584-614 nm over a
    405-610 nm row."""
    rng = np.random.default_rng(1)
    ref_wl = np.linspace(300.0, 780.0, 961)
    for _ in range(5):
        truth = _random_cubic_axis(n_pixels, rng)
        measured = _seen_by_sensor(source, truth, response=True, gamma=True)
        points = calibrate(measured, ref_wl, get_reference_spectrum(source, ref_wl))
        if points:
            assert _axis_error_nm(points, truth) <= 1.0


def _hg_through_instrument(truth_wl: np.ndarray, extra_fwhm_nm: float, *, gamma: bool) -> np.ndarray:
    """Hg lines (reference FWHM 1.5 nm) further broadened by the instrument, through the axis."""
    fine = np.linspace(300.0, 800.0, 20001)
    spd = get_reference_spectrum(ReferenceSource.HG, fine)
    if extra_fwhm_nm > 0:
        sigma = extra_fwhm_nm / 2.3548 / (fine[1] - fine[0])
        x = np.arange(-int(4 * sigma) - 1, int(4 * sigma) + 2)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        spd = np.convolve(spd, kernel / kernel.sum(), mode="same")
    m = np.interp(truth_wl, fine, spd)
    m = m / m.max()
    return np.power(np.maximum(m, 1e-10), 1.0 / 2.2) if gamma else m


@pytest.mark.parametrize("gamma", [False, True], ids=["linear", "gamma"])
@pytest.mark.parametrize("extra_fwhm_nm", [0.0, 1.0, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("n_pixels", [640, 1280])
def test_hg_577_579_point_sits_where_the_measured_peak_is(n_pixels: int, extra_fwhm_nm: float, gamma: bool) -> None:
    """Resolved, partly resolved or merged, the 577/579 doublet's point must carry the
    wavelength of the measured maximum. Partly resolved, it is neither line: it sat 0.5 nm off."""
    x = np.arange(n_pixels, dtype=np.float64)
    truth = 380.0 + 370.0 / (n_pixels - 1) * x + 4.0 * (x / n_pixels) ** 2
    measured = _hg_through_instrument(truth, extra_fwhm_nm, gamma=gamma)
    ref_wl = np.linspace(300.0, 780.0, 961)
    points = calibrate(measured, ref_wl, get_reference_spectrum(ReferenceSource.HG, ref_wl))
    doublet = [(p, w) for p, w in points if 575.0 < w < 581.0]
    assert doublet, "no 577/579 point"
    for p, w in doublet:
        assert abs(w - float(np.interp(p, x, truth))) <= 0.15, (p, w)
