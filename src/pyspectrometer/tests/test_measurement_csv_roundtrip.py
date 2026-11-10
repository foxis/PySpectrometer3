"""A saved Measurement CSV must reload to the same transmittance, not a re-corrected one.

Why: the CSV carries Measured, Dark and White columns; the CSV viewer and Load+ recompute
(M − D)/(W − D). If "Measured" already holds the corrected ratio, reloading corrects twice.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..core.spectrum import SpectrumData
from ..csv_viewer.loader import load_csv
from ..csv_viewer.mode import CsvViewerMode
from ..export.csv_exporter import CSVExporter
from ..modes.measurement import MeasurementMode

WL = np.linspace(400.0, 700.0, 301)
DARK = np.full_like(WL, 0.02)
LAMP = 0.05 + 0.7 * np.exp(-0.5 * ((WL - 560.0) / 70.0) ** 2)


def _ctx_recording_saves(saved: dict) -> SimpleNamespace:
    display = SimpleNamespace(
        get_led_intensity_value=lambda: 0.0,
        state=SimpleNamespace(hold_peaks=False, marker_lines=[]),
    )
    ctx = SimpleNamespace(
        display=display,
        camera=SimpleNamespace(gain=1.0, exposure=10000),
        sensitivity_correction_enabled=True,
        last_data=None,
        last_intensity_accumulated=None,
    )
    ctx.save_snapshot = lambda data, **kw: saved.update(data=data, **kw)
    return ctx


def test_saved_measurement_reloads_to_the_same_transmittance(tmp_path) -> None:
    mode = MeasurementMode()
    mode.meas_state.dark_spectrum = DARK.copy()
    mode.meas_state.white_spectrum = (DARK + LAMP).copy()
    sample = DARK + 0.3 * LAMP
    t_live = mode.process_spectrum(sample, WL)

    saved: dict = {}
    ctx = _ctx_recording_saves(saved)
    ctx.last_data = SpectrumData(intensity=t_live, wavelengths=WL)
    ctx.last_intensity_accumulated = mode._last_measured_pre_correction
    mode._on_save(ctx)

    path = tmp_path / "m.csv"
    CSVExporter(output_dir=tmp_path).export(
        saved["data"],
        path,
        dark_intensity=saved["dark_intensity"],
        white_intensity=saved["white_intensity"],
        metadata=saved["metadata"],
        measured_raw_intensity=saved.get("measured_raw_intensity"),
    )
    loaded = load_csv(path)
    t_reloaded = CsvViewerMode(loaded).process_spectrum(loaded.intensity, loaded.wavelengths)

    np.testing.assert_allclose(t_live, 0.3, atol=1e-6)
    np.testing.assert_allclose(t_reloaded, 0.3, atol=1e-4)


def test_absorbance_summary_keeps_transmittance_above_one() -> None:
    """A lens concentrating light gives T = 1.05: the header must say A < 0, not 0."""
    from ..export.csv_exporter import build_absorption_metadata

    meta = build_absorption_metadata(DARK + 1.05 * LAMP, DARK, DARK + LAMP)

    assert float(meta["Absorbance_mean"]) == round(-np.log10(1.05), 4)
    assert float(meta["Fraction_absorbed_mean"]) == -0.05


def test_measurement_csv_has_explicit_transmittance_and_absorbance_columns(tmp_path) -> None:
    """Spreadsheet users get T and A directly, next to the raw columns they come from."""
    import csv

    mode = MeasurementMode()
    mode.meas_state.dark_spectrum = DARK.copy()
    mode.meas_state.white_spectrum = (DARK + LAMP).copy()
    t_live = mode.process_spectrum(DARK + 0.3 * LAMP, WL)

    saved: dict = {}
    ctx = _ctx_recording_saves(saved)
    ctx.last_data = SpectrumData(intensity=t_live, wavelengths=WL)
    ctx.last_intensity_accumulated = mode._last_measured_pre_correction
    mode._on_save(ctx)

    path = tmp_path / "m.csv"
    CSVExporter(output_dir=tmp_path).export(
        saved["data"],
        path,
        dark_intensity=saved["dark_intensity"],
        white_intensity=saved["white_intensity"],
        metadata=saved["metadata"],
        measured_raw_intensity=saved.get("measured_raw_intensity"),
        extra_columns=[(n, (w, s)) for n, w, s in saved.get("extra_spectra") or []],
    )
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    np.testing.assert_allclose([float(r["Transmittance"]) for r in rows], 0.3, atol=1e-5)
    np.testing.assert_allclose([float(r["Absorbance"]) for r in rows], -np.log10(0.3), atol=1e-4)

    loaded = load_csv(path)
    assert "Transmittance" not in loaded.extra_columns and "Absorbance" not in loaded.extra_columns


def test_dark_not_subtracted_gives_one_answer_in_live_view_columns_header_and_reload(tmp_path) -> None:
    """With dark subtraction off, every T in the file must be the same T the screen showed."""
    import csv

    mode = MeasurementMode()
    mode.meas_state.dark_spectrum = DARK.copy()
    mode.meas_state.white_spectrum = (DARK + LAMP).copy()
    mode.meas_state.subtract_dark = False
    t_live = mode.process_spectrum(DARK + 0.3 * LAMP, WL)

    saved: dict = {}
    ctx = _ctx_recording_saves(saved)
    ctx.last_data = SpectrumData(intensity=t_live, wavelengths=WL)
    ctx.last_intensity_accumulated = mode._last_measured_pre_correction
    mode._on_save(ctx)
    path = tmp_path / "m.csv"
    CSVExporter(output_dir=tmp_path).export(
        saved["data"],
        path,
        dark_intensity=saved["dark_intensity"],
        white_intensity=saved["white_intensity"],
        metadata=saved["metadata"],
        measured_raw_intensity=saved.get("measured_raw_intensity"),
        extra_columns=[(n, (w, s)) for n, w, s in saved.get("extra_spectra") or []],
    )
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    t_column = np.array([float(r["Transmittance"]) for r in rows])
    loaded = load_csv(path)
    t_reloaded = CsvViewerMode(loaded).process_spectrum(loaded.intensity, loaded.wavelengths)

    np.testing.assert_allclose(t_column, t_live, atol=1e-5)
    np.testing.assert_allclose(t_reloaded, t_live, atol=1e-4)
    assert float(saved["metadata"]["Absorbance_mean"]) == round(float(np.mean(-np.log10(t_live))), 4)
