"""Dark/white references and averaging must stay on one acquisition scale.

Why: T = (S − D)/(W − D) only holds if S, D and W were taken at the same exposure and
gain, and each average covers one scene. A running average that spans the white and the
sample, or an exposure change after the white, silently changes T.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..modes.measurement import MeasurementMode

WL = np.linspace(400.0, 700.0, 301)
DARK = np.full_like(WL, 0.02)
LAMP = 0.05 + 0.7 * np.exp(-0.5 * ((WL - 560.0) / 70.0) ** 2)


class _Display:
    def __init__(self) -> None:
        self.state = SimpleNamespace(hold_peaks=False, marker_lines=[])
        self.active: dict[str, bool] = {}

    def set_button_active(self, name: str, value: bool) -> None:
        self.active[name] = value

    def set_button_disabled(self, name: str, value: bool) -> None:
        pass

    def get_led_intensity_value(self) -> float:
        return 40.0


def _ctx() -> SimpleNamespace:
    return SimpleNamespace(
        display=_Display(),
        camera=SimpleNamespace(gain=1.0, exposure=10000),
        auto_gain_enabled=False,
        auto_exposure_enabled=False,
        last_data=None,
        last_intensity_accumulated=None,
        last_raw_intensity=None,
    )


def _feed(mode: MeasurementMode, ctx: SimpleNamespace, frame: np.ndarray, n: int = 1):
    """One main-loop step per frame, as Spectrometer does it."""
    out = None
    for _ in range(n):
        mode.note_acquisition(ctx.camera.exposure, ctx.camera.gain)
        ctx.last_raw_intensity = frame
        out = mode.process_spectrum(frame, WL)
        ctx.last_intensity_accumulated = mode._last_measured_pre_correction
    return out


def test_avg_restarts_when_a_reference_is_captured() -> None:
    """Avg on throughout: white frames must not leak into the sample's average."""
    mode, ctx = MeasurementMode(), _ctx()
    mode.toggle_averaging()
    _feed(mode, ctx, DARK, 4)
    mode._on_set_dark(ctx)
    _feed(mode, ctx, DARK + LAMP, 5)
    mode._on_set_white(ctx)

    t = _feed(mode, ctx, DARK + 0.4 * LAMP, 3)

    np.testing.assert_allclose(t, 0.4, atol=1e-6)


def test_avg_restarts_when_exposure_changes() -> None:
    mode, ctx = MeasurementMode(), _ctx()
    mode.toggle_averaging()
    _feed(mode, ctx, DARK + LAMP, 5)
    ctx.camera.exposure = 20000
    out = _feed(mode, ctx, DARK + 2 * LAMP, 1)
    np.testing.assert_allclose(out, DARK + 2 * LAMP, rtol=1e-6)


def test_reference_settings_are_recorded_and_checked() -> None:
    mode, ctx = MeasurementMode(), _ctx()
    mode.state.lamp_enabled = True
    _feed(mode, ctx, DARK)
    mode._on_set_dark(ctx)
    _feed(mode, ctx, DARK + LAMP)
    mode._on_set_white(ctx)

    meta = mode.snapshot_metadata(ctx)
    assert meta["White_exposure_us"] == "10000"
    assert meta["White_gain"] == "1.00"
    assert meta["White_lamp_pct"] == "40.0"
    assert meta["Reference_settings_match"] == "yes"

    ctx.camera.exposure = 15000
    assert mode.reference_mismatch(ctx) == "dark, white"
    assert mode.snapshot_metadata(ctx)["Reference_settings_match"] == "no (dark, white)"


def test_auto_exposure_and_gain_are_locked_while_references_are_held() -> None:
    mode, ctx = MeasurementMode(), _ctx()
    mode._ctx = ctx
    ctx.auto_exposure_enabled = True
    _feed(mode, ctx, DARK + LAMP)
    mode._on_set_white(ctx)
    assert ctx.auto_exposure_enabled is False

    mode._on_toggle_auto_exposure()
    mode._on_toggle_auto_gain()
    assert (ctx.auto_exposure_enabled, ctx.auto_gain_enabled) == (False, False)

    mode._on_set_white(ctx)  # clear
    mode._on_toggle_auto_exposure()
    assert ctx.auto_exposure_enabled is True


def test_raman_dark_reference_is_snapshotted_and_restarts_averaging() -> None:
    """Raman subtracts its dark too, so the same E/G bookkeeping applies."""
    from ..core.spectrum import SpectrumData
    from ..modes.raman import RamanMode

    mode, ctx = RamanMode(), _ctx()
    mode._ctx = ctx
    ctx.auto_gain_enabled = True
    mode.toggle_averaging()
    _feed(mode, ctx, DARK, 4)
    mode._on_set_dark(ctx)

    assert ctx.auto_gain_enabled is False
    out = _feed(mode, ctx, DARK + 0.3 * LAMP, 1)
    np.testing.assert_allclose(out, 0.3 * LAMP, rtol=1e-5)  # no dark frames left in the average

    saved: dict = {}
    ctx.save_snapshot = lambda data, **kw: saved.update(kw)
    ctx.last_data = SpectrumData(intensity=out, wavelengths=WL)
    mode._on_save(ctx)
    assert saved["metadata"]["Dark_exposure_us"] == "10000"

    ctx.camera.exposure = 30000
    assert mode.reference_mismatch(ctx) == "dark"
