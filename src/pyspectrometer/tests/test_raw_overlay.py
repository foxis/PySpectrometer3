"""The raw D/W/S overlay is the only in-app saturation check; it must not crash the app.

Why: ``array or array`` raises ValueError for numpy arrays, and the main loop has no
handler, so switching Ovrl on exited the app on the first frame.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..modes.measurement import MeasurementMode

WL = np.linspace(400.0, 700.0, 301)


def test_raw_overlay_draws_dark_white_and_measured() -> None:
    mode = MeasurementMode()
    mode.meas_state.dark_spectrum = np.full_like(WL, 0.02)
    mode.meas_state.white_spectrum = np.full_like(WL, 0.8)
    ctx = SimpleNamespace(
        last_intensity_accumulated=np.full_like(WL, 0.4),
        last_raw_intensity=np.full_like(WL, 0.4),
    )

    traces = mode._build_raw_overlays(ctx, WL, 200)

    assert len(traces) == 3
    peaks = sorted(float(np.max(t)) for t, _ in traces)
    np.testing.assert_allclose(peaks, [0.02, 0.4, 0.8], rtol=1e-5)
