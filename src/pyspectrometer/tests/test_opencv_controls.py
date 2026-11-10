"""OpenCV backend: exposure in the units of the active backend; configured gain; dark frames kept.

Why: the backend sent Windows-style log2(seconds) to every backend (V4L2 expects 100 µs
units; AVFoundation has no exposure control), started at -5 while reporting 10 000 µs,
restored the camera's own gain instead of the configured one, and dropped near-black
frames, so a lens-capped dark on an 8-bit camera never arrived.
Fake VideoCapture only; real drivers need the rig.
"""

from __future__ import annotations

import numpy as np
import pytest

from ..capture import opencv as ocv
from ..config import CameraConfig

V4L2, DSHOW, AVF = 200, 700, 1200


class _FakeCap:
    def __init__(self, backend: int, frame_value: int) -> None:
        self.backend = backend
        self.frame = np.full((8, 16), frame_value, np.uint8)
        self.sets: list[tuple[object, float]] = []
        self.props: dict[object, float] = {ocv.cv2.CAP_PROP_GAIN: 3.0}

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV API)
        return True

    def get(self, prop) -> float:
        if prop is ocv.cv2.CAP_PROP_BACKEND:
            return self.backend
        if prop is ocv.cv2.CAP_PROP_FRAME_WIDTH:
            return 16
        if prop is ocv.cv2.CAP_PROP_FRAME_HEIGHT:
            return 8
        return self.props.get(prop, 0.0)

    def set(self, prop, value) -> bool:
        self.sets.append((prop, value))
        self.props[prop] = value
        return True

    def read(self):
        return True, self.frame.copy()

    def release(self) -> None:
        pass

    def values(self, prop) -> list[float]:
        return [v for p, v in self.sets if p is prop]


@pytest.fixture
def opencv_env(monkeypatch):
    """Real-looking backend ids on the conftest cv2 mock; no sleeping."""
    for name, value in (("CAP_V4L2", V4L2), ("CAP_DSHOW", DSHOW), ("CAP_MSMF", 1400),
                        ("CAP_AVFOUNDATION", AVF), ("CAP_ANY", 0)):
        monkeypatch.setattr(ocv.cv2, name, value, raising=False)
    monkeypatch.setattr(ocv.time, "sleep", lambda s: None)
    monkeypatch.setattr(ocv, "_IS_WINDOWS", False)

    def make(backend: int, frame_value: int = 120) -> tuple[ocv.Capture, _FakeCap]:
        fake = _FakeCap(backend, frame_value)
        monkeypatch.setattr(ocv.cv2, "VideoCapture", lambda *a, **k: fake)
        cam = ocv.Capture(CameraConfig(frame_width=16, frame_height=8, gain=7.0, opencv_source=0))
        return cam, fake

    return make


def test_v4l2_exposure_is_sent_in_100us_units_and_matches_the_reported_value(opencv_env) -> None:
    cam, fake = opencv_env(V4L2)
    cam.start()
    assert fake.values(ocv.cv2.CAP_PROP_EXPOSURE)[-1] == cam.exposure / 100

    cam.exposure = 25000
    cam.capture()
    assert fake.values(ocv.cv2.CAP_PROP_EXPOSURE)[-1] == 250


def test_backend_without_exposure_control_gets_no_exposure_writes(opencv_env) -> None:
    cam, fake = opencv_env(AVF)
    cam.start()
    cam.exposure = 25000
    cam.capture()
    assert fake.values(ocv.cv2.CAP_PROP_EXPOSURE) == []


def test_configured_gain_is_applied_at_start(opencv_env) -> None:
    cam, fake = opencv_env(V4L2)
    cam.start()
    assert fake.props[ocv.cv2.CAP_PROP_GAIN] == 7.0


def test_lens_capped_dark_frames_are_delivered(opencv_env) -> None:
    cam, fake = opencv_env(V4L2, frame_value=0)
    cam.start()
    frame = cam.capture()
    assert frame.shape == (8, 16) and int(frame.max()) == 0


def test_v4l2_is_switched_to_manual_exposure_before_the_exposure_is_written(opencv_env) -> None:
    """V4L2 drivers ignore exposure_absolute while auto exposure is on."""
    cam, fake = opencv_env(V4L2)
    cam.start()
    props = [p for p, _ in fake.sets]
    assert ocv.cv2.CAP_PROP_AUTO_EXPOSURE in props
    assert props.index(ocv.cv2.CAP_PROP_AUTO_EXPOSURE) < props.index(ocv.cv2.CAP_PROP_EXPOSURE)
