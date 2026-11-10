"""Picamera2 backend: manual exposure/gain from the first frame, actual values read back.

Why: start() sent only AnalogueGain, so libcamera's auto exposure could keep driving the
shutter while the app reported 10 ms; reference/sample ratios then mix exposures.
Mocked Picamera2 only; the real sensor behaviour needs the rig.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from ..capture.picamera import Capture
from ..config import CameraConfig


class _FakeRequest:
    def __init__(self, frame: np.ndarray, metadata: dict) -> None:
        self._frame, self._metadata = frame, metadata
        self.released = False

    def make_array(self, stream: str) -> np.ndarray:
        return self._frame

    def get_metadata(self) -> dict:
        return dict(self._metadata)

    def release(self) -> None:
        self.released = True


class _FakePicamera2:
    def __init__(self) -> None:
        self.sensor_modes: list = []
        self.camera_properties = {"Model": "fake"}
        self.configured: dict | None = None
        self.controls: list[dict] = []
        self.requests: list[_FakeRequest] = []

    def create_video_configuration(self, **kwargs) -> dict:
        return kwargs

    def configure(self, cfg: dict) -> None:
        self.configured = cfg

    def camera_configuration(self) -> dict:
        return {}

    def start(self) -> None:
        pass

    def set_controls(self, controls: dict) -> None:
        self.controls.append(dict(controls))

    def capture_request(self) -> _FakeRequest:
        req = _FakeRequest(np.full((8, 16), 1000, np.uint16), {"ExposureTime": 9950, "AnalogueGain": 2.0})
        self.requests.append(req)
        return req


@pytest.fixture
def fake_picamera2(monkeypatch):
    holder = SimpleNamespace(cam=None)

    def factory() -> _FakePicamera2:
        holder.cam = _FakePicamera2()
        return holder.cam

    module = ModuleType("picamera2")
    module.Picamera2 = factory
    monkeypatch.setitem(sys.modules, "picamera2", module)
    return holder


def test_manual_exposure_and_gain_are_configured_before_the_first_frame(fake_picamera2) -> None:
    cam = Capture(CameraConfig(frame_width=16, frame_height=8, gain=2.0))
    cam.start()

    controls = fake_picamera2.cam.configured["controls"]
    assert controls["AeEnable"] is False
    assert controls["ExposureTime"] == cam.exposure
    assert controls["AnalogueGain"] == 2.0


def test_capture_reads_back_the_exposure_the_sensor_used(fake_picamera2) -> None:
    cam = Capture(CameraConfig(frame_width=16, frame_height=8, gain=2.0))
    cam.start()
    frame = cam.capture()

    assert frame.shape == (8, 16)
    assert (cam.actual_exposure, cam.actual_gain) == (9950, 2.0)
    assert all(r.released for r in fake_picamera2.cam.requests)


def test_raw_mode_captures_from_the_raw_stream(fake_picamera2, monkeypatch) -> None:
    """With a 10-bit sensor mode the frame must come from the raw stream, not the ISP output."""
    asked: list[str] = []
    original = _FakeRequest.make_array

    def recording_make_array(self, stream: str) -> np.ndarray:
        asked.append(stream)
        return original(self, stream)

    monkeypatch.setattr(_FakeRequest, "make_array", recording_make_array)
    cam = Capture(CameraConfig(frame_width=16, frame_height=8, gain=2.0))
    real_factory = sys.modules["picamera2"].Picamera2

    def factory_with_raw_mode() -> _FakePicamera2:
        cam_obj = real_factory()
        cam_obj.sensor_modes = [{"format": "R10_CSI2P", "size": (16, 8), "bit_depth": 10}]
        return cam_obj

    monkeypatch.setattr(sys.modules["picamera2"], "Picamera2", factory_with_raw_mode)
    cam.start()
    cam.capture()

    assert fake_picamera2.cam.configured["raw"]["format"] == "R10_CSI2P"
    assert asked == ["raw"]
