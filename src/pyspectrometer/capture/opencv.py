"""OpenCV capture backend for webcam, V4L, RTSP, and HTTP MJPEG streams."""

import math
import platform
import queue
import time

import cv2
import numpy as np

from ..config import CameraConfig
from .base import CameraInterface, mirror_horizontal, scale_to_uint16_full_scale

_IS_WINDOWS = platform.system() == "Windows"

# Exposure log2(seconds) range accepted by DSHOW/MSMF on Windows.
_EXP_LOG2_MIN = -13
_EXP_LOG2_MAX = -1

# Backends drop frames after exposure changes; retry before giving up.
_READ_RETRIES = 5
_READ_RETRY_DELAY = 0.05  # seconds — overridden for long exposures

# Frames with mean pixel value below this are considered black (sensor noise floor).
_BLACK_FRAME_THRESHOLD = 1.0

_BACKEND_NAMES: dict[int, str] = {
    cv2.CAP_ANY: "ANY",
    cv2.CAP_V4L2: "V4L2",
    cv2.CAP_FFMPEG: "FFMPEG",
    cv2.CAP_MSMF: "MSMF",
    cv2.CAP_DSHOW: "DSHOW",
    cv2.CAP_GSTREAMER: "GSTREAMER",
}


def _parse_source(source: int | str) -> int | str:
    """Parse to OpenCV-compatible value (int index or str path/URL)."""
    if isinstance(source, int):
        return source
    s = str(source).strip()
    if s.isdigit():
        return int(s)
    if s.lower().startswith("v4l:"):
        return s[4:].strip()
    return s


def _fourcc_str(code: int) -> str:
    """Convert FOURCC int to string."""
    if code == 0:
        return "?"
    return "".join([chr((code >> (8 * i)) & 0xFF) for i in range(4)])


def _backend_name(backend: int) -> str:
    """Map OpenCV backend constant to name."""
    return _BACKEND_NAMES.get(backend, f"backend_{backend}")


def _us_to_log2(us: int) -> int:
    """Convert microseconds to log2(seconds) clamped to OpenCV range."""
    return max(_EXP_LOG2_MIN, min(_EXP_LOG2_MAX, round(math.log2(us / 1_000_000.0))))


def _exposure_control_value(backend: int, exposure_us: int) -> float | None:
    """``CAP_PROP_EXPOSURE`` value in the active backend's units; None if it has no control.

    DSHOW/MSMF take log2(seconds); V4L2 takes ``exposure_absolute`` in 100 µs units
    [needs the rig per camera]; AVFoundation, GStreamer and FFMPEG are left alone.
    """
    if backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        return float(_us_to_log2(exposure_us))
    if backend == cv2.CAP_V4L2:
        return float(max(1, round(exposure_us / 100)))
    return None


def _exposure_us_from_control(backend: int, value: float) -> int:
    """Exposure (µs) that a control value from ``_exposure_control_value`` stands for."""
    if backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        return int(round(2.0**value * 1_000_000))
    return int(round(value * 100))


def list_cameras(max_index: int = 10) -> list[tuple[int, str]]:
    """Enumerate available camera devices."""
    result: list[tuple[int, str]] = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            try:
                backend = int(cap.get(cv2.CAP_PROP_BACKEND))
                name = _backend_name(backend)
            except (TypeError, ValueError):
                name = "unknown"
            result.append((i, f"Index {i} ({name})"))
            cap.release()
    return result


class Capture(CameraInterface):
    """Camera capture using OpenCV VideoCapture.

    On Windows local cameras: MSMF backend (raw YUY2 buffer, monotonic exposure
    control, no GUI dialogs).  Falls back to DSHOW if MSMF fails to open.
    On Linux: default backend (V4L2 preferred, supports GREY/Y16 natively).
    For URL/RTSP/MJPEG streams: default backend, no exposure control.
    """

    def __init__(self, camera: CameraConfig) -> None:
        self._config = camera
        self._source = _parse_source(camera.opencv_source)
        self._width = camera.frame_width
        self._height = camera.frame_height
        self._gain = camera.gain
        self._exposure = 10000  # microseconds
        self._fps = camera.fps
        self._flip_horizontal = camera.flip_horizontal
        self._running = False
        self._cap: cv2.VideoCapture | None = None
        self._backend = cv2.CAP_ANY
        self._is_stream = not isinstance(self._source, int)
        self._manual_exposure_active = False
        self._gain_supported = False
        self._frame_count = 0
        # Deferred cap property changes applied in capture() (same thread as read)
        # to avoid MSMF deadlock on Windows when set() and read() run concurrently.
        self._deferred: queue.SimpleQueue[tuple[int, float]] = queue.SimpleQueue()

    # ── Properties ──────────────────────────────────────────────────

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def gain(self) -> float:
        return self._gain

    @gain.setter
    def gain(self, value: float) -> None:
        lo, hi = self._config.gain_min, self._config.gain_max
        self._gain = max(lo, min(hi, value))
        if self._cap is not None and self._gain_supported:
            self._defer_set(cv2.CAP_PROP_GAIN, self._gain)

    @property
    def exposure(self) -> int:
        return self._exposure

    @exposure.setter
    def exposure(self, value: int) -> None:
        self._exposure = max(100, value)
        if self._cap is None or self._is_stream:
            return
        control = _exposure_control_value(self._backend, self._exposure)
        if control is None:
            return
        self._exposure = _exposure_us_from_control(self._backend, control)
        self._defer_set(cv2.CAP_PROP_EXPOSURE, control)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def bit_depth(self) -> int:
        return 8

    @property
    def flip_horizontal(self) -> bool:
        return self._flip_horizontal

    @flip_horizontal.setter
    def flip_horizontal(self, value: bool) -> None:
        self._flip_horizontal = bool(value)

    # ── Lifecycle ───────────────────────────────────────────────────

    def start(self) -> None:
        """Start OpenCV capture."""
        if self._running:
            return

        self._open_camera()
        self._configure_format()
        self._set_initial_exposure()
        self._drain_buffers()
        self._detect_dimensions()
        self._log_camera_info()
        self._probe_gain()
        if _IS_WINDOWS and not self._is_stream:
            self._open_driver_settings()
        self._running = True

    def stop(self) -> None:
        """Stop capture."""
        if not self._running:
            return
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._running = False

    # ── Startup helpers ─────────────────────────────────────────────

    def _open_camera(self) -> None:
        """Open camera with the best backend for the platform."""
        if _IS_WINDOWS and not self._is_stream:
            self._open_windows_local()
        else:
            self._cap = cv2.VideoCapture(self._source)
            if self._cap.isOpened():
                try:
                    self._backend = int(self._cap.get(cv2.CAP_PROP_BACKEND))
                except (TypeError, ValueError):
                    pass

        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera source: {self._source}")

    def _open_windows_local(self) -> None:
        """DSHOW first (settings dialog, exposure control), MSMF fallback."""
        self._cap = cv2.VideoCapture(self._source, cv2.CAP_DSHOW)
        if self._cap.isOpened():
            self._backend = cv2.CAP_DSHOW
            return

        print("  DSHOW failed, trying MSMF...")
        self._cap = cv2.VideoCapture(self._source, cv2.CAP_MSMF)
        if self._cap.isOpened():
            self._backend = cv2.CAP_MSMF

    def _configure_format(self) -> None:
        """Set resolution and negotiate best uncompressed pixel format."""
        assert self._cap is not None
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, max(self._fps, 2))

        for fourcc in ['GREY', 'Y800', 'Y16 ', 'YUY2', 'YUYV', 'NV12']:
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            actual = int(self._cap.get(cv2.CAP_PROP_FOURCC))
            if actual == cv2.VideoWriter_fourcc(*fourcc):
                print(f"  Format: {fourcc.strip()}")
                break
        else:
            print(f"  Format: camera default "
                  f"({_fourcc_str(int(self._cap.get(cv2.CAP_PROP_FOURCC)))})")

        self._cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)

    def _set_initial_exposure(self) -> None:
        """Put the camera in manual exposure at the reported value before draining.

        The value is sent in the backend's units and ``exposure`` is set to what it
        stands for, so the reported exposure is the one requested from the driver.
        """
        if self._is_stream:
            return
        control = _exposure_control_value(self._backend, self._exposure)
        if control is None:
            print(f"  Exposure control: not available on {_backend_name(self._backend)}")
            return
        self._activate_manual_exposure()
        self._cap.set(cv2.CAP_PROP_EXPOSURE, control)
        self._exposure = _exposure_us_from_control(self._backend, control)

    def _drain_buffers(self) -> None:
        """Give camera time to initialise and flush stale frames."""
        assert self._cap is not None
        time.sleep(0.3)
        for _ in range(5):
            self._cap.read()

    def _detect_dimensions(self) -> None:
        """Update stored dimensions from actual camera properties."""
        assert self._cap is not None
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w > 0 and h > 0:
            self._width = w
            self._height = h

    def _log_camera_info(self) -> None:
        assert self._cap is not None
        fourcc = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        exp = self._cap.get(cv2.CAP_PROP_EXPOSURE)
        gain = self._cap.get(cv2.CAP_PROP_GAIN)
        auto_exp = self._cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)

        print(f"OpenCV camera: source={self._source}")
        print(f"  Backend: {_backend_name(self._backend)}")
        print(f"  Size: {self._width}x{self._height} @ {fps:.1f} FPS")
        print(f"  Format: {_fourcc_str(fourcc)}")
        print(f"  Exposure: {exp}, Auto: {auto_exp}, Gain: {gain}")

    def _probe_gain(self) -> None:
        """Test whether gain control is responsive."""
        if self._is_stream:
            return
        assert self._cap is not None
        gain = self._cap.get(cv2.CAP_PROP_GAIN)
        if gain < 0:
            return
        test_val = gain + 5
        self._cap.set(cv2.CAP_PROP_GAIN, test_val)
        readback = self._cap.get(cv2.CAP_PROP_GAIN)
        self._gain_supported = abs(readback - test_val) < 2
        # Apply the configured gain (what the UI and CSV report), not the camera's own.
        self._cap.set(cv2.CAP_PROP_GAIN, self._gain if self._gain_supported else gain)
        print(f"  Gain control: {'OK' if self._gain_supported else 'NO'}")

    # ── Deferred cap property changes ────────────────────────────────

    def _defer_set(self, prop: int, value: float) -> None:
        """Queue a VideoCapture property change for thread-safe application in capture()."""
        self._deferred.put((prop, value))

    def _apply_deferred(self) -> None:
        """Apply all queued property changes (called from capture thread)."""
        while True:
            try:
                prop, value = self._deferred.get_nowait()
            except queue.Empty:
                break
            if prop == cv2.CAP_PROP_EXPOSURE:
                self._activate_manual_exposure()
            self._cap.set(prop, value)
            if _IS_WINDOWS:
                readback = self._cap.get(prop)
                name = "EXPOSURE" if prop == cv2.CAP_PROP_EXPOSURE else "GAIN"
                print(f"[CAP] {name} set={value} readback={readback}")

    # ── Windows driver dialog ──────────────────────────────────────

    def _open_driver_settings(self) -> None:
        """Open native camera driver settings dialog (Windows only, blocking until closed)."""
        assert self._cap is not None
        print("[CAP] Opening Windows camera driver settings dialog...")
        self._cap.set(cv2.CAP_PROP_SETTINGS, 0)
        # Re-read actual exposure/gain after user closes the dialog
        exp = self._cap.get(cv2.CAP_PROP_EXPOSURE)
        gain = self._cap.get(cv2.CAP_PROP_GAIN)
        print(f"[CAP] Driver dialog closed. Exposure={exp}, Gain={gain}")

    # ── Exposure helpers ────────────────────────────────────────────

    def _activate_manual_exposure(self) -> None:
        """Switch hardware auto-exposure to manual mode (once)."""
        if self._manual_exposure_active or self._cap is None:
            return
        # DSHOW uses 1=manual / 3=auto.  MSMF uses 0.25=manual / 0.75=auto.
        # Try all known manual-mode values; the first one that changes readback wins.
        initial = self._cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        for val in [1, 0.25, 0]:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, val)
            if self._cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) != initial:
                break
        self._manual_exposure_active = True

    # ── Frame conversion ────────────────────────────────────────────

    def _frame_to_gray(self, frame: np.ndarray) -> np.ndarray:
        """Extract grayscale from raw frame based on format.

        With CONVERT_RGB=0, OpenCV gives us raw sensor data:
        - YUY2: flat (1, W*H*2) or (H, W*2) uint8 — Y at even bytes
        - Y16:  (H, W) uint16
        - GREY: (H, W) uint8
        - BGR:  (H, W, 3) uint8 — when CONVERT_RGB=0 is ignored by backend
        """
        if frame.ndim == 2 and frame.shape == (self._height, self._width):
            return frame

        if frame.ndim == 2 and frame.dtype == np.uint16:
            return frame[:self._height, :self._width]

        # Flat or near-flat YUY2 buffer (e.g. MSMF raw)
        expected_yuy2_bytes = self._width * self._height * 2
        if frame.size == expected_yuy2_bytes and frame.dtype == np.uint8:
            data = frame.reshape(self._height, self._width * 2)
            return data[:, 0::2].copy()

        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame.ndim == 3 and frame.shape[2] == 2:
            return frame[:, :, 0]

        if frame.size == self._width * self._height:
            return frame.reshape(self._height, self._width)
        return frame.flatten()[:self._width * self._height].reshape(
            self._height, self._width
        )

    # ── Capture ─────────────────────────────────────────────────────

    def capture(self) -> np.ndarray:
        """Capture one frame as uint16 grayscale."""
        if not self._running or self._cap is None:
            raise RuntimeError("Camera is not running. Call start() first.")

        self._apply_deferred()
        frame = self._read_valid_frame()
        if frame is None:
            raise RuntimeError("Failed to capture frame")

        self._frame_count += 1

        if self._frame_count == 1:
            print(f"[RAW] shape={frame.shape}, dtype={frame.dtype}, size={frame.size}")

        gray = self._frame_to_gray(frame)

        if self._frame_count <= 5:
            print(f"[Frame {self._frame_count}] {gray.shape} "
                  f"min={gray.min()} max={gray.max()} mean={gray.mean():.1f}")

        in_max = 65535 if gray.dtype == np.uint16 else 255
        out = scale_to_uint16_full_scale(gray, in_max)
        if self._flip_horizontal:
            out = mirror_horizontal(out)
        return out

    def _read_valid_frame(self) -> np.ndarray | None:
        """Read a frame, skipping black frames from long-exposure buffer gaps.

        If every retry is black, the scene is dark (lens cap, dark reference):
        that last frame is returned, since it is data.
        """
        delay = max(_READ_RETRY_DELAY, self._exposure / 1_000_000.0 * 1.5)
        last_black: np.ndarray | None = None
        for _ in range(_READ_RETRIES):
            ret, frame = self._cap.read()
            if not ret or frame is None or frame.size == 0:
                time.sleep(delay)
                continue
            if float(np.mean(frame)) >= _BLACK_FRAME_THRESHOLD:
                return frame
            last_black = frame
            time.sleep(delay)
        return last_black
