"""Picamera2 capture backend for Raspberry Pi cameras."""

import cv2
import numpy as np

from ..config import CameraConfig
from .base import CameraInterface, mirror_horizontal, scale_to_uint16_full_scale


class Capture(CameraInterface):
    """Camera capture implementation using Picamera2.

    This backend is designed for Raspberry Pi camera modules and uses
    the Picamera2 library for capture.

    Supports both color (RGB888) and monochrome (Y10/Y16) modes.
    Monochrome mode provides higher bit depth (10-bit or 16-bit)
    for better dynamic range.
    """

    def __init__(self, camera: CameraConfig) -> None:
        """Initialize Picamera2 capture from :class:`CameraConfig`."""
        self._config = camera
        self._width = camera.frame_width
        self._height = camera.frame_height
        self._gain = camera.gain
        self._exposure = 10000  # Default exposure in microseconds
        self._fps = camera.fps
        self._monochrome = camera.monochrome
        bd = camera.bit_depth
        self._bit_depth = bd if bd in (10, 16) else 10
        self._flip_horizontal = camera.flip_horizontal
        self._running = False
        self._camera: Picamera2 | None = None
        self._actual_bit_depth: int = 8
        self._actual_exposure: int | None = None
        self._actual_gain: float | None = None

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
        if self._camera is not None and self._running:
            self._camera.set_controls({"AnalogueGain": self._gain})

    @property
    def exposure(self) -> int:
        """Get exposure time in microseconds."""
        return self._exposure

    @exposure.setter
    def exposure(self, value: int) -> None:
        """Set exposure time in microseconds. No upper cap here; driver limits apply. Min 100 µs."""
        self._exposure = max(100, value)
        if self._camera is not None and self._running:
            self._camera.set_controls({"ExposureTime": self._exposure})

    @property
    def actual_exposure(self) -> int | None:
        """Exposure (µs) the sensor reported for the last captured frame."""
        return self._actual_exposure

    @property
    def actual_gain(self) -> float | None:
        """Analogue gain the sensor reported for the last captured frame."""
        return self._actual_gain

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def bit_depth(self) -> int:
        """Get actual bit depth being used."""
        return self._actual_bit_depth

    @property
    def is_monochrome(self) -> bool:
        """Check if camera is in monochrome mode."""
        return self._monochrome

    @property
    def flip_horizontal(self) -> bool:
        return self._flip_horizontal

    @flip_horizontal.setter
    def flip_horizontal(self, value: bool) -> None:
        self._flip_horizontal = bool(value)

    def start(self) -> None:
        """Start Picamera2 capture."""
        if self._running:
            return

        try:
            from picamera2 import Picamera2
        except ImportError as e:
            raise ImportError(
                "Picamera2 is required for this capture backend. "
                "Install it with: pip install picamera2"
            ) from e

        self._camera = Picamera2()
        self._use_raw = False  # Track if we're using raw capture

        # Log camera info and sensor modes
        sensor_modes = self._camera.sensor_modes
        print(f"Camera: {self._camera.camera_properties.get('Model', 'Unknown')}")
        print(f"Available sensor modes ({len(sensor_modes)}):")
        for i, mode in enumerate(sensor_modes):
            fmt = mode.get("format", "?")
            size = mode.get("size", (0, 0))
            bit_depth = mode.get("bit_depth", "?")
            print(f"  [{i}] {fmt} {size[0]}x{size[1]} {bit_depth}-bit")

        # Min frame time from fps; max 10 s so exposure can go up to 10 s (driver limit).
        frame_duration_min = 1_000_000 // self._fps
        frame_duration_max = 10_000_000  # 10 s (manual); auto caps at 1 s in AutoExposureController
        video_config = self._configure(frame_duration_min, frame_duration_max)

        self._camera.configure(video_config)

        # Log actual configuration
        config = self._camera.camera_configuration()
        main_config = config.get("main", {})
        sensor_config = config.get("sensor", {})
        raw_config = config.get("raw", {})

        print(f"Main stream: {main_config.get('format', '?')} {main_config.get('size', '?')}")
        if raw_config:
            print(f"Raw stream: {raw_config.get('format', '?')} {raw_config.get('size', '?')}")
        print(f"Sensor bit depth: {sensor_config.get('bit_depth', '?')}")
        print(f"Actual bit depth used: {self._actual_bit_depth}, Use raw: {self._use_raw}")

        self._camera.start()

        self._running = True

    def _controls(self, frame_duration_min: int, frame_duration_max: int) -> dict:
        """Start-up controls: manual exposure and gain from the first frame (AE/AGC off).

        Dark/white/sample ratios assume one exposure and gain; leaving libcamera's
        auto exposure on would let the shutter drift while the app reports its value.
        """
        return {
            "FrameDurationLimits": (frame_duration_min, frame_duration_max),
            "AeEnable": False,
            "ExposureTime": self._exposure,
            "AnalogueGain": self._gain,
        }

    def _configure(self, frame_duration_min: int, frame_duration_max: int) -> dict:
        """Configure based on requested mode and available formats.

        frame_duration_min/max: FrameDurationLimits (µs). Exposure cannot exceed frame duration.
        """
        if not self._monochrome:
            return self._config_color(frame_duration_min, frame_duration_max)
        sensor_modes = self._camera.sensor_modes
        best_mode = self._find_best_monochrome_mode(sensor_modes)
        if best_mode and best_mode.get("bit_depth", 8) >= 10:
            return self._config_raw(best_mode, frame_duration_min, frame_duration_max)
        result = self._try_monochrome_formats(frame_duration_min, frame_duration_max)
        if result is not None:
            return result
        return self._config_color(frame_duration_min, frame_duration_max)

    def _find_best_monochrome_mode(self, sensor_modes: list) -> dict | None:
        """Find best monochrome mode: sufficient bit depth, best match to requested size.

        Among modes meeting bit_depth, prefers the one closest to (width, height).
        Ties broken by preferring higher resolution (more pixels). No hardcoded sizes.
        """
        candidates = [m for m in sensor_modes if m.get("bit_depth", 8) >= self._bit_depth]
        if not candidates:
            return None

        def score(mode: dict) -> tuple:
            w, h = mode.get("size", (0, 0))
            # Prefer match to requested size: smaller distance = better
            dist = abs(w - self._width) + abs(h - self._height)
            # Secondary: prefer more pixels (higher resolution)
            pixels = w * h
            return (dist, -pixels)

        return min(candidates, key=score)

    def _config_raw(
        self, best_mode: dict, frame_duration_min: int, frame_duration_max: int
    ) -> dict:
        """Create config for raw capture (10+ bit)."""
        raw_format = best_mode.get("format")
        raw_size = best_mode.get("size", (self._width, self._height))
        print(f"Using raw capture: {raw_format} {raw_size} {best_mode.get('bit_depth')}-bit")
        self._actual_bit_depth = best_mode.get("bit_depth", 10)
        self._use_raw = True
        # Use raw stream dimensions for capture (main stream stays for display compatibility)
        self._width, self._height = raw_size
        return self._camera.create_video_configuration(
            main={"format": "YUV420", "size": (self._width, self._height)},
            raw={"format": raw_format, "size": raw_size},
            controls=self._controls(frame_duration_min, frame_duration_max),
        )

    def _try_monochrome_formats(
        self, frame_duration_min: int, frame_duration_max: int
    ) -> dict | None:
        """Try Y16, Y10, Y8, YUV420; return config or None."""
        for fmt in ["Y16", "Y10", "Y8", "YUV420"]:
            try:
                config = self._camera.create_video_configuration(
                    main={"format": fmt, "size": (self._width, self._height)},
                    controls=self._controls(frame_duration_min, frame_duration_max),
                )
                match fmt:
                    case "Y16":
                        self._actual_bit_depth = 16
                    case "Y10":
                        self._actual_bit_depth = 10
                    case _:
                        self._actual_bit_depth = 8
                print(f"Using monochrome format: {fmt}")
                return config
            except Exception:
                continue
        return None

    def _config_color(
        self, frame_duration_min: int, frame_duration_max: int
    ) -> dict:
        """Create config for RGB888 color (8-bit)."""
        self._actual_bit_depth = 8
        self._monochrome = False
        print("Using RGB888 (8-bit color)")
        return self._camera.create_video_configuration(
            main={"format": "RGB888", "size": (self._width, self._height)},
            controls=self._controls(frame_duration_min, frame_duration_max),
        )

    def stop(self) -> None:
        """Stop Picamera2 capture."""
        if not self._running:
            return

        if self._camera is not None:
            self._camera.stop()
            self._camera.close()
            self._camera = None

        self._running = False

    def capture(self) -> np.ndarray:
        """Capture a single frame from Picamera2.

        Returns:
            2D uint16 grayscale (H, W), values 0..65535 scaled from native sensor range.

        Raises:
            RuntimeError: If camera is not running
        """
        if not self._running or self._camera is None:
            raise RuntimeError("Camera is not running. Call start() first.")

        request = self._camera.capture_request()
        try:
            if self._use_raw:
                raw_frame = request.make_array("raw")
            else:
                frame = request.make_array("main")
            metadata = request.get_metadata()
        finally:
            request.release()
        exposure = metadata.get("ExposureTime")
        gain = metadata.get("AnalogueGain")
        self._actual_exposure = None if exposure is None else int(exposure)
        self._actual_gain = None if gain is None else float(gain)

        if self._use_raw:
            out = self._process_raw_frame(raw_frame)
        else:
            if self._monochrome and self._actual_bit_depth > 8:
                if frame.dtype == np.uint8 and frame.ndim == 2:
                    frame = frame.view(np.uint16)
                elif frame.dtype == np.uint8 and frame.ndim == 3:
                    frame = frame[:, :, 0].astype(np.uint16)
            elif self._monochrome and frame.ndim == 3:
                frame = (
                    0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]
                ).astype(np.uint8)

            out = frame

            if out.ndim == 3:
                out = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

        in_max = max(1, (1 << self._actual_bit_depth) - 1)
        out = scale_to_uint16_full_scale(out, in_max)
        if self._flip_horizontal:
            out = mirror_horizontal(out)
        return out

    def _process_raw_frame(self, raw_frame: np.ndarray) -> np.ndarray:
        """Process raw frame from sensor to extract monochrome data.

        Raw frames from OV9281 with R10_CSI2P format come as packed 10-bit data.
        The raw frame is typically uint8 with packed pixels that need unpacking,
        or uint16 if the driver already unpacked them.

        For monochrome sensors like OV9281, all pixels are grayscale (no Bayer).

        Args:
            raw_frame: Raw sensor data (uint8 packed or uint16)

        Returns:
            Processed monochrome frame as uint16
        """
        # Log raw frame info on first call for debugging
        if not hasattr(self, "_raw_logged"):
            self._raw_logged = True
            print(f"[RAW] Frame shape: {raw_frame.shape}, dtype: {raw_frame.dtype}")
            print(f"[RAW] Expected: {self._height}x{self._width}, {self._actual_bit_depth}-bit")

        # Already uint16 - use directly (driver unpacked for us)
        if raw_frame.dtype == np.uint16:
            # Crop to expected dimensions (remove stride padding)
            h, w = raw_frame.shape[:2]
            if w > self._width or h > self._height:
                raw_frame = raw_frame[: self._height, : self._width]
            return raw_frame

        # uint8 data needs processing
        if raw_frame.dtype == np.uint8:
            if raw_frame.ndim == 2:
                height, byte_width = raw_frame.shape

                # Calculate expected packed width for 10-bit MIPI CSI-2
                # 4 pixels = 5 bytes, so width/4*5, rounded up
                groups = (self._width + 3) // 4
                min_packed_width = groups * 5

                # Log packing detection once
                if not hasattr(self, "_pack_logged"):
                    self._pack_logged = True
                    print(f"[RAW] byte_width={byte_width}, min_packed={min_packed_width}")

                # Detect packed format: width is significantly larger than pixel width
                # but not exactly 2x (which would indicate simple uint16)
                if byte_width >= min_packed_width and byte_width < self._width * 2:
                    # This is packed 10-bit data - unpack it
                    return self._unpack_raw10(raw_frame, self._width, self._height)
                elif byte_width >= self._width * 2:
                    # Might be uint16 stored as uint8 pairs
                    # View as uint16
                    reshaped = raw_frame.view(np.uint16)
                    if reshaped.shape[1] > self._width:
                        reshaped = reshaped[: self._height, : self._width]
                    return reshaped
                else:
                    # Simple 8-bit grayscale - scale up
                    return raw_frame[: self._height, : self._width].astype(np.uint16) * 4

            if raw_frame.ndim == 3:
                # 3D array - take first channel
                frame = raw_frame[:, :, 0]
                if frame.shape[1] > self._width:
                    frame = frame[: self._height, : self._width]
                return frame.astype(np.uint16) * 4

        # Unknown format - convert and hope for the best
        return np.asarray(raw_frame, dtype=np.uint16)

    def _unpack_raw10(
        self,
        packed: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Unpack 10-bit packed raw data (MIPI CSI-2 format) using vectorized NumPy.

        In packed format, 4 pixels occupy 5 bytes:
        - Byte 0: P0[9:2] (high 8 bits of pixel 0)
        - Byte 1: P1[9:2] (high 8 bits of pixel 1)
        - Byte 2: P2[9:2] (high 8 bits of pixel 2)
        - Byte 3: P3[9:2] (high 8 bits of pixel 3)
        - Byte 4: P3[1:0] | P2[1:0] | P1[1:0] | P0[1:0] (low 2 bits of each)

        Args:
            packed: Packed uint8 array from sensor
            width: Expected output width in pixels
            height: Expected output height in pixels

        Returns:
            Unpacked uint16 array with 10-bit values
        """
        # Number of 4-pixel groups
        groups = width // 4
        bytes_per_row = groups * 5

        # Trim packed array to needed data (remove stride padding)
        packed_height = min(height, packed.shape[0])
        packed = packed[:packed_height, :bytes_per_row]

        # Reshape to groups of 5 bytes: (height, groups, 5)
        packed = packed.reshape(packed_height, groups, 5)

        # Extract high 8 bits of each pixel (first 4 bytes)
        high_bits = packed[:, :, :4].astype(np.uint16)  # (H, G, 4)

        # Extract low 2 bits from byte 4
        low_byte = packed[:, :, 4]  # (H, G)

        # Create low bits array (H, G, 4) - extract 2 bits for each pixel
        low_bits = np.zeros((packed_height, groups, 4), dtype=np.uint16)
        low_bits[:, :, 0] = (low_byte >> 0) & 0x03
        low_bits[:, :, 1] = (low_byte >> 2) & 0x03
        low_bits[:, :, 2] = (low_byte >> 4) & 0x03
        low_bits[:, :, 3] = (low_byte >> 6) & 0x03

        # Combine: pixel = (high << 2) | low
        pixels = (high_bits << 2) | low_bits  # (H, G, 4)

        # Reshape to final image (H, W) - flatten groups
        output = pixels.reshape(packed_height, groups * 4)

        # Pad width if needed (when width % 4 != 0)
        if output.shape[1] < width:
            pad_width = width - output.shape[1]
            output = np.pad(output, ((0, 0), (0, pad_width)), mode="constant")

        # Pad height if needed
        if output.shape[0] < height:
            pad_height = height - output.shape[0]
            output = np.pad(output, ((0, pad_height), (0, 0)), mode="constant")

        return output
