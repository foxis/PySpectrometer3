"""Pipeline processor that normalizes spectrum intensity."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from .base import ProcessorInterface

if TYPE_CHECKING:
    from ..core.spectrum import SpectrumData

MODES = ("none", "max", "log")
ACC_MODES = ("max", "log")

ICON_FOR_MODE: dict[str, str] = {
    "none": "norm_none",
    "max": "norm_max",
    "log": "norm_log",
}

LOG_DYNAMIC_RANGE_DB = 60.0


class NormalizationProcessor(ProcessorInterface):
    """Normalize spectrum intensity by max or log-scale within the viewport.

    The normalization factor is computed from the visible (viewport) slice
    of the intensity array, then applied to the *entire* array so panning
    produces smooth transitions rather than discontinuous jumps.
    """

    def __init__(self) -> None:
        self._mode: str = "none"
        self._x_start: float = 0.0
        self._x_end: float = 0.0
        self._bypass: Callable[[], bool] | None = None

    def bypass_when(self, predicate: Callable[[], bool] | None) -> None:
        """Skip normalisation while *predicate* is true.

        Used for ratio outputs (T, R, absorbance): they are already in physical
        units, and rescaling them would make the minimum OD read 0.
        """
        self._bypass = predicate

    @property
    def name(self) -> str:
        return "Normalization"

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in MODES:
            raise ValueError(f"Unknown normalization mode: {value!r}")
        self._mode = value

    def set_viewport_range(self, x_start: float, x_end: float) -> None:
        """Update the viewport pixel range (called each frame before pipeline.run)."""
        self._x_start = x_start
        self._x_end = x_end

    def cycle(self, allowed: Sequence[str] | None = None) -> str:
        """Advance to the next mode from *allowed* and return it."""
        pool = list(allowed) if allowed else list(MODES)
        idx = pool.index(self._mode) if self._mode in pool else -1
        self._mode = pool[(idx + 1) % len(pool)]
        return self._mode

    # ------------------------------------------------------------------

    def _viewport_slice(self, intensity: np.ndarray) -> np.ndarray:
        n = len(intensity)
        i0 = max(0, int(self._x_start))
        i1 = min(n, int(self._x_end) + 1)
        if i1 <= i0:
            return intensity
        return intensity[i0:i1]

    def process(self, data: "SpectrumData") -> "SpectrumData":
        if self._mode == "none" or (self._bypass is not None and self._bypass()):
            return data

        intensity = data.intensity
        visible = self._viewport_slice(intensity)
        peak = float(np.max(np.abs(visible)))
        if peak <= 0 or not np.isfinite(peak):
            return data

        if self._mode == "log":
            normalized = self._log_normalize(intensity, peak)
        else:
            normalized = (intensity / peak).astype(np.float32)

        result = data.with_intensity(normalized)
        result.y_axis_intensity = None
        return result

    @staticmethod
    def _log_normalize(intensity: np.ndarray, peak: float) -> np.ndarray:
        """Map intensity to [0, 1] via dB scale with fixed dynamic range."""
        floor = 10.0 ** (-LOG_DYNAMIC_RANGE_DB / 10.0)
        ratio = np.clip(intensity / peak, floor, None)
        db = 10.0 * np.log10(ratio)
        return np.clip((db + LOG_DYNAMIC_RANGE_DB) / LOG_DYNAMIC_RANGE_DB, 0.0, 1.0).astype(
            np.float32
        )
