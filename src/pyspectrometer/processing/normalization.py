"""Pipeline processor that normalizes spectrum intensity."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .base import ProcessorInterface

if TYPE_CHECKING:
    from ..core.spectrum import SpectrumData

MODES = ("none", "max", "sum")
ACC_MODES = ("max", "sum")

ICON_FOR_MODE: dict[str, str] = {
    "none": "norm_none",
    "max": "norm_max",
    "sum": "norm_sum",
}


class NormalizationProcessor(ProcessorInterface):
    """Normalize spectrum intensity by max or sum within the viewport range.

    The normalization factor is computed from the visible (viewport) slice
    of the intensity array, then applied to the *entire* array so panning
    produces smooth transitions rather than discontinuous jumps.
    """

    def __init__(self) -> None:
        self._mode: str = "none"
        self._x_start: float = 0.0
        self._x_end: float = 0.0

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

    def process(self, data: "SpectrumData") -> "SpectrumData":
        if self._mode == "none":
            return data

        intensity = data.intensity
        n = len(intensity)
        i0 = max(0, int(self._x_start))
        i1 = min(n, int(self._x_end) + 1)
        if i1 <= i0:
            visible = intensity
        else:
            visible = intensity[i0:i1]

        factor = self._factor(visible)
        if factor <= 0 or not np.isfinite(factor):
            return data

        normalized = (intensity / factor).astype(np.float32)
        result = data.with_intensity(normalized)
        result.y_axis_intensity = None
        return result

    def _factor(self, visible: np.ndarray) -> float:
        if self._mode == "max":
            return float(np.max(np.abs(visible)))
        return float(np.sum(np.abs(visible)))
