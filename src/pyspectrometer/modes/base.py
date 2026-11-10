"""Base class for operating modes."""

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np

if TYPE_CHECKING:
    from ..core.calibration import GraticuleData
    from ..core.mode_context import ModeContext
    from ..core.spectrum import SpectrumData

from ..processing.normalization import ACC_MODES, ICON_FOR_MODE, MODES, NormalizationProcessor


class ModeType(Enum):
    """Available operating modes."""

    CALIBRATION = auto()
    MEASUREMENT = auto()
    RAMAN = auto()
    COLORSCIENCE = auto()


@dataclass
class ModeState:
    """Common state shared across modes."""

    # Spectrum capture
    frozen: bool = False
    integration_mode: Literal["none", "avg", "acc"] = "none"
    accumulated_frames: int = 0
    accumulated_intensity: np.ndarray | None = None

    # Auto controls
    auto_gain_enabled: bool = False
    auto_gain_target_min: int = 200
    auto_gain_target_max: int = 240

    # GPIO
    lamp_enabled: bool = False


@dataclass(frozen=True)
class ReferenceSettings:
    """Acquisition settings in force when a dark or white reference was captured.

    A ratio (S − D)/(W − D) is only valid when sample and references share the
    same exposure and gain; these are compared against the live camera.
    """

    exposure_us: int | None
    gain: float | None
    frames: int
    lamp_pct: float | None
    captured_at: float

    def matches(self, exposure_us: int | None, gain: float | None) -> bool:
        same_exposure = self.exposure_us is None or exposure_us == self.exposure_us
        same_gain = self.gain is None or (gain is not None and abs(gain - self.gain) < 1e-6)
        return same_exposure and same_gain

    def metadata(self, prefix: str) -> dict[str, str | None]:
        return {
            f"{prefix}_exposure_us": None if self.exposure_us is None else str(self.exposure_us),
            f"{prefix}_gain": None if self.gain is None else f"{self.gain:.2f}",
            f"{prefix}_frames": str(self.frames),
            f"{prefix}_lamp_pct": None if self.lamp_pct is None else f"{self.lamp_pct:.1f}",
            f"{prefix}_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.captured_at)),
        }


@dataclass
class ButtonDefinition:
    """Definition of a button for the mode's control bar."""

    label: str
    action_name: str
    is_toggle: bool = False
    shortcut: str = ""
    row: int = 1
    icon_type: str = ""  # e.g. "playback" for freeze button


class BaseMode(ABC):
    """Abstract base class for operating modes.

    Each mode defines its own:
    - Control bar buttons
    - Processing pipeline modifications
    - Overlay rendering
    - State management
    """

    def __init__(self):
        """Initialize base mode."""
        self.state = ModeState()
        self._callbacks: dict[str, Callable[[], None]] = {}
        self._ctx: ModeContext | None = None
        self._normalization: NormalizationProcessor | None = None
        self._reference_settings: dict[str, ReferenceSettings] = {}
        self._last_acquisition: tuple[int | None, float | None] | None = None

    # ------------------------------------------------------------------
    # Reference capture bookkeeping (dark / white)
    # ------------------------------------------------------------------

    @property
    def references_active(self) -> bool:
        """True while any dark or white reference is held."""
        return bool(self._reference_settings)

    def reset_accumulation(self) -> None:
        """Restart Avg/Acc from the next frame (mode stays on)."""
        self.state.accumulated_frames = 0
        self.state.accumulated_intensity = None

    def note_acquisition(self, exposure_us: int | None, gain: float | None) -> None:
        """Called per frame with the camera settings; a change restarts Avg/Acc.

        Frames taken at different exposure or gain are not on one scale, so they
        must never be averaged together.
        """
        current = (exposure_us, gain)
        if self._last_acquisition is not None and current != self._last_acquisition:
            self.reset_accumulation()
        self._last_acquisition = current

    def record_reference(self, ctx: "ModeContext", kind: str) -> ReferenceSettings:
        """Snapshot settings for a just-captured reference; restart Avg/Acc; lock AE/AG."""
        lamp_pct = ctx.display.get_led_intensity_value() if self.state.lamp_enabled else None
        exposure = getattr(ctx.camera, "exposure", None)
        gain = getattr(ctx.camera, "gain", None)
        snap = ReferenceSettings(
            exposure_us=None if exposure is None else int(exposure),
            gain=None if gain is None else float(gain),
            frames=max(1, self.state.accumulated_frames),
            lamp_pct=None if lamp_pct is None else float(lamp_pct),
            captured_at=time.time(),
        )
        self._reference_settings[kind] = snap
        self.reset_accumulation()
        for flag, button in (("auto_gain_enabled", "auto_gain"),
                             ("auto_exposure_enabled", "auto_exposure")):
            if getattr(ctx, flag, False):
                setattr(ctx, flag, False)
                ctx.display.set_button_active(button, False)
                print(f"[REF] {button} switched off: references need fixed exposure/gain")
        return snap

    def forget_reference(self, kind: str | None = None) -> None:
        """Drop one reference snapshot, or all when *kind* is None."""
        if kind is None:
            self._reference_settings.clear()
        else:
            self._reference_settings.pop(kind, None)

    def reference_mismatch(self, ctx: "ModeContext") -> str | None:
        """Names of references taken at other exposure/gain than the camera now, else None."""
        exposure = getattr(ctx.camera, "exposure", None)
        gain = getattr(ctx.camera, "gain", None)
        stale = [
            kind
            for kind, snap in sorted(self._reference_settings.items())
            if not snap.matches(None if exposure is None else int(exposure), gain)
        ]
        return ", ".join(stale) if stale else None

    def reference_metadata(self, ctx: "ModeContext") -> dict[str, str | None]:
        """CSV header fields: each reference's settings and whether they match now."""
        out: dict[str, str | None] = {}
        for kind, snap in sorted(self._reference_settings.items()):
            out.update(snap.metadata(kind.capitalize()))
        if self._reference_settings:
            mismatch = self.reference_mismatch(ctx)
            out["Reference_settings_match"] = "yes" if mismatch is None else f"no ({mismatch})"
        return out

    @staticmethod
    def acquisition_metadata(ctx: "ModeContext") -> dict[str, str | None]:
        """Exposure/gain the sensor reported for the last frame, when the backend reads them back."""
        exposure = getattr(ctx.camera, "actual_exposure", None)
        gain = getattr(ctx.camera, "actual_gain", None)
        return {
            "Exposure_actual": None if exposure is None else str(exposure),
            "Gain_actual": None if gain is None else f"{gain:.2f}",
        }

    def set_normalization(self, proc: NormalizationProcessor) -> None:
        """Attach the pipeline normalization processor (called by spectrometer before setup).

        Normalisation is bypassed while this mode outputs a dark/white ratio.
        """
        self._normalization = proc
        proc.bypass_when(lambda: self.reference_ratio_active)

    @staticmethod
    def normalization_button(row: int = 1) -> ButtonDefinition:
        """Standard normalization cycling button for inclusion in mode button lists."""
        return ButtonDefinition("Nrm", "cycle_norm", shortcut="n", row=row, icon_type="norm_none")

    @property
    @abstractmethod
    def mode_type(self) -> ModeType:
        """Get the mode type."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Get human-readable mode name."""
        pass

    @abstractmethod
    def get_buttons(self) -> list[ButtonDefinition]:
        """Get button definitions for this mode's control bar.

        Returns:
            List of button definitions for row 1 and row 2
        """
        pass

    @property
    def preview_modes(self) -> list[str]:
        """Ordered preview modes cycled by the Prev button.

        Subclasses override to add or remove modes.
        Available renderer cases: "window" (crop bands), "spectrum" (wavelength bar), "full", "none"
        """
        return ["window", "spectrum", "full", "none"]

    @abstractmethod
    def process_spectrum(
        self,
        intensity: np.ndarray,
        wavelengths: np.ndarray,
    ) -> np.ndarray:
        """Process spectrum data according to mode logic.

        Args:
            intensity: Raw intensity array
            wavelengths: Wavelength array

        Returns:
            Processed intensity array
        """
        pass

    @property
    def reference_ratio_active(self) -> bool:
        """True when ``process_spectrum`` outputs a dark/white ratio (T, R or absorbance).

        The instrument response cancels in a ratio, so sensitivity correction must
        not be applied on top of it. Modes with a white reference override this.
        """
        return False

    def sensitivity_applies(self, ctx: "ModeContext") -> bool:
        """Whether the S correction is applied to this mode's output right now."""
        return bool(ctx.sensitivity_correction_enabled) and not self.reference_ratio_active

    def apply_sensitivity(
        self,
        intensity: np.ndarray,
        wavelengths: np.ndarray,
        ctx: "ModeContext",
    ) -> np.ndarray:
        """Apply the spectral sensitivity correction to an emissive trace, else pass through."""
        engine = getattr(ctx, "sensitivity_engine", None)
        if engine is None or not self.sensitivity_applies(ctx):
            return intensity
        return engine.apply(intensity, wavelengths)

    @abstractmethod
    def get_overlay(
        self,
        wavelengths: np.ndarray,
        graph_height: int,
    ) -> tuple[np.ndarray, tuple[int, int, int]] | None:
        """Get overlay spectrum to render on graph.

        Args:
            wavelengths: Current wavelength calibration array
            graph_height: Height of the graph in pixels

        Returns:
            Tuple of (intensity array scaled to graph height, BGR color) or None
        """
        pass

    def on_start(self, ctx: "ModeContext") -> None:
        """Called when the main loop starts. Override for mode-specific startup (e.g. default source)."""
        pass

    def transform_spectrum_data(self, data: "SpectrumData") -> "SpectrumData":
        """Transform spectrum data for display/export. Override for Raman (wavelength→wavenumber)."""
        return data

    def get_graticule(self, data: "SpectrumData") -> Optional["GraticuleData"]:
        """Custom graticule for display. Override for Raman (wavenumber axis). Returns None to use calibration default."""
        return None

    def update_display(
        self,
        ctx: "ModeContext",
        processed: "SpectrumData",
        graph_height: int,
    ) -> None:
        """Update overlay and status. Override in subclasses. Default: clear overlays, legacy ref if available."""
        ctx.display.state.graph_click_behavior = "default"
        ctx.display.set_mode_overlay(None)
        ctx.display.set_sensitivity_overlay(None)
        if ctx.reference_manager is not None:
            ref_intensity = ctx.reference_manager.get_interpolated(
                processed.wavelengths, processed.intensity
            )
            ctx.display.state.reference_spectrum = ref_intensity

    def setup(self, ctx: "ModeContext") -> None:
        """Register handlers using the given context. Subclasses override to add mode-specific handlers."""
        self._ctx = ctx
        self._register_common_handlers()

    def _register_common_handlers(self) -> None:
        """Register handlers for buttons common to all modes."""
        ctx = self._ctx
        if ctx is None:
            return
        self.register_callback("quit", ctx.quit_app)
        self.register_callback("capture_peak", lambda: self._on_toggle_hold())
        self.register_callback("cycle_preview", lambda: ctx.display.cycle_preview_mode())
        self.register_callback("show_gain_slider", lambda: self._on_toggle_gain_slider())
        self.register_callback("show_exposure_slider", lambda: self._on_toggle_exposure_slider())
        self.register_callback("show_zoom_x_slider", lambda: self._on_toggle_zoom_x_slider())
        self.register_callback("show_zoom_y_slider", lambda: self._on_toggle_zoom_y_slider())
        self.register_callback("show_spectrum_bars", lambda: self._on_toggle_spectrum_bars())
        self.register_callback("show_peaks", lambda: self._on_toggle_show_peaks())
        self.register_callback("clear_peak_region", lambda: self._on_clear_peak_region())
        self.register_callback("auto_gain", lambda: self._on_toggle_auto_gain())
        self.register_callback("auto_exposure", lambda: self._on_toggle_auto_exposure())
        self.register_callback("toggle_sensitivity", lambda: self._on_toggle_sensitivity())
        self.register_callback("cycle_norm", lambda: self._on_cycle_normalization())
        self.register_callback("lamp_toggle", self._on_toggle_lamp_common)
        ctx.display.register_slider_callbacks(
            gain_cb=lambda v: setattr(ctx.camera, "gain", v),
            exposure_cb=lambda v: setattr(ctx.camera, "exposure", int(v)),
            led_intensity_cb=self._on_led_intensity_hw,
        )
        ctx.display.set_gain_value(ctx.camera.gain)
        ctx.display.set_exposure_value(getattr(ctx.camera, "exposure", 10000))
        ctx.display.set_button_active("show_peaks", ctx.display.is_peaks_visible())
        ctx.display.set_button_active("show_zoom_x_slider", ctx.display.is_zoom_x_slider_visible())
        ctx.display.set_button_active("show_zoom_y_slider", ctx.display.is_zoom_y_slider_visible())
        ctx.display.set_button_active("toggle_sensitivity", ctx.sensitivity_correction_enabled)
        if self._normalization is not None:
            mode = self._normalization.mode
            ctx.display.set_button_icon("cycle_norm", ICON_FOR_MODE[mode])
            ctx.display.set_status("Nrm", mode)
        ctx.display.reset_graph_y_autoscale()

    def _sync_lamp_control_bar(self, ctx: "ModeContext") -> None:
        """Match Lamp button and LED slider to ``self.state.lamp_enabled`` (modes with a Lamp control)."""
        bar = ctx.display.control_bar
        if bar.get_button("lamp_toggle") is None:
            return
        ctx.display.set_button_active("lamp_toggle", self.state.lamp_enabled)
        ctx.display.show_led_slider(self.state.lamp_enabled)

    def _on_toggle_lamp_common(self) -> None:
        """Toggle lamp UI and drive the spectrometer lamp GPIO on Raspberry Pi Zero only."""
        ctx = self._ctx
        if ctx is None:
            return
        self.state.lamp_enabled = not self.state.lamp_enabled
        ctx.display.show_led_slider(self.state.lamp_enabled)
        ctx.display.set_button_active("lamp_toggle", self.state.lamp_enabled)
        pct = ctx.display.get_led_intensity_value() if self.state.lamp_enabled else 0.0
        from ..hardware.led import apply_board_lamp

        apply_board_lamp(self.state.lamp_enabled, pct)
        print(f"[LAMP] {'ON' if self.state.lamp_enabled else 'OFF'}")

    def _on_led_intensity_hw(self, value: float) -> None:
        """Update hardware PWM when the LED slider moves while the lamp is on."""
        if not self.state.lamp_enabled:
            return
        from ..hardware.led import apply_board_lamp

        apply_board_lamp(True, value)

    def _on_toggle_hold(self) -> None:
        """Toggle peak hold."""
        ctx = self._ctx
        if ctx is None:
            return
        ctx.display.state.hold_peaks = not ctx.display.state.hold_peaks
        ctx.display.set_button_active("capture_peak", ctx.display.state.hold_peaks)
        if not ctx.display.state.hold_peaks:
            ctx.held_intensity = None
        print(f"[HOLD] Peak hold {'ON' if ctx.display.state.hold_peaks else 'OFF'}")

    def _on_toggle_gain_slider(self) -> None:
        """Toggle gain slider visibility."""
        ctx = self._ctx
        if ctx is None:
            return
        visible = ctx.display.toggle_gain_slider()
        ctx.display.set_button_active("show_gain_slider", visible)
        print(f"[GAIN] Gain slider: {'VISIBLE' if visible else 'HIDDEN'}")

    def _on_toggle_exposure_slider(self) -> None:
        """Toggle exposure slider visibility."""
        ctx = self._ctx
        if ctx is None:
            return
        visible = ctx.display.toggle_exposure_slider()
        ctx.display.set_button_active("show_exposure_slider", visible)
        print(f"[EXPOSURE] Exposure slider: {'VISIBLE' if visible else 'HIDDEN'}")

    def _on_toggle_zoom_x_slider(self) -> None:
        """Toggle horizontal zoom slider visibility."""
        ctx = self._ctx
        if ctx is None:
            return
        visible = ctx.display.toggle_zoom_x_slider()
        ctx.display.set_button_active("show_zoom_x_slider", visible)
        print(f"[ZOOM] X slider: {'VISIBLE' if visible else 'HIDDEN'}")

    def _on_toggle_zoom_y_slider(self) -> None:
        """Toggle vertical zoom slider visibility."""
        ctx = self._ctx
        if ctx is None:
            return
        visible = ctx.display.toggle_zoom_y_slider()
        ctx.display.set_button_active("show_zoom_y_slider", visible)
        print(f"[ZOOM] Y slider: {'VISIBLE' if visible else 'HIDDEN'}")

    def _on_toggle_spectrum_bars(self) -> None:
        """Toggle vertical colored bars on spectrum graph."""
        ctx = self._ctx
        if ctx is None:
            return
        visible = ctx.display.toggle_spectrum_bars()
        ctx.display.set_button_active("show_spectrum_bars", visible)
        print(f"[BARS] Spectrum bars: {'ON' if visible else 'OFF'}")

    def _on_toggle_show_peaks(self) -> None:
        """Toggle peak labels and vertical lines visibility."""
        ctx = self._ctx
        if ctx is None:
            return
        visible = ctx.display.toggle_peaks_visible()
        ctx.display.set_button_active("show_peaks", visible)
        print(f"[PEAKS] Peak display: {'ON' if visible else 'OFF'}")

    def _on_clear_peak_region(self) -> None:
        """Clear the click-to-include peak region."""
        ctx = self._ctx
        if ctx is None:
            return
        ctx.display.clear_peak_include_region()
        print("[PEAK] Cleared peak include region")

    def _auto_control_locked(self, ctx: "ModeContext", button: str) -> bool:
        """AE/AG stay off while references are held: a ratio needs fixed exposure/gain."""
        if not self.references_active:
            return False
        ctx.display.set_button_active(button, False)
        print(f"[REF] {button} locked off while dark/white references are set; clear them first")
        return True

    def _on_toggle_auto_gain(self) -> None:
        """Toggle auto gain."""
        ctx = self._ctx
        if ctx is None:
            return
        if not ctx.auto_gain_enabled and self._auto_control_locked(ctx, "auto_gain"):
            return
        ctx.auto_gain_enabled = not ctx.auto_gain_enabled
        ctx.display.set_button_active("auto_gain", ctx.auto_gain_enabled)
        print(f"[AUTO_GAIN] Auto gain: {'ON' if ctx.auto_gain_enabled else 'OFF'}")

    def _on_toggle_auto_exposure(self) -> None:
        """Toggle auto exposure."""
        ctx = self._ctx
        if ctx is None:
            return
        if not ctx.auto_exposure_enabled and self._auto_control_locked(ctx, "auto_exposure"):
            return
        ctx.auto_exposure_enabled = not ctx.auto_exposure_enabled
        ctx.display.set_button_active("auto_exposure", ctx.auto_exposure_enabled)
        print(f"[AUTO_EXPOSURE] Auto exposure: {'ON' if ctx.auto_exposure_enabled else 'OFF'}")

    def _on_toggle_sensitivity(self) -> None:
        """Toggle CMOS sensitivity correction."""
        ctx = self._ctx
        if ctx is None:
            return
        ctx.sensitivity_correction_enabled = not ctx.sensitivity_correction_enabled
        ctx.display.set_button_active("toggle_sensitivity", ctx.sensitivity_correction_enabled)
        ctx.display.reset_graph_y_autoscale()
        print(f"[SENSITIVITY] Correction: {'ON' if ctx.sensitivity_correction_enabled else 'OFF'}")

    def _on_cycle_normalization(self) -> None:
        """Cycle the pipeline normalization mode and update the button icon."""
        ctx = self._ctx
        if ctx is None or self._normalization is None:
            return
        allowed = ACC_MODES if self.state.integration_mode == "acc" else MODES
        new = self._normalization.cycle(allowed)
        ctx.display.set_button_icon("cycle_norm", ICON_FOR_MODE[new])
        ctx.display.set_status("Nrm", new)
        ctx.display.reset_graph_y_autoscale()
        print(f"[NORM] Normalization: {new}")

    def _sync_normalization_for_acc(self) -> None:
        """If acc mode just started and normalization is 'none', auto-switch to 'max'."""
        if self._normalization is None or self._ctx is None:
            return
        if self.state.integration_mode == "acc" and self._normalization.mode == "none":
            self._normalization.mode = "max"
            self._ctx.display.set_button_icon("cycle_norm", ICON_FOR_MODE["max"])
            self._ctx.display.set_status("Nrm", "max")
            self._ctx.display.reset_graph_y_autoscale()

    def register_callback(self, action_name: str, callback: Callable[[], None]) -> None:
        """Register a callback for a button action."""
        self._callbacks[action_name] = callback

    def handle_action(self, action_name: str) -> bool:
        """Handle a button action.

        Returns:
            True if action was handled
        """
        callback = self._callbacks.get(action_name)
        if callback is not None:
            callback()
            return True
        return False

    def acq_label(self, hold_peaks: bool = False) -> str:
        """Acquisition mode label for CSV metadata at the moment of capture.

        Reflects the active integration/peak-hold state so exported headers
        record exactly how many frames were averaged/accumulated when a
        reference or measured SPD was captured.
        """
        if hold_peaks:
            return "PEAK"
        match self.state.integration_mode:
            case "avg":
                return f"AVG {self.state.accumulated_frames}"
            case "acc":
                return f"ACC {self.state.accumulated_frames}"
            case _:
                return "LIVE"

    def toggle_freeze(self) -> bool:
        """Toggle spectrum freeze state."""
        self.state.frozen = not self.state.frozen
        return self.state.frozen

    def toggle_averaging(self) -> bool:
        """Toggle averaging mode (mutually exclusive with accumulation)."""
        if self.state.integration_mode == "avg":
            self.state.integration_mode = "none"
            self.state.accumulated_frames = 0
            self.state.accumulated_intensity = None
            return False
        self.state.integration_mode = "avg"
        self.state.accumulated_frames = 0
        self.state.accumulated_intensity = None
        return True

    def toggle_accumulation(self) -> bool:
        """Toggle accumulation mode (mutually exclusive with averaging)."""
        if self.state.integration_mode == "acc":
            self.state.integration_mode = "none"
            self.state.accumulated_frames = 0
            self.state.accumulated_intensity = None
            return False
        self.state.integration_mode = "acc"
        self.state.accumulated_frames = 0
        self.state.accumulated_intensity = None
        return True

    def accumulate_spectrum(self, intensity: np.ndarray) -> np.ndarray:
        """Add a frame to the running sum and return the **per-frame mean**.

        Avg and Acc both return ``sum / N``, so references, ratios and saved
        "measured" values are always in single-frame units, whatever N was when
        each one was captured. Acc differs only on screen: emissive traces are
        shown as ``N × (mean − dark)`` (see ``acc_display_scale``).
        """
        if self.state.integration_mode == "none":
            return intensity

        frame = intensity.astype(np.float64)
        if self.state.accumulated_intensity is None:
            self.state.accumulated_intensity = frame
            self.state.accumulated_frames = 1
        else:
            self.state.accumulated_intensity = self.state.accumulated_intensity + frame
            self.state.accumulated_frames += 1

        return (self.state.accumulated_intensity / self.state.accumulated_frames).astype(
            np.float32
        )

    @property
    def acc_display_scale(self) -> float:
        """Factor for showing an accumulated emissive trace: N in Acc mode, else 1."""
        if self.state.integration_mode == "acc" and self.state.accumulated_frames > 0:
            return float(self.state.accumulated_frames)
        return 1.0

    def _get_raw(self, ctx: "ModeContext") -> np.ndarray | None:
        """Spectrum value suitable for dark/white reference capture.

        Returns the post-accumulation, pre-correction value: the per-frame mean
        in Avg and Acc, so references taken in any mode share one scale.
        """
        if ctx.last_intensity_accumulated is not None:
            return ctx.last_intensity_accumulated
        return ctx.last_raw_intensity

    def calculate_auto_gain_adjustment(
        self,
        current_max: float,
        current_gain: float,
        step: float = 0.5,
    ) -> float:
        """Calculate gain adjustment for auto-gain.

        Args:
            current_max: Current maximum intensity
            current_gain: Current camera gain
            step: Gain adjustment step

        Returns:
            New gain value
        """
        if not self.state.auto_gain_enabled:
            return current_gain

        target_min = self.state.auto_gain_target_min
        target_max = self.state.auto_gain_target_max

        if current_max > target_max:
            return max(0, current_gain - step)
        elif current_max < target_min:
            return min(50, current_gain + step)

        return current_gain
