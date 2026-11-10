"""Calibration mode for wavelength calibration.

Respects Avg/Max/Acc like other modes: Max (hold peak) is applied in the capture
pipeline; Avg and Acc are applied via accumulate_spectrum before sensitivity/freeze.

Workflow:
1. Select reference source (FL, Hg, D65, LED)
2. Point spectrometer at light source
3. Use auto-level and auto-shift to fit spectrum in view
4. Optional: MkrM / MkrR — same marker interaction as measurement (add / drag / tap to
   delete). Measured markers use display.marker_lines; reference markers use
   reference_marker_lines. Mutually exclusive placement toggles. MkrR after ≥4
   measured markers. Equal counts (≥4) on CAL dismiss uses manual pairs; else auto.
5. Click AutoCal (works on live or frozen spectrum)
6. Correlation-based optimization finds polynomial that maximizes spectrum
   correlation with reference, regularized for linearity (prism dispersion),
   unless manual assist rules are satisfied (then marker pairs are used).
7. Verify overlay aligns with measured spectrum
8. Save calibration manually when satisfied

Manual calibration (peak matching) via calibrate_from_peaks() for later use.
"""

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.spectrum import SpectrumData
import numpy as np

from ..core.mode_context import ModeContext
from ..data.reference_spectra import (
    REFERENCE_WL_MAX,
    REFERENCE_WL_MIN,
    REFERENCE_WL_SAMPLES,
    ReferenceSource,
    get_reference_name,
    get_reference_spectrum,
)
from ..display.calibration_preview import render as render_calibration_preview
from ..processing.auto_calibrator import calibrate as run_calibration
from ..processing.peak_detection import find_peaks
from ..utils.graph_scale import scale_intensity_to_graph
from .base import BaseMode, ButtonDefinition, ModeType


@dataclass
class CalibrationState:
    """State specific to calibration mode."""

    # Current reference source
    current_source: ReferenceSource = ReferenceSource.FL12

    # Overlay visibility
    overlay_visible: bool = True

    # Detected peaks from measured spectrum
    detected_peaks: list[int] = field(default_factory=list)  # pixel positions

    # Matched calibration points (pixel, wavelength)
    calibration_points: list[tuple[float, float]] = field(default_factory=list)

    # Y-axis shift (for auto-center)
    y_shift: int = 0

    # Frozen spectrum for calibration
    frozen_intensity: np.ndarray | None = None

    # Manual calibration assist toggles (markers: display.marker_lines + reference_marker_lines).
    assist_measured: bool = False
    assist_reference: bool = False


class CalibrationMode(BaseMode):
    """Calibration mode for wavelength calibration."""

    # Reference sources: Hg, D65, A (tungsten 2856 K), fluorescents, LEDs
    SOURCES = [
        ReferenceSource.HG,
        ReferenceSource.D65,
        ReferenceSource.A,
        ReferenceSource.XE_HID,
        ReferenceSource.FL1,
        ReferenceSource.FL2,
        ReferenceSource.FL3,
        ReferenceSource.FL12,
        ReferenceSource.LED,
        ReferenceSource.LED2,
        ReferenceSource.LED3,
    ]

    def __init__(self):
        """Initialize calibration mode."""
        super().__init__()
        self.cal_state = CalibrationState()
        self.state.auto_gain_enabled = True

    def _reference_file_loader(self):
        """Reference CSV loader from mode context (falls back to default in ``get_reference_spectrum``)."""
        if self._ctx is None:
            return None
        return self._ctx.reference_file_loader

    def setup(self, ctx: ModeContext) -> None:
        """Register calibration-specific handlers."""
        super().setup(ctx)
        self._register_calibration_handlers(ctx)

    def _register_calibration_handlers(self, ctx: ModeContext) -> None:
        """Register calibration mode button handlers."""
        for src in self.SOURCES:
            name = f"source_{src.name.lower()}"
            self.register_callback(name, lambda s=src: self._on_select_source(ctx, s))
        self.register_callback("toggle_overlay", lambda: self._on_toggle_overlay(ctx))
        self.register_callback("correct_sensitivity", lambda: self._on_correct_sensitivity(ctx))
        self.register_callback("reset_sensitivity_cmos", lambda: self._on_reset_sensitivity_cmos(ctx))
        self.register_callback("auto_level", lambda: self._on_auto_level(ctx))
        self.register_callback("auto_calibrate", lambda: self._on_auto_calibrate(ctx))
        self.register_callback("reset_calibration", lambda: self._on_reset_calibration(ctx))
        self.register_callback("save_cal", lambda: self._on_save_calibration(ctx))
        self.register_callback("save_spectrum", lambda: self._on_button_save(ctx))
        self.register_callback("load_cal", lambda: self._on_load_calibration(ctx))
        self.register_callback("freeze", lambda: self._on_toggle_freeze(ctx))
        self.register_callback("toggle_flip_horizontal", lambda: self._on_toggle_flip_horizontal(ctx))
        self.register_callback("toggle_averaging", lambda: self._on_toggle_averaging(ctx))
        self.register_callback("toggle_accumulation", lambda: self._on_toggle_accumulation(ctx))
        self.register_callback("toggle_assist_measured", lambda: self._on_toggle_assist_measured(ctx))
        self.register_callback("toggle_assist_reference", lambda: self._on_toggle_assist_reference(ctx))
        self.register_callback("reset_assist_markers", lambda: self._on_reset_assist_markers(ctx))
        ctx.display.set_button_active("toggle_overlay", self.cal_state.overlay_visible)
        ctx.display.set_button_active("freeze", not ctx.frozen_spectrum)
        ctx.display.set_button_active(
            "toggle_flip_horizontal", ctx.calibration.app_config.camera.flip_horizontal
        )

    def on_start(self, ctx: ModeContext) -> None:
        """Select FL12 as default source and update source button states."""
        self.select_source(ReferenceSource.FL12)
        for s in self.SOURCES:
            ctx.display.set_button_active(f"source_{s.name.lower()}", s == ReferenceSource.FL12)
        ctx.display.state.marker_lines.clear()
        ctx.display.state.reference_marker_lines.clear()
        ctx.display.state.calibration_assist_target = "none"
        ctx.display.set_calibration_reference_snap_peaks(None)

    def update_display(
        self,
        ctx: ModeContext,
        processed: "SpectrumData",
        graph_height: int,
    ) -> None:
        """Update calibration overlay and status."""
        self._sync_button_status(ctx)
        xor_assist = self.cal_state.assist_measured ^ self.cal_state.assist_reference
        if xor_assist:
            if self.cal_state.assist_measured:
                ctx.display.state.calibration_assist_target = "measured"
            else:
                ctx.display.state.calibration_assist_target = "reference"
            ctx.display.state.graph_click_behavior = "marker"
            ctx.display.state.snap_to_peaks = True
            if (
                self.cal_state.assist_reference
                and not self.cal_state.assist_measured
                and ctx.last_data is not None
            ):
                wl = ctx.last_data.wavelengths
                ref_spd = get_reference_spectrum(
                    self.cal_state.current_source, wl, file_loader=ctx.reference_file_loader
                )
                ctx.display.set_calibration_reference_snap_peaks(
                    find_peaks(np.asarray(ref_spd, dtype=np.float64), wl)
                )
            else:
                ctx.display.set_calibration_reference_snap_peaks(None)
        else:
            ctx.display.state.calibration_assist_target = "none"
            ctx.display.state.graph_click_behavior = "default"
            ctx.display.set_calibration_reference_snap_peaks(None)
        ctx.display.set_graph_click_callback(None)
        ctx.display.set_graph_post_draw(None)
        overlay = self.get_overlay(processed.wavelengths, graph_height)
        ctx.display.set_mode_overlay(overlay)
        eng = ctx.sensitivity_engine
        sensitivity_overlay = (
            eng.get_curve_for_display(processed.wavelengths, graph_height)
            if ctx.sensitivity_correction_enabled and eng is not None
            else None
        )
        ctx.display.set_sensitivity_overlay(sensitivity_overlay)
        ctx.display.set_status("Ref", self.get_current_source_name())
        if ctx.frozen_spectrum:
            ctx.display.set_status("Status", "FROZEN")
        elif self.state.integration_mode != "none":
            ctx.display.set_status(
                "Status", f"{self.state.integration_mode.upper()}:{self.state.accumulated_frames}"
            )
        else:
            ctx.display.set_status("Status", "LIVE")

    def _sync_button_status(self, ctx: ModeContext) -> None:
        """Sync button active state from model to display (Max, Avg, Acc, G, E, AG, AE, S, sources, Overlay, Play)."""
        for s in self.SOURCES:
            ctx.display.set_button_active(
                f"source_{s.name.lower()}", s == self.cal_state.current_source
            )
        ctx.display.set_button_active("capture_peak", ctx.display.state.hold_peaks)
        ctx.display.set_button_active("toggle_averaging", self.state.integration_mode == "avg")
        ctx.display.set_button_active("toggle_accumulation", self.state.integration_mode == "acc")
        ctx.display.set_button_active("show_gain_slider", ctx.display.is_gain_slider_visible())
        ctx.display.set_button_active(
            "show_exposure_slider", ctx.display.is_exposure_slider_visible()
        )
        ctx.display.set_button_active("show_zoom_x_slider", ctx.display.is_zoom_x_slider_visible())
        ctx.display.set_button_active("show_zoom_y_slider", ctx.display.is_zoom_y_slider_visible())
        ctx.display.set_button_active("auto_gain", ctx.auto_gain_enabled)
        ctx.display.set_button_active("auto_exposure", ctx.auto_exposure_enabled)
        ctx.display.set_button_active("toggle_sensitivity", ctx.sensitivity_correction_enabled)
        ctx.display.set_button_active(
            "toggle_flip_horizontal", ctx.calibration.app_config.camera.flip_horizontal
        )
        ctx.display.set_button_active("toggle_overlay", self.cal_state.overlay_visible)
        ctx.display.set_button_active("show_peaks", ctx.display.is_peaks_visible())
        ctx.display.set_button_active("show_spectrum_bars", ctx.display.is_spectrum_bars_visible())
        ctx.display.set_button_active("freeze", not ctx.frozen_spectrum)
        ctx.display.set_button_active("toggle_assist_measured", self.cal_state.assist_measured)
        ctx.display.set_button_active("toggle_assist_reference", self.cal_state.assist_reference)
        self._sync_assist_reference_gate(ctx)
        self._sync_auto_calibrate_assist_gate(ctx)

    def _sync_auto_calibrate_assist_gate(self, ctx: ModeContext) -> None:
        """With MkrM/MkrR on, CAL stays disabled until measured and reference each have ≥4 markers."""
        if self.cal_state.assist_measured or self.cal_state.assist_reference:
            m = len(ctx.display.state.marker_lines)
            r = len(ctx.display.state.reference_marker_lines)
            ctx.display.set_button_disabled("auto_calibrate", m < 4 or r < 4)
        else:
            ctx.display.set_button_disabled("auto_calibrate", False)

    def _sync_assist_reference_gate(self, ctx: ModeContext) -> None:
        """MkrR only when there are at least four measured markers; clear ref state if gated."""
        ref_ok = len(ctx.display.state.marker_lines) >= 4
        ctx.display.set_button_disabled("toggle_assist_reference", not ref_ok)
        if not ref_ok and self.cal_state.assist_reference:
            self.cal_state.assist_reference = False
            ctx.display.state.reference_marker_lines.clear()
            ctx.display.set_button_active("toggle_assist_reference", False)

    def _assist_manual_ready(self, ctx: ModeContext) -> bool:
        """True when manual marker pairs are valid for fitting."""
        m = ctx.display.state.marker_lines
        r = ctx.display.state.reference_marker_lines
        return len(m) == len(r) and len(m) >= 4

    def _on_toggle_assist_measured(self, ctx: ModeContext) -> None:
        self.cal_state.assist_measured = not self.cal_state.assist_measured
        if self.cal_state.assist_measured:
            self.cal_state.assist_reference = False
        ctx.display.set_button_active("toggle_assist_measured", self.cal_state.assist_measured)
        ctx.display.set_button_active("toggle_assist_reference", self.cal_state.assist_reference)
        mode = "ON" if self.cal_state.assist_measured else "OFF"
        print(f"[CAL assist] Measured markers: {mode} (same add/drag/delete as measurement; turns Ref off)")

    def _on_toggle_assist_reference(self, ctx: ModeContext) -> None:
        self.cal_state.assist_reference = not self.cal_state.assist_reference
        if self.cal_state.assist_reference:
            self.cal_state.assist_measured = False
        ctx.display.set_button_active("toggle_assist_reference", self.cal_state.assist_reference)
        ctx.display.set_button_active("toggle_assist_measured", self.cal_state.assist_measured)
        mode = "ON" if self.cal_state.assist_reference else "OFF"
        print(f"[CAL assist] Reference markers: {mode} (same add/drag/delete; turns Meas off)")

    def _on_reset_assist_markers(self, ctx: ModeContext) -> None:
        ctx.display.state.marker_lines.clear()
        ctx.display.state.reference_marker_lines.clear()
        self.cal_state.assist_measured = False
        self.cal_state.assist_reference = False
        ctx.display.state.calibration_assist_target = "none"
        ctx.display.set_calibration_reference_snap_peaks(None)
        ctx.display.set_button_active("toggle_assist_measured", False)
        ctx.display.set_button_active("toggle_assist_reference", False)
        print("[CAL assist] All markers cleared; toggles off")

    def _on_select_source(self, ctx: ModeContext, source: ReferenceSource) -> None:
        """Handle reference source selection."""
        self.select_source(source)
        for s in self.SOURCES:
            ctx.display.set_button_active(f"source_{s.name.lower()}", source == s)

    def _on_toggle_overlay(self, ctx: ModeContext) -> None:
        """Toggle reference overlay visibility."""
        visible = self.toggle_overlay()
        ctx.display.set_button_active("toggle_overlay", visible)

    def _on_correct_sensitivity(self, ctx: ModeContext) -> None:
        """Fit sensitivity curve from current spectrum vs selected reference; save to config."""
        eng = ctx.sensitivity_engine
        if eng is None:
            print("[CRR] Sensitivity engine not available")
            return
        if ctx.last_intensity_pre_sensitivity is None:
            print("[CRR] No spectrum yet — wait for a live frame (or unfreeze)")
            return
        if ctx.last_data is None:
            print("[CRR] No wavelength data")
            return
        wl = ctx.last_data.wavelengths
        meas = ctx.last_intensity_pre_sensitivity
        if len(meas) != len(wl):
            print("[CRR] Measured length does not match wavelength axis")
            return
        ref = get_reference_spectrum(
            self.cal_state.current_source, wl, file_loader=ctx.reference_file_loader
        )
        pair = eng.recalibrate_from_measurement(meas, wl, ref)
        if pair is None:
            return
        wl_out, sens = pair
        eng.set_custom_curve(wl_out, sens)
        ref_name = get_reference_name(self.cal_state.current_source)
        ctx.calibration.save_sensitivity_curve(
            list(map(float, wl_out)),
            list(map(float, sens)),
            calibration_reference=ref_name,
        )
        print(
            f"[CRR] Sensitivity calibrated vs {get_reference_name(self.cal_state.current_source)} "
            f"({len(wl_out)} pts); saved. Toggle S in other modes to apply."
        )

    def _on_reset_sensitivity_cmos(self, ctx: ModeContext) -> None:
        """Discard user curve in config and reload datasheet CMOS sensitivity."""
        eng = ctx.sensitivity_engine
        if eng is None:
            return
        eng.reset_to_datasheet()
        ctx.calibration.clear_sensitivity_curve()
        print("[CMOS] Sensitivity reset to datasheet CMOS curve (config cleared)")

    def _on_auto_level(self, ctx: ModeContext) -> None:
        """Handle auto-level - detect rotation and Y center."""
        if ctx.last_frame is None:
            print("[AutoLevel] No frame available for angle detection")
            return
        angle, y_center, vis_image = ctx.extractor.detect_angle(ctx.last_frame, visualize=True)
        ctx.extractor.set_rotation_angle(angle)
        ctx.extractor.set_spectrum_y_center(y_center)
        print(f"[AutoLevel] Rotation: {angle:.2f}°  Y Center: {y_center}")
        if vis_image is not None:
            ctx.display.set_autolevel_overlay(vis_image)
            ctx.display.set_autolevel_click_dismiss(ctx.clear_autolevel_overlay)
            print("[AutoLevel] Click to close overlay")

    def _on_auto_calibrate(self, ctx: ModeContext) -> None:
        """Handle auto-calibrate: show peak-matching preview first, run calibration on click."""
        if ctx.last_data is None:
            print("[CAL] No data available for calibration")
            return
        now = time.monotonic()
        if now - ctx.last_auto_calibrate_time < ctx.auto_calibrate_debounce_sec:
            return
        ctx.last_auto_calibrate_time = now
        if self.cal_state.assist_measured or self.cal_state.assist_reference:
            m = len(ctx.display.state.marker_lines)
            r = len(ctx.display.state.reference_marker_lines)
            if m < 4 or r < 4:
                print("[CAL] Assist: need ≥4 measured and ≥4 reference markers before CAL.")
                return

        measured = (
            ctx.last_intensity_pre_sensitivity
            if (
                ctx.sensitivity_correction_enabled
                and ctx.last_intensity_pre_sensitivity is not None
                and len(ctx.last_intensity_pre_sensitivity) == len(ctx.last_data.intensity)
            )
            else ctx.last_data.intensity
        )

        # Build preview overlay (measured SPD, reference SPD, peaks, connecting lines)
        cfg = ctx.display.runtime.display
        width = cfg.window_width
        height = cfg.preview_height + cfg.graph_height
        preview_img = render_calibration_preview(
            measured,
            ctx.last_data.wavelengths,
            self.cal_state.current_source,
            width,
            height,
        )
        ctx.display.set_autolevel_overlay(preview_img)
        ctx.display.set_autolevel_click_dismiss(
            lambda: self._on_calibration_preview_dismiss(ctx, measured)
        )
        print("[CAL] Click to close preview and run calibration")

    def _on_calibration_preview_dismiss(self, ctx: ModeContext, measured: np.ndarray) -> None:
        """Dismiss preview overlay and run calibration."""
        ctx.display.set_autolevel_overlay(None)
        ctx.display.set_autolevel_click_dismiss(None)
        if ctx.last_data is None:
            print("[CAL] No data available (dismissed too late)")
            return
        wl = ctx.last_data.wavelengths
        eng = ctx.sensitivity_engine
        if self._ctx is not None and self._ctx.sensitivity_correction_enabled and eng is not None:
            measured = eng.apply(measured, wl)

        used_manual = self._assist_manual_ready(ctx)
        if used_manual:
            m_lines = ctx.display.state.marker_lines
            r_lines = ctx.display.state.reference_marker_lines
            cal_points = sorted(
                zip(m_lines, (float(wl[p]) for p in r_lines)),
                key=lambda t: t[0],
            )
            cal_points = list(cal_points)
            print(f"[CAL] Manual assist: {len(cal_points)} marker pairs")
        else:
            ap = ctx.display.state.marker_lines
            ar = ctx.display.state.reference_marker_lines
            if ap or ar:
                print(
                    "[CAL] Assist: need equal measured/reference marker counts (≥4 each); "
                    "using auto-calibration"
                )
            ref_wl = np.linspace(REFERENCE_WL_MIN, REFERENCE_WL_MAX, REFERENCE_WL_SAMPLES)
            ref_int = get_reference_spectrum(self.cal_state.current_source, ref_wl)
            cal_points = run_calibration(measured, ref_wl, ref_int)

        if len(cal_points) >= 4:
            self.cal_state.calibration_points = cal_points
            src = "Manual assist" if used_manual else "Auto-calibration"
            print(f"[CAL] {src} — {len(cal_points)} points")
            for pixel, wln in cal_points:
                print(f"  Pixel {pixel} -> {wln:.1f} nm")
            pixels = [p for p, w in cal_points]
            wavelengths = [w for p, w in cal_points]
            ctx.calibration.recalibrate(pixels, wavelengths)
        else:
            print("[CAL] Calibration failed to find enough matches (need ≥4 points)")

    def _on_reset_calibration(self, ctx: ModeContext) -> None:
        """Reset calibration to linear 1:1 pixels to spectrum."""
        n = ctx.calibration.width
        wl_min, wl_max = REFERENCE_WL_MIN, REFERENCE_WL_MAX
        pixels = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        wavelengths = [wl_min + (wl_max - wl_min) * p / max(n - 1, 1) for p in pixels]
        ctx.calibration.recalibrate(pixels, wavelengths)
        self.cal_state.calibration_points = list(zip(pixels, wavelengths))
        print(f"[R] Calibration reset to linear 1:1: {wl_min:.0f}-{wl_max:.0f} nm over {n} pixels")

    def _on_save_calibration(self, ctx: ModeContext) -> None:
        """Save calibration and extraction params."""
        cal_points = self.get_calibration_points()
        pixels = [p for p, w in cal_points] if cal_points else ctx.calibration.cal_pixels
        wavelengths = [w for p, w in cal_points] if cal_points else ctx.calibration.cal_wavelengths
        saved_wl = False
        if ctx.calibration.save(pixels, wavelengths):
            print(f"[CAL] Wavelength calibration saved ({len(pixels)} points)")
            saved_wl = True
        ctx.calibration.save_extraction_params(
            rotation_angle=ctx.extractor.rotation_angle,
            spectrum_y_center=ctx.extractor.spectrum_y_center,
            perpendicular_width=ctx.extractor.perpendicular_width,
        )
        if not saved_wl:
            print(
                "[CAL] Extraction params (autolevel) saved. "
                "Run AutoCal for wavelength cal (need 4+ points)."
            )

    def _on_button_save(self, ctx: ModeContext) -> None:
        """Handle save spectrum button. In calibration mode, passes reference illuminant for special CSV format."""
        if ctx.last_data is None:
            print("[SAVE] No spectrum data available")
            return
        ref_intensity = get_reference_spectrum(
            self.cal_state.current_source,
            ctx.last_data.wavelengths,
            file_loader=ctx.reference_file_loader,
        )
        metadata = {
            "Mode": "Calibration",
            "Date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "Reference source": get_reference_name(self.cal_state.current_source),
            "Gain": f"{ctx.camera.gain:.1f}",
            "Exposure": f"{getattr(ctx.camera, 'exposure', 0)}",
            "Note": "",
        }
        ctx.save_snapshot(
            ctx.last_data,
            reference_intensity=ref_intensity,
            metadata=metadata,
        )

    def _on_load_calibration(self, ctx: ModeContext) -> None:
        """Load calibration from file (calibration mode only)."""
        if ctx.calibration.load():
            ctx.extractor.set_rotation_angle(ctx.calibration.rotation_angle)
            ctx.extractor.set_spectrum_y_center(ctx.calibration.spectrum_y_center)
            ctx.extractor.set_perpendicular_width(ctx.calibration.perpendicular_width)
            print("[CAL] Calibration loaded")
        else:
            print("[CAL] Failed to load calibration")

    def _on_toggle_flip_horizontal(self, ctx: ModeContext) -> None:
        """Toggle camera horizontal mirror; persist to config."""
        from ..config import save_config

        app = ctx.calibration.app_config
        cam_cfg = app.camera
        cam_cfg.flip_horizontal = not cam_cfg.flip_horizontal
        live = ctx.camera
        if hasattr(live, "flip_horizontal"):
            live.flip_horizontal = cam_cfg.flip_horizontal
        ctx.display.set_button_active("toggle_flip_horizontal", cam_cfg.flip_horizontal)
        if save_config(app, ctx.calibration.config_path):
            print(f"[Flip] Horizontal mirror {'ON' if cam_cfg.flip_horizontal else 'OFF'} (saved)")
        else:
            print(f"[Flip] Horizontal mirror {'ON' if cam_cfg.flip_horizontal else 'OFF'} (save failed)")

    def _on_toggle_freeze(self, ctx: ModeContext) -> None:
        """Toggle spectrum freeze."""
        frozen = self.toggle_freeze()
        ctx.frozen_spectrum = frozen
        if frozen and ctx.last_intensity_pre_sensitivity is not None:
            ctx.frozen_intensity = ctx.last_intensity_pre_sensitivity.copy()
        else:
            ctx.frozen_intensity = None
        ctx.display.set_button_active("freeze", not frozen)
        print(f"[FREEZE] Spectrum {'FROZEN' if frozen else 'LIVE'}")

    def _on_toggle_averaging(self, ctx: ModeContext) -> None:
        """Toggle averaging (off Acc if on)."""
        enabled = self.toggle_averaging()
        ctx.display.set_button_active("toggle_averaging", enabled)
        ctx.display.set_button_active("toggle_accumulation", False)
        print(f"[AVG] Averaging {'ON' if enabled else 'OFF'}")

    def _on_toggle_accumulation(self, ctx: ModeContext) -> None:
        """Toggle accumulation (off Avg if on)."""
        enabled = self.toggle_accumulation()
        ctx.display.set_button_active("toggle_accumulation", enabled)
        ctx.display.set_button_active("toggle_averaging", False)
        if enabled:
            self._sync_normalization_for_acc()
        print(f"[ACC] Accumulation {'ON' if enabled else 'OFF'}")

    @property
    def mode_type(self) -> ModeType:
        return ModeType.CALIBRATION

    @property
    def name(self) -> str:
        return "Calibration"

    def get_buttons(self) -> list[ButtonDefinition]:
        """Get calibration mode buttons."""
        return [
            # Row 1: Source selection (Hg, D65, FL1, FL2, FL3, FL12, LED1, LED2, LED3)
            ButtonDefinition("Hg", "source_hg", is_toggle=True, row=1),
            ButtonDefinition("D65", "source_d65", is_toggle=True, row=1),
            ButtonDefinition("A", "source_a", is_toggle=True, row=1),
            ButtonDefinition("Xe", "source_xe_hid", is_toggle=True, row=1),
            ButtonDefinition("F1", "source_fl1", is_toggle=True, row=1),
            ButtonDefinition("F2", "source_fl2", is_toggle=True, row=1),
            ButtonDefinition("F3", "source_fl3", is_toggle=True, row=1),
            ButtonDefinition("F12", "source_fl12", is_toggle=True, row=1),
            ButtonDefinition("L1", "source_led", is_toggle=True, row=1),
            ButtonDefinition("L2", "source_led2", is_toggle=True, row=1),
            ButtonDefinition("L3", "source_led3", is_toggle=True, row=1),
            ButtonDefinition("__gap__", "__gap__c3", row=1),
            ButtonDefinition("G", "show_gain_slider", is_toggle=True, row=1, icon_type="gain"),
            ButtonDefinition("E", "show_exposure_slider", is_toggle=True, row=1, icon_type="exposure"),
            ButtonDefinition("AG", "auto_gain", is_toggle=True, row=1, icon_type="auto_gain"),
            ButtonDefinition("AE", "auto_exposure", is_toggle=True, row=1, icon_type="auto_exposure"),
            ButtonDefinition("__spacer__", "__spacer_left__", row=1),
            ButtonDefinition("LVL", "auto_level", is_toggle=True, row=1, icon_type="level"),
            ButtonDefinition("CAL", "auto_calibrate", row=1, icon_type="calibrate"),
            ButtonDefinition("R", "reset_calibration", row=1, icon_type="reset"),
            ButtonDefinition("CRR", "correct_sensitivity", row=1, icon_type="sensitivity"),
            ButtonDefinition("CR", "reset_sensitivity_cmos", row=1, icon_type="reset"),
            # Row 2: Play | Mir | S | …
            ButtonDefinition("Play", "freeze", is_toggle=True, row=2, icon_type="playback"),
            ButtonDefinition("Mir", "toggle_flip_horizontal", is_toggle=True, row=2, icon_type="flip_h"),
            ButtonDefinition("S", "toggle_sensitivity", is_toggle=True, row=2, icon_type="sensitivity"),
            ButtonDefinition("__gap__", "__gap__c1", row=2),
            ButtonDefinition("Avg", "toggle_averaging", is_toggle=True, row=2, icon_type="avg"),
            ButtonDefinition("Max", "capture_peak", is_toggle=True, row=2, icon_type="peak_hold"),
            ButtonDefinition("Acc", "toggle_accumulation", is_toggle=True, row=2, icon_type="acc"),
            self.normalization_button(row=2),
            ButtonDefinition("__gap__", "__gap__c2", row=2),
            ButtonDefinition("Ovrl", "toggle_overlay", is_toggle=True, row=2, icon_type="overlay"),
            ButtonDefinition("Pks", "show_peaks", is_toggle=True, row=2, icon_type="peaks"),
            ButtonDefinition("Brs", "show_spectrum_bars", is_toggle=True, row=2, icon_type="bars"),
            ButtonDefinition("ZX", "show_zoom_x_slider", is_toggle=True, row=2, icon_type="zoom_x"),
            ButtonDefinition("ZY", "show_zoom_y_slider", is_toggle=True, row=2, icon_type="zoom_y"),
            ButtonDefinition("__gap__", "__gap__c2", row=2),
            ButtonDefinition("VIEW", "cycle_preview", shortcut="v", row=2, icon_type="eye"),
            ButtonDefinition("__gap__", "__gap__c4", row=2),
            ButtonDefinition("CSV", "save_spectrum", shortcut="s", row=2, icon_type="save"),
            ButtonDefinition("Save", "save_cal", shortcut="w", row=2, icon_type="calibrate"),
            ButtonDefinition("Load", "load_cal", row=2, icon_type="load"),
            ButtonDefinition("__gap__", "__gap__c5", row=2),
            ButtonDefinition("MkrM", "toggle_assist_measured", is_toggle=True, row=2, icon_type="peaks"),
            ButtonDefinition("MkrR", "toggle_assist_reference", is_toggle=True, row=2, icon_type="reference"),
            ButtonDefinition("ClrM", "reset_assist_markers", row=2, icon_type="clear"),
            ButtonDefinition("__spacer__", "__spacer_cal_assist2__", row=2),
            ButtonDefinition("Quit", "quit", row=2, icon_type="quit"),
        ]

    def process_spectrum(
        self,
        intensity: np.ndarray,
        wavelengths: np.ndarray,
    ) -> np.ndarray:
        """Process spectrum - apply freeze if enabled."""
        # If frozen, return the frozen spectrum
        if self.state.frozen and self.cal_state.frozen_intensity is not None:
            return self.cal_state.frozen_intensity

        if self.state.integration_mode != "none":
            intensity = self.accumulate_spectrum(intensity) * self.acc_display_scale

        # Store for freeze
        self.cal_state.frozen_intensity = intensity.copy()

        return intensity

    def get_overlay(
        self,
        wavelengths: np.ndarray,
        graph_height: int,
    ) -> tuple[np.ndarray, tuple[int, int, int]] | None:
        """Get reference spectrum overlay."""
        if not self.cal_state.overlay_visible:
            return None

        # Generate reference spectrum
        ref_intensity = get_reference_spectrum(
            self.cal_state.current_source,
            wavelengths,
            file_loader=self._reference_file_loader(),
        )

        # Scale to graph height
        scaled = scale_intensity_to_graph(ref_intensity, graph_height)

        # Color based on source
        colors = {
            ReferenceSource.HG: (255, 0, 255),  # Magenta
            ReferenceSource.D65: (100, 200, 255),  # Daylight blue
            ReferenceSource.A: (255, 200, 140),  # Tungsten warm
            ReferenceSource.XE_HID: (200, 220, 255),  # Cool white-blue
            ReferenceSource.FL1: (255, 200, 0),  # Yellow
            ReferenceSource.FL2: (200, 255, 100),  # Light green
            ReferenceSource.FL3: (255, 220, 150),  # Light orange
            ReferenceSource.FL12: (255, 200, 0),  # Yellow
            ReferenceSource.LED: (200, 200, 200),  # White/gray
            ReferenceSource.LED2: (180, 220, 220),  # Light cyan
            ReferenceSource.LED3: (220, 200, 220),  # Light purple
        }
        color = colors.get(self.cal_state.current_source, (200, 200, 200))

        return (scaled, color)

    def select_source(self, source: ReferenceSource) -> None:
        """Select a reference source."""
        self.cal_state.current_source = source
        print(f"[Calibration] Selected reference: {get_reference_name(source)}")

    def toggle_overlay(self) -> bool:
        """Toggle reference overlay visibility."""
        self.cal_state.overlay_visible = not self.cal_state.overlay_visible
        print(f"[Calibration] Overlay: {'ON' if self.cal_state.overlay_visible else 'OFF'}")
        return self.cal_state.overlay_visible

    def auto_calibrate(
        self,
        measured_intensity: np.ndarray,
        wavelengths: np.ndarray,
        peak_indices: list,
    ) -> list[tuple[float, float]]:
        """Perform automatic calibration. Uses triplet matching + correlation fallback."""
        if self._ctx is not None and self._ctx.sensitivity_correction_enabled:
            eng = self._ctx.sensitivity_engine
            if eng is not None:
                measured_intensity = eng.apply(measured_intensity, wavelengths)
        ref_wl = np.linspace(REFERENCE_WL_MIN, REFERENCE_WL_MAX, REFERENCE_WL_SAMPLES)
        ref_int = get_reference_spectrum(
            self.cal_state.current_source, ref_wl, file_loader=self._reference_file_loader()
        )
        return run_calibration(measured_intensity, ref_wl, ref_int)

    def calibrate_from_peaks(
        self,
        measured_intensity: np.ndarray,
        wavelengths: np.ndarray,
        peak_indices: list[int],
    ) -> list[tuple[float, float]]:
        """Calibration by triplet matching (peak_indices unused; extraction is automatic)."""
        cal_points = self.auto_calibrate(measured_intensity, wavelengths, peak_indices)
        if cal_points:
            self.cal_state.calibration_points = cal_points
            print(f"[Calibration] Matched {len(cal_points)} points")
        return cal_points

    def get_calibration_points(self) -> list[tuple[float, float]]:
        """Get current calibration points for saving.

        Returns:
            List of (pixel, wavelength) tuples
        """
        return self.cal_state.calibration_points.copy()

    def get_current_source_name(self) -> str:
        """Get name of current reference source."""
        return get_reference_name(self.cal_state.current_source)
