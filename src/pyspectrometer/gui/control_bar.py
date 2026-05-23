"""Control bar with two rows of buttons for the spectrum display."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ..modes.base import BaseMode
import cv2
import numpy as np

from . import icons as _icons
from .buttons import Button, ButtonBar, ButtonState, ButtonStyle


def _estimate_button_width(label: str, shortcut: str, style: ButtonStyle,
                           icon_type: str = "", row_height: int = 24) -> int:
    """Estimate button width. Icon buttons are square; text buttons use text size."""
    if icon_type and icon_type != "playback" and _icons.known(icon_type):
        return row_height
    (text_w, _), _ = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        style.font_scale,
        style.font_thickness,
    )
    return text_w + style.padding_x * 2


@dataclass
class ControlBarConfig:
    """Configuration for the control bar."""

    height: int = 80
    row_height: int = 24
    row_spacing: int = 12  # Vertical separation between button rows
    button_spacing: int = 4
    margin_x: int = 5
    margin_y: int = 8

    bg_color: tuple[int, int, int] = (20, 20, 20)

    font_scale: float = 0.35
    font_thickness: int = 1

    def __post_init__(self) -> None:
        """Adjust row sizes to fit within height."""
        # Calculate what fits: margin + row + spacing + row + margin
        min_needed = self.margin_y * 2 + self.row_height * 2 + self.row_spacing
        if min_needed > self.height:
            # Reduce row height and margins to fit, but keep at least 4px vertical spacing
            available = self.height - 4  # minimal margins
            self.margin_y = 2
            self.row_spacing = max(
                4, min(self.row_spacing, available - 2 * 20)
            )  # min 4px between rows
            self.row_height = (available - self.row_spacing) // 2


class ControlBar:
    """Two-row control bar with clickable buttons.

    Replaces the static message banner with interactive controls.
    Uses mode.get_buttons() as single source of truth when buttons provided.
    """

    def __init__(
        self,
        width: int = 800,
        config: ControlBarConfig | None = None,
        mode: str = "measurement",
        buttons: list | None = None,
        mode_instance: Optional["BaseMode"] = None,
    ):
        """Initialize control bar.

        Args:
            width: Width of the control bar
            config: Configuration (uses defaults if None)
            mode: Operating mode
            buttons: Button definitions from mode.get_buttons() (required)
            mode_instance: Mode instance for action dispatch (clicks routed through mode.handle_action)
        """
        if buttons is None:
            raise ValueError("buttons required; use mode.get_buttons()")
        self.width = width
        self.config = config or ControlBarConfig()
        self.mode = mode
        self._mode_instance = mode_instance

        self._row1: ButtonBar | None = None
        self._row2: ButtonBar | None = None
        self._status_values: dict[str, str] = {}
        self._calibrate_red: bool = False
        self._button_style: ButtonStyle | None = None
        self._capture_progress_frac: float | None = None
        self._capture_duration_sec: float = 0.0

        self._setup_buttons(buttons)

    def set_width(self, width: int) -> None:
        """Update control bar width (e.g. after camera reports actual dimensions)."""
        self.width = width

    def _setup_buttons(self, buttons: list) -> None:
        """Set up buttons from list (ButtonDefinition from mode.get_buttons())."""
        cfg = self.config

        self._button_style = ButtonStyle(
            font_scale=cfg.font_scale,
            font_thickness=cfg.font_thickness,
            padding_x=5,
            padding_y=3,
        )

        row1_y = cfg.margin_y
        row2_y = cfg.margin_y + cfg.row_height + cfg.row_spacing

        self._row1 = ButtonBar(
            x=cfg.margin_x,
            y=row1_y,
            height=cfg.row_height,
            spacing=cfg.button_spacing,
            style=self._button_style,
        )

        self._row2 = ButtonBar(
            x=cfg.margin_x,
            y=row2_y,
            height=cfg.row_height,
            spacing=cfg.button_spacing,
            style=self._button_style,
        )

        for btn_def in buttons:
            bar = self._row1 if btn_def.row == 1 else self._row2
            if btn_def.action_name.startswith("__gap__"):
                bar.add_separator(width=12)
                continue
            if btn_def.action_name.startswith("__spacer"):
                left_width = bar._next_x - bar.x
                spacer_idx = next(i for i, b in enumerate(buttons) if b is btn_def)
                same_row = btn_def.row
                right_defs = [
                    b
                    for i, b in enumerate(buttons)
                    if i > spacer_idx
                    and b.row == same_row
                    and not b.action_name.startswith("__spacer")
                    and not b.action_name.startswith("__gap__")
                ]
                right_width = 0
                for rd in right_defs:
                    w = _estimate_button_width(
                        rd.label, rd.shortcut, self._button_style,
                        getattr(rd, "icon_type", ""), cfg.row_height,
                    )
                    right_width += w + cfg.button_spacing
                if right_defs:
                    right_width -= cfg.button_spacing
                available = self.width - cfg.margin_x * 2 - left_width - right_width
                spacer_width = max(10, min(available, 300))
                bar.add_separator(width=spacer_width)
                continue
            bar.add_button(
                btn_def.label,
                btn_def.action_name,
                is_toggle=btn_def.is_toggle,
                shortcut=btn_def.shortcut,
                icon_type=getattr(btn_def, "icon_type", ""),
            )

    def set_mode(self, mode: str, buttons: list) -> None:
        """Change operating mode (rebuilds buttons).

        Args:
            mode: New operating mode
            buttons: Button definitions from mode.get_buttons() (required)
        """
        self.mode = mode
        self._status_values.clear()
        self._setup_buttons(buttons)

    def register_callback(self, action_name: str, callback: Callable[[], None]) -> bool:
        """Register a callback for a button action.

        Args:
            action_name: Name of the action (matches button action_name)
            callback: Function to call when button is clicked

        Returns:
            True if button was found and callback registered
        """
        for bar in [self._row1, self._row2]:
            if bar is None:
                continue
            button = bar.get_button(action_name)
            if button is not None:
                button.callback = callback
                return True
        return False

    def set_button_active(self, action_name: str, active: bool) -> bool:
        """Set the active state of a toggle button.

        Args:
            action_name: Name of the action
            active: Whether button should appear active

        Returns:
            True if button was found
        """
        for bar in [self._row1, self._row2]:
            if bar is None:
                continue
            button = bar.get_button(action_name)
            if button is not None:
                button.set_active(active)
                return True
        return False

    def set_button_disabled(self, action_name: str, disabled: bool) -> bool:
        """Set the disabled state of a button (greyed out, clicks ignored).

        Returns:
            True if button was found
        """
        for bar in [self._row1, self._row2]:
            if bar is None:
                continue
            button = bar.get_button(action_name)
            if button is not None:
                button.set_disabled(disabled)
                return True
        return False

    def set_button_icon(self, action_name: str, icon_type: str) -> bool:
        """Change the icon of a button at runtime (e.g. cycling normalization modes).

        Returns:
            True if button was found
        """
        for bar in [self._row1, self._row2]:
            if bar is None:
                continue
            button = bar.get_button(action_name)
            if button is not None:
                button.icon_type = icon_type
                return True
        return False

    def set_status(self, key: str, value: str) -> None:
        """Set a status value to display.

        Args:
            key: Status key (e.g., "gain", "cal")
            value: Value to display
        """
        self._status_values[key] = value

    def set_calibrate_red(self, red: bool) -> None:
        """Set whether 'Calibrate' label should be drawn in red (non-calibration modes)."""
        self._calibrate_red = red

    def set_capture_progress(
        self, progress_frac: float | None, duration_sec: float
    ) -> None:
        """Set capture progress for playback icon (pie when exposure > 100ms)."""
        self._capture_progress_frac = progress_frac
        self._capture_duration_sec = duration_sec

    # Fixed order for status keys (left-to-right when drawn right-aligned).
    _STATUS_ORDER = ("Calibrate", "Cal", "Nrm", "G", "E", "SG", "Ext", "Ref", "ABS", "Sel", "d")

    def get_status_segments(
        self,
        default_color: tuple[int, int, int] = (0, 255, 255),
        red_color: tuple[int, int, int] = (0, 0, 255),
    ) -> list[tuple[str, tuple[int, int, int]]]:
        """Get status as segments for colored drawing in fixed order.

        Returns:
            List of (text, BGR color). Use None color for default (caller substitutes).
        """
        segments: list[tuple[str, tuple[int, int, int]]] = []
        keys_present = [k for k in self._STATUS_ORDER if k in self._status_values]
        for i, k in enumerate(keys_present):
            v = self._status_values[k]
            if k == "Calibrate" and self._calibrate_red:
                segments.append((f"{k}:", red_color))
                segments.append((v, default_color))
            else:
                segments.append((f"{k}:{v}", default_color))
            if i < len(keys_present) - 1:
                segments.append(("  ", default_color))
        return segments

    def render(self) -> np.ndarray:
        """Render the control bar (buttons only, no status).

        Returns:
            Image of the control bar
        """
        cfg = self.config

        image = np.zeros([cfg.height, self.width, 3], dtype=np.uint8)
        image[:] = cfg.bg_color

        for bar in (self._row1, self._row2):
            if bar is None:
                continue
            for btn in bar.buttons:
                if getattr(btn, "icon_type", "") == "playback":
                    btn.capture_progress_frac = self._capture_progress_frac
                    btn.capture_duration_sec = self._capture_duration_sec
            bar.render(image)

        return image

    def get_status_text(self) -> str:
        """Get formatted status text for display elsewhere.

        Returns:
            Compact status string like "Gain:10 Cal:OK Avg:5"
        """
        parts = [f"{k}:{v}" for k, v in self._status_values.items()]
        return "  ".join(parts)

    def handle_mouse_move(self, px: int, py: int) -> Button | None:
        """Handle mouse move event.

        Args:
            px: Mouse X position (relative to control bar)
            py: Mouse Y position (relative to control bar)

        Returns:
            Button under cursor, or None
        """
        hovered = None

        if self._row1 is not None:
            btn = self._row1.handle_mouse_move(px, py)
            if btn is not None:
                hovered = btn

        if self._row2 is not None:
            btn = self._row2.handle_mouse_move(px, py)
            if btn is not None:
                hovered = btn

        return hovered

    def handle_click(self, px: int, py: int) -> Button | None:
        """Handle mouse click event. Routes through mode.handle_action when mode_instance set.

        Disabled buttons do not trigger actions.
        """
        btn = self._get_clicked_button(px, py)
        if btn is None:
            return None
        if btn.state == ButtonState.DISABLED:
            return None
        print(f"[BUTTON] '{btn.label}' clicked -> action: {btn.action_name}")
        if self._mode_instance is not None:
            self._mode_instance.handle_action(btn.action_name)
        elif btn.callback is not None:
            btn.callback()
        else:
            if btn.is_toggle:
                btn.is_active = not btn.is_active
        return btn

    def _get_clicked_button(self, px: int, py: int) -> Button | None:
        """Get button at position without invoking callback."""
        if self._row1 is not None:
            btn = self._row1.get_button_at(px, py)
            if btn is not None:
                return btn
        if self._row2 is not None:
            btn = self._row2.get_button_at(px, py)
            if btn is not None:
                return btn
        return None

    def get_button(self, action_name: str) -> Button | None:
        """Get a button by action name.

        Args:
            action_name: Name of the action

        Returns:
            Button, or None if not found
        """
        for bar in [self._row1, self._row2]:
            if bar is None:
                continue
            button = bar.get_button(action_name)
            if button is not None:
                return button
        return None

    def handle_key(self, key_char: str) -> bool:
        """Invoke button callback for shortcut. Returns True if handled."""
        for bar in [self._row1, self._row2]:
            if bar is None:
                continue
            button = bar.get_button_by_shortcut(key_char)
            if button is not None and button.callback is not None:
                button.callback()
                return True
        return False

    @property
    def height(self) -> int:
        """Get control bar height."""
        return self.config.height
