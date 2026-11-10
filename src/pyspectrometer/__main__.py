#!/usr/bin/env python3
"""
PySpectrometer 3 - A modular spectrometer application.

This is a refactored and extended version of PySpectrometer2 by Les Wright.
Original: https://github.com/leswright1977/PySpectrometer

Features:
- Higher resolution (800px wide graph)
- 3 row pixel averaging of sensor data
- Fullscreen option for the Spectrometer graph
- 3rd order polynomial fit of calibration data
- Improved graph labelling
- Labelled measurement cursors
- Optional waterfall display
- Key bindings for all operations
- Peak hold, peak detect, Savitzky-Golay filter
- Save graphs as PNG and data as CSV
"""

import argparse
import sys

from .config import Config, parse_window_geometry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments (``sys.argv[1:]`` when *argv* is None)."""
    parser = argparse.ArgumentParser(
        prog="pyspectrometer",
        description="PySpectrometer 3 - A modular spectrometer application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Keyboard Shortcuts:
  q     Quit application
  h     Toggle peak hold
  s     Save spectrum (PNG + CSV)
  c     Perform calibration
  m     Toggle measure mode (wavelength)
  p     Toggle pixel mode (for calibration)
  o/l   Increase/decrease Savitzky-Golay order
  i/k   Increase/decrease peak width
  u/j   Increase/decrease threshold
  t/g   Increase/decrease camera gain

Operating Modes:
  calibration    - Wavelength calibration with reference spectra
  measurement    - General spectrum measurement (default)
  raman          - Raman spectroscopy with wavenumber display
  colorscience   - Transmittance/reflectance/CRI analysis

Examples:
  pyspectrometer                            # Measurement mode (default)
  pyspectrometer --mode calibration         # Calibration mode
  pyspectrometer --mode raman --laser 785   # Raman with 785nm laser
  pyspectrometer --mode colorscience        # Color science mode
  pyspectrometer --waveshare --mode measurement  # Waveshare display
  pyspectrometer --fullscreen               # Fullscreen mode
  pyspectrometer --gain 15                  # Custom camera gain
  pyspectrometer --list-cameras             # List available cameras
  pyspectrometer --camera 0                 # Use webcam
  pyspectrometer --camera http://pi:8000/stream.mjpg  # Remote Pi stream
  pyspectrometer --window 1280x720                 # Display layout (camera from config/--width)
""",
    )

    parser.add_argument(
        "--window",
        type=parse_window_geometry,
        default=None,
        metavar="WxH",
        help="Display window size in pixels (e.g. 1280x720 or 1280×720). Sets graph, preview, "
        "and message band heights, font scales, and status column positions. Does not change "
        "camera resolution (use config or --width).",
    )

    parser.add_argument(
        "--fullscreen",
        action="store_true",
        default=None,
        help="Run in fullscreen mode (default: config file)",
    )

    parser.add_argument(
        "--waterfall",
        action="store_true",
        default=None,
        help="Enable waterfall display (default: config file)",
    )

    parser.add_argument(
        "--waveshare",
        action="store_true",
        help='Optimize for Waveshare 3.5" touchscreen (640x480)',
    )

    parser.add_argument(
        "--gain",
        type=float,
        default=None,
        metavar="VALUE",
        help="Initial camera gain (0-50, default: 10)",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=None,
        metavar="PIXELS",
        help="Frame width in pixels (640 or 1280; default: config file). Height derived from width.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="measurement",
        choices=["calibration", "measurement", "raman", "colorscience", "waterfall"],
        metavar="MODE",
        help="Operating mode: calibration, measurement, raman, colorscience, waterfall (default: measurement)",
    )

    parser.add_argument(
        "--laser",
        type=float,
        default=785.0,
        metavar="NM",
        help="Raman laser wavelength in nm (default: 785)",
    )

    parser.add_argument(
        "--color",
        action="store_true",
        default=None,
        help="Use color camera mode (RGB888, 8-bit) instead of monochrome (default: config file)",
    )

    parser.add_argument(
        "--bit-depth",
        type=int,
        default=None,
        choices=[8, 10, 16],
        metavar="BITS",
        help="Bit depth for monochrome mode (8, 10, or 16; default: config file)",
    )

    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        metavar="SOURCE",
        help="OpenCV camera source: 0 (webcam), v4l:/dev/video0, rtsp://..., http://... (Pi stream)",
    )

    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List available OpenCV camera devices and exit",
    )

    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help="Config file (TOML). Leading ! = name under app config dir (same folder as "
        "default config.toml), e.g. !garden.toml. Overrides PYSPECTROMETER_CONFIG.",
    )

    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print config file path and exit",
    )

    parser.add_argument(
        "--csv",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Open a spectrum CSV in viewer mode (no camera required). "
             "Omit PATH to open a file-browser dialog.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 3.0.0",
    )

    return parser.parse_args(argv)


def apply_cli_overrides(config: Config, args: argparse.Namespace) -> Config:
    """Merge CLI flags over the loaded config; flags that were not given leave it alone."""
    return Config.from_args(
        base=config,
        fullscreen=args.fullscreen,
        waterfall=args.waterfall,
        waveshare=args.waveshare,
        gain=args.gain,
        width=args.width,
        monochrome=False if args.color else None,
        bit_depth=args.bit_depth,
    )


def _parse_source(value: str) -> int | str:
    """Parse --camera arg to int or str for capture.opencv.Capture."""
    v = value.strip()
    if v.isdigit():
        return int(v)
    return v


def main() -> int:
    """Main entry point for PySpectrometer 3."""
    args = parse_args()

    from pathlib import Path

    from .config import load_config, resolve_explicit_config_path

    config_path = resolve_explicit_config_path(args.config) if args.config else None
    if args.show_config:
        from .config import config_search_paths

        print("Config search order:")
        for i, p in enumerate(config_search_paths(config_path), 1):
            exists = " (exists)" if p.exists() else ""
            print(f"  {i}. {p}{exists}")
        config, loaded = load_config(config_path)
        if loaded:
            if loaded.exists():
                print(f"\nLoaded: {loaded}")
                print(f"  camera: {config.camera.frame_width}x{config.camera.frame_height}")
            else:
                print(f"\nExplicit file not found (defaults): {loaded}")
                print("  First save will create this path.")
        else:
            print("\nNo config file found, using defaults.")
        return 0

    if args.list_cameras:
        from .capture.opencv import list_cameras

        cameras = list_cameras()
        if not cameras:
            print("No cameras found.")
        else:
            print("Available cameras:")
            for idx, desc in cameras:
                print(f"  {idx}: {desc}")
        return 0

    if args.csv is not None:
        # args.csv == "" when --csv given with no value (const="") → show dialog
        csv_path_arg: Path | None = None
        if args.csv:
            csv_path_arg = Path(args.csv)
            if not csv_path_arg.exists():
                print(f"Error: CSV file not found: {csv_path_arg}", file=sys.stderr)
                return 1

        from .config import load_config
        from .csv_viewer.spectrometer import CsvViewerSpectrometer

        config, _ = load_config(config_path)
        try:
            viewer = CsvViewerSpectrometer(csv_path_arg, config=config)
            viewer.run()
            return 0
        except SystemExit as exc:
            return int(exc.code) if exc.code is not None else 0
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return 1

    # Full imports (needed only when running spectrometer)
    from .spectrometer import Spectrometer

    mode_names = {
        "calibration": "Calibration",
        "measurement": "Measurement",
        "raman": "Raman",
        "colorscience": "Color Science",
        "waterfall": "Waterfall",
    }

    print(f"PySpectrometer 3 - {mode_names.get(args.mode, args.mode)} Mode")

    if args.waveshare:
        print('Waveshare 3.5" display mode (640x480)')
    if args.mode == "raman":
        print(f"Raman laser wavelength: {args.laser} nm")

    config, config_loaded = load_config(config_path)
    if config_loaded:
        if config_loaded.exists():
            print(f"Config: {config_loaded}")
        else:
            print(f"Config: {config_loaded} (not found — defaults; saves will create this file)")
    # Apply CLI overrides (takes precedence over file)
    config = apply_cli_overrides(config, args)
    if config.display.fullscreen:
        print("Fullscreen Spectrometer enabled")
    if config.waterfall.enabled:
        print("Waterfall display enabled")
    if config.camera.monochrome:
        print(f"Monochrome camera mode ({config.camera.bit_depth}-bit)")
    else:
        print("Color camera mode (RGB888, 8-bit)")

    if args.window is not None:
        ww, wh = args.window
        config.apply_window_geometry(ww, wh)
        d = config.display
        print(
            f"Display window: {d.window_width}x{d.stack_height} "
            f"(graph {d.graph_height} + preview {d.preview_height} + message {d.message_height})"
        )

    if args.camera is not None:
        from .capture.opencv import Capture

        config.camera.opencv_source = _parse_source(args.camera)
        camera = Capture(config.camera)
        print(f"Using camera: {args.camera}")
    else:
        from .capture.picamera import Capture

        camera = Capture(config.camera)

    camera.start()
    config_width_before = config.camera.frame_width
    config_height_before = config.camera.frame_height
    # The pixel → wavelength map is along x: a width change invalidates it. A height-only
    # change keeps it (rotation/y-centre may need re-levelling).
    load_calibration = config_width_before == camera.width
    if not load_calibration:
        print(
            f"WARNING: Config width {config_width_before} differs from camera width "
            f"{camera.width} - stored calibration not applied (uncalibrated)"
        )
    elif config_height_before != camera.height:
        print(
            f"Note: config height {config_height_before} differs from camera height "
            f"{camera.height}; check spectrum centre/rotation (LVL)"
        )
    config.camera.frame_width = camera.width
    config.camera.frame_height = camera.height
    config.calibration.default_pixels = (0, camera.width // 2, camera.width)

    try:
        spectrometer = Spectrometer(
            config,
            camera=camera,
            mode=args.mode,
            laser_nm=args.laser,
            load_calibration=load_calibration,
            config_path=config_loaded,
        )
        spectrometer.run()
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 130
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
