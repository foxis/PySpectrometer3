"""CLI flags override the config file only when given.

Why: argparse defaults used to overwrite camera size, bit depth, colour mode, fullscreen and
waterfall from the TOML on every start (and the next save persisted that). With the
OV9281's 1280×800 mode, the forced 1280×720 also tripped the geometry check every run.
"""

from __future__ import annotations

from ..__main__ import apply_cli_overrides, parse_args
from ..config import Config, load_config, save_config


def _saved_config(tmp_path) -> Config:
    cfg = Config()
    cfg.camera.frame_width, cfg.camera.frame_height = 1280, 800
    cfg.camera.bit_depth = 8
    cfg.camera.monochrome = False
    cfg.display.fullscreen = True
    cfg.waterfall.enabled = True
    path = tmp_path / "rig.toml"
    assert save_config(cfg, path)
    loaded, _ = load_config(path)
    return loaded


def test_file_settings_survive_a_plain_start(tmp_path) -> None:
    cfg = apply_cli_overrides(_saved_config(tmp_path), parse_args([]))
    assert (cfg.camera.frame_width, cfg.camera.frame_height) == (1280, 800)
    assert (cfg.camera.bit_depth, cfg.camera.monochrome) == (8, False)
    assert (cfg.display.fullscreen, cfg.waterfall.enabled) == (True, True)


def test_explicit_flags_still_override(tmp_path) -> None:
    args = parse_args(["--width", "640", "--bit-depth", "10", "--waterfall", "--color"])
    cfg = apply_cli_overrides(_saved_config(tmp_path), args)
    assert (cfg.camera.frame_width, cfg.camera.frame_height) == (640, 400)
    assert cfg.camera.bit_depth == 10
    assert cfg.camera.monochrome is False
    assert cfg.waterfall.enabled is True
