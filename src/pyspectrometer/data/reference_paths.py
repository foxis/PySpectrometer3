"""Resolved reference CSV search paths (no module-level mutable dirs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..config import Config

# Checkout root (src/pyspectrometer/data/ -> repo), where the shipped data/reference lives.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ReferenceSearchPaths:
    """Directories to search for CIE / reference CSV files (relative: cwd, then project root)."""

    raw_dirs: tuple[Path, ...]

    @classmethod
    def default(cls) -> ReferenceSearchPaths:
        """Same defaults as legacy ``data/reference`` and ``output``."""
        return cls((Path("data") / "reference", Path("output")))

    @classmethod
    def from_config(cls, config: Config) -> ReferenceSearchPaths:
        """Build from ``config.export.reference_dirs`` (expanduser per path)."""
        return cls(tuple(Path(p).expanduser() for p in config.export.reference_dirs))

    def resolved(self) -> list[Path]:
        """Each relative path under :func:`Path.cwd` first, then under the project root.

        The second entry finds the shipped ``data/reference`` from any working directory;
        a cwd-relative directory (a user's own references) still comes first.
        """
        cwd = Path.cwd()
        out: list[Path] = []
        for d in self.raw_dirs:
            p = Path(d)
            candidates = [p] if p.is_absolute() else [cwd / p, _PROJECT_ROOT / p]
            out.extend(c for c in candidates if c not in out)
        return out
