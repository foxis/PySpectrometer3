"""The shipped reference CSVs must be found whatever the working directory is.

Why: from any directory but the repo root, FL12 silently fell back to colour-science's
FL12 (strongest line at 610 nm; the shipped CSV's is at 614 nm), so calibration and its
tests changed with the cwd.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.reference_loader import ReferenceFileLoader
from ..data.reference_paths import ReferenceSearchPaths
from ..data.reference_spectra import ReferenceSource


def test_shipped_fl12_is_found_from_another_working_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    wl = np.linspace(380.0, 780.0, 401)

    from_file = ReferenceFileLoader(ReferenceSearchPaths.default()).get_interpolated(
        ReferenceSource.FL12, wl
    )

    assert from_file is not None
    assert abs(float(wl[np.argmax(from_file)]) - 614.0) <= 1.0


def test_a_reference_dir_in_the_working_directory_comes_first(tmp_path: Path, monkeypatch) -> None:
    """A user's own data/reference (cwd-relative, as configured) still wins over the shipped one."""
    own = tmp_path / "data" / "reference"
    own.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    dirs = ReferenceSearchPaths.default().resolved()

    assert dirs[0] == own
