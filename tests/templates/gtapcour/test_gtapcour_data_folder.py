"""A GTAPCOUR database loaded from a folder outside ``data/`` (private data,
change gtapcour-private-data) reads as the same database loaded by name."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from equilibria.sources import dataset_dir
from equilibria.templates.gtapcour.data import load_gtapcour


def test_load_from_folder_equals_by_name(tmp_path: Path) -> None:
    folder = tmp_path / "case"
    shutil.copytree(dataset_dir("gtapcour_28x3"), folder)
    by_name, by_folder = load_gtapcour("gtapcour_28x3"), load_gtapcour(folder)
    assert by_folder.sets() == by_name.sets()
    assert by_folder.olig == by_name.olig
    for attr in ("cvr", "scal", "esubd", "esubm", "esubt"):
        assert np.array_equal(getattr(by_folder, attr), getattr(by_name, attr))
    assert np.array_equal(by_folder.base.vfm, by_name.base.vfm)


def test_load_missing_folder_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_gtapcour(tmp_path / "nowhere")
