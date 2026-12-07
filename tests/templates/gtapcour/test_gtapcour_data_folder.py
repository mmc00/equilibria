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


def test_olig_with_a_singleton_axis(tmp_path: Path) -> None:
    """comex_gtap's ``default.prm`` stores OLIG over (TRAD_COMM, OLIG) with
    the second axis of size 1; GEMPACK reads it as OLIG(TRAD_COMM), and so do
    we."""
    from equilibria.babel.har.reader import read_har
    from equilibria.babel.har.symbols import HeaderArray
    from equilibria.babel.har.writer import write_har

    folder = tmp_path / "case"
    shutil.copytree(dataset_dir("gtapcour_28x3"), folder)
    prm = read_har(folder / "default.prm")
    olig = prm["OLIG"]
    trad = list(load_gtapcour("gtapcour_28x3").base.trad)
    prm["OLIG"] = HeaderArray(
        "OLIG", "OLIG", olig.long_name, np.asarray(olig.array).reshape(-1, 1),
        ["TRAD_COMM", "OLIG"], [trad, ["olig"]],
    )  # fmt: skip
    write_har(folder / "default.prm", prm)
    assert load_gtapcour(folder).olig == load_gtapcour("gtapcour_28x3").olig
