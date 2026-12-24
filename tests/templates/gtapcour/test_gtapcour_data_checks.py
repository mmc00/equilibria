"""Loading a GTAPCOUR base stops when the data are wrong (MAR-330): GTAP 6's checks, and
the oligopoly headers agree with the goods ``OLIG`` marks."""

from __future__ import annotations

import dataclasses
import shutil
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.har import read_har, write_har
from equilibria.sources import dataset_dir
from equilibria.templates.gtapcour.calibration import calibrate
from equilibria.templates.gtapcour.data import load_gtapcour

FILES = ("sets.har", "basedata.har", "default.prm")
Edit = Callable[[np.ndarray], None]


def _base(tmp_path: Path, name: str, header: str, edit: Edit | None) -> Path:
    """A copy of gtapcour_28x3 with ``header`` of ``name`` edited, or dropped."""
    src = dataset_dir("gtapcour_28x3")
    for file in FILES:
        shutil.copy(src / file, tmp_path)
    headers = read_har(src / name)
    if edit is None:
        headers.pop(header)
    else:
        array = headers[header].array.copy()
        edit(array)
        headers[header] = dataclasses.replace(headers[header], array=array)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_har(tmp_path / name, headers)
    return tmp_path


def _first(value: float) -> Edit:
    def edit(array: np.ndarray) -> None:
        array.flat[0] = value

    return edit


@pytest.mark.parametrize("name", ["basedata.har", "default.prm"])
def test_a_copy_of_a_good_base_loads(tmp_path: Path, name: str) -> None:
    header = "CVR" if name == "basedata.har" else "OLIG"
    load_gtapcour(_base(tmp_path, name, header, lambda array: None))


def test_the_gtap6_checks_cover_it(tmp_path: Path) -> None:
    def edit(array: np.ndarray) -> None:
        array *= 1.01

    with pytest.raises(ValueError, match="saving, depreciation and imports"):
        load_gtapcour(_base(tmp_path, "basedata.har", "SAVE", edit))


@pytest.mark.parametrize(
    ("name", "header"),
    [("basedata.har", "CVR"), ("basedata.har", "SCAL"), ("default.prm", "OLIG")],
)
def test_a_missing_header_is_named(tmp_path: Path, name: str, header: str) -> None:
    with pytest.raises(ValueError, match=f"no header {header}"):
        load_gtapcour(_base(tmp_path, name, header, None))


@pytest.mark.parametrize("header", ["CVR", "SCAL"])
def test_a_negative_value_is_named(tmp_path: Path, header: str) -> None:
    with pytest.raises(ValueError, match=rf"{header}\[mtp,MOR\] is negative"):
        load_gtapcour(_base(tmp_path, "basedata.har", header, _first(-0.1)))


def test_one_more_oligopoly_than_the_data_have(tmp_path: Path) -> None:
    def edit(array: np.ndarray) -> None:
        array.flat[int(np.argmin(array))] = 1

    with pytest.raises(ValueError, match=r"CVR: its size is \(15, 3\), not \(16, 3\)"):
        load_gtapcour(_base(tmp_path, "default.prm", "OLIG", edit))


def test_another_good_marked_as_oligopoly(tmp_path: Path) -> None:
    """The same number of goods, so only the labels show it."""

    def edit(array: np.ndarray) -> None:
        on, off = int(np.argmax(array)), int(np.argmin(array))
        array.flat[on], array.flat[off] = 0, 1

    with pytest.raises(ValueError, match="CVR: its OLIG is"):
        load_gtapcour(_base(tmp_path, "default.prm", "OLIG", edit))


def test_no_oligopoly_at_all(tmp_path: Path) -> None:
    def edit(array: np.ndarray) -> None:
        array[...] = 0

    with pytest.raises(ValueError, match="OLIG marks no good"):
        load_gtapcour(_base(tmp_path, "default.prm", "OLIG", edit))


def test_a_conjectural_variation_above_the_elasticity_names_the_cell(
    tmp_path: Path,
) -> None:
    """The perceived elasticity needs the base shares, so the calibration looks."""
    data = load_gtapcour(_base(tmp_path, "basedata.har", "CVR", _first(50.0)))
    with pytest.raises(ValueError, match=r"CVR\[mtp,MOR\] is 50; .*elasticity"):
        calibrate(data)
