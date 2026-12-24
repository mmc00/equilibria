"""Loading a GTAP 6 base stops when the data are wrong (MAR-330): every test breaks one
thing in a good base and asks for the error that names it."""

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
from equilibria.templates.gtap6.data import load_gtap6

FILES = ("sets.har", "basedata.har", "default.prm")
Edit = Callable[[dict], None]


def _base(tmp_path: Path, name: str, edit: Edit) -> Path:
    """A copy of gtap6_3x3 whose file ``name`` went through ``edit``."""
    src = dataset_dir("gtap6_3x3")
    for file in FILES:
        shutil.copy(src / file, tmp_path)
    headers = read_har(src / name)
    edit(headers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_har(tmp_path / name, headers)
    return tmp_path


def _scale(header: str, factor: float) -> Edit:
    """The largest cell of ``header`` times ``factor``."""

    def edit(headers: dict) -> None:
        array = headers[header].array.copy()
        array.flat[int(np.argmax(np.abs(array)))] *= factor
        headers[header] = dataclasses.replace(headers[header], array=array)

    return edit


def _set(header: str, **changes: object) -> Edit:
    def edit(headers: dict) -> None:
        headers[header] = dataclasses.replace(headers[header], **changes)

    return edit


@pytest.mark.parametrize("name", FILES)
def test_a_copy_of_a_good_base_loads(tmp_path: Path, name: str) -> None:
    """The writer adds no gap of its own, so the failures below come from the edit."""
    load_gtap6(_base(tmp_path, name, lambda headers: None))


@pytest.mark.parametrize(
    ("header", "identity"),
    [
        ("VIMS", "imports of a good"),
        ("VIFM", "imports of a good"),
        ("VIPM", "imports of a good"),
        ("VIGM", "imports of a good"),
        ("VIWS", "cif value of a trade flow"),
        ("VXWD", "cif value of a trade flow"),
        ("VTWR", "transport margins"),
        ("VST", "transport margins"),
        ("SAVE", "saving, depreciation and imports of a region"),
        ("VDEP", "saving, depreciation and imports of a region"),
    ],
)
def test_one_cell_off_names_the_identity(
    tmp_path: Path, header: str, identity: str
) -> None:
    folder = _base(tmp_path, "basedata.har", _scale(header, 1.01))
    with pytest.raises(ValueError, match=r"basedata\.har: the data are wrong") as err:
        load_gtap6(folder)
    assert identity in str(err.value)


@pytest.mark.parametrize("header", ["VDFA", "VIFA"])
def test_investment_off_names_the_region(tmp_path: Path, header: str) -> None:
    """The investment column (CGDS) of what firms buy."""

    def edit(headers: dict) -> None:
        array = headers[header].array.copy()
        array[:, -1, 0] *= 1.01
        headers[header] = dataclasses.replace(headers[header], array=array)

    with pytest.raises(ValueError, match=r"investment and exports.* at \[USA\]"):
        load_gtap6(_base(tmp_path, "basedata.har", edit))


def test_the_message_gives_the_cell_and_the_gap(tmp_path: Path) -> None:
    def edit(headers: dict) -> None:
        array = headers["VIWS"].array.copy()
        array[0, 1, 0] += 500.0  # Food, EU_28 to USA
        headers["VIWS"] = dataclasses.replace(headers["VIWS"], array=array)

    with pytest.raises(
        ValueError, match=r"\[Food,EU_28,USA\].*500\.\d+ million dollars apart"
    ):
        load_gtap6(_base(tmp_path, "basedata.har", edit))


@pytest.mark.parametrize("header", ["VDFA", "VDPM", "EVFA", "VXMD", "VIMS_VIFM"])
def test_a_flow_wrong_on_one_side_of_a_tax_loads(tmp_path: Path, header: str) -> None:
    """The limit of the checks: gtap.tab has no value of output, so these only change
    a tax rate (``VIMS_VIFM``: an import and its use, together: the tariff)."""

    def tariff(headers: dict) -> None:
        for name, cell in (("VIMS", (0, 1, 0)), ("VIFM", (0, 0, 0))):
            array = headers[name].array.copy()
            array[cell] += 100.0
            headers[name] = dataclasses.replace(headers[name], array=array)

    def producer(headers: dict) -> None:
        array = headers[header].array.copy()
        array[(0,) * array.ndim] *= 1.01
        headers[header] = dataclasses.replace(headers[header], array=array)

    edit = tariff if header == "VIMS_VIFM" else producer
    load_gtap6(_base(tmp_path, "basedata.har", edit))


@pytest.mark.parametrize(
    ("name", "header"),
    [
        ("basedata.har", "VKB"),
        ("basedata.har", "EVOA"),
        ("default.prm", "ESBD"),
        ("default.prm", "SLUG"),
        ("default.prm", "RDLT"),
    ],
)
def test_a_missing_header_is_named(tmp_path: Path, name: str, header: str) -> None:
    with pytest.raises(ValueError, match=f"no header {header}"):
        load_gtap6(_base(tmp_path, name, lambda headers: headers.pop(header)))


@pytest.mark.parametrize(
    ("name", "header"),
    [("basedata.har", "VDFM"), ("basedata.har", "VKB"), ("default.prm", "ESBV")],
)
def test_a_wrong_sign_is_named(tmp_path: Path, name: str, header: str) -> None:
    with pytest.raises(ValueError, match=rf"{header}\[.*\] is negative"):
        load_gtap6(_base(tmp_path, name, _scale(header, -1.0)))


def test_not_a_number_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"VDPM\[.*\] is not a number"):
        load_gtap6(_base(tmp_path, "basedata.har", _scale("VDPM", np.nan)))


def test_regions_in_another_order_are_named(tmp_path: Path) -> None:
    """Cells are read by position: another order gives a region another one's data."""

    def edit(headers: dict) -> None:
        vkb = headers["VKB"]
        headers["VKB"] = dataclasses.replace(
            vkb, array=vkb.array[::-1].copy(), set_elements=[vkb.set_elements[0][::-1]]
        )

    with pytest.raises(ValueError, match=r"VKB: its REG is ROW, EU_28, USA"):
        load_gtap6(_base(tmp_path, "basedata.har", edit))


def test_a_header_of_another_size_is_named(tmp_path: Path) -> None:
    edit = _set("SLUG", array=np.array([[1], [0], [0]], dtype=np.int32))
    with pytest.raises(ValueError, match=r"SLUG: its size is \(3,.*ENDW"):
        load_gtap6(_base(tmp_path, "default.prm", edit))


def test_a_missing_set_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"sets\.har.*\n.*no set MARG"):
        load_gtap6(_base(tmp_path, "sets.har", lambda headers: headers.pop("MARG")))


def test_a_margin_that_is_not_a_good_is_named(tmp_path: Path) -> None:
    edit = _set("MARG", array=np.array(["Trucks"], dtype=object))
    with pytest.raises(ValueError, match="MARG has Trucks, not in TRAD"):
        load_gtap6(_base(tmp_path, "sets.har", edit))


def test_every_problem_is_listed_at_once(tmp_path: Path) -> None:
    def edit(headers: dict) -> None:
        headers.pop("VKB")
        _scale("VDFM", -1.0)(headers)

    with pytest.raises(ValueError, match="no header VKB") as err:
        load_gtap6(_base(tmp_path, "basedata.har", edit))
    assert "is negative" in str(err.value)
