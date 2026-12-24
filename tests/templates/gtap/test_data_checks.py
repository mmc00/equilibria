"""Loading a GTAP v7 base stops when the data are wrong (MAR-330): every test breaks one
thing in a good base and asks for the error that names it."""

from __future__ import annotations

import dataclasses
import shutil
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from equilibria.babel.har import read_har, write_har
from equilibria.cli import main
from equilibria.gtap import load
from equilibria.sources import dataset_dir

FILES = ("sets.har", "basedata.har", "default.prm", "baserate.har")
Edit = Callable[[dict], None]


def _base(tmp_path: Path, name: str, edit: Edit) -> Path:
    """A copy of nus333 whose file ``name`` went through ``edit``."""
    src = dataset_dir("nus333")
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


def _drop(header: str) -> Edit:
    return lambda headers: headers.pop(header)


def test_a_copy_of_a_good_base_loads(tmp_path: Path) -> None:
    """The writer adds no gap of its own, so the failures below come from the edit."""
    for name in ("sets.har", "basedata.har", "default.prm"):
        load(_base(tmp_path, name, lambda headers: None))


@pytest.mark.parametrize(
    ("header", "identity"),
    [
        ("EVFP", "costs of an activity"),
        ("MAKB", "supply of a commodity"),
        ("VDPB", "supply of a commodity"),
        ("VMPB", "imports of a commodity"),
        ("VFOB", "cif value of a trade flow"),
        ("VTWR", "transport margins"),
        ("VST", "transport margins"),
        ("VDEP", "saving of the world"),
        ("SAVE", "income of a region"),
        ("VMSB", "imports of a commodity"),
    ],
)
def test_one_cell_off_names_the_identity(
    tmp_path: Path, header: str, identity: str
) -> None:
    with pytest.raises(ValueError, match=identity) as err:
        load(_base(tmp_path, "basedata.har", _scale(header, 1.01)))
    assert "basedata.har" in str(err.value)


def test_another_tax_rate_is_not_an_error(tmp_path: Path) -> None:
    """The limit of the check: a flow wrong only after tax balances, at another rate."""
    load(_base(tmp_path, "basedata.har", _scale("VDPP", 1.01)))


def test_the_message_says_where_and_how_much(tmp_path: Path) -> None:
    def edit(headers: dict) -> None:
        array = headers["EVFP"].array.copy()
        array[1, 1, 0] += 5000.0  # LABOR in MFG, USA
        headers["EVFP"] = dataclasses.replace(headers["EVFP"], array=array)

    with pytest.raises(ValueError, match=r"\[MFG,USA\].* 4,999\.957 million") as err:
        load(_base(tmp_path, "basedata.har", edit))
    assert "EVFP" in str(err.value)


@pytest.mark.parametrize("header", ["VDFP", "VXSB", "MAKS", "SAVE"])
def test_a_missing_header_is_named(tmp_path: Path, header: str) -> None:
    with pytest.raises(ValueError, match=rf"no header {header}"):
        load(_base(tmp_path, "basedata.har", _drop(header)))


def test_a_flipped_sign_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"VDPP\[SER,ROW\] is negative"):
        load(_base(tmp_path, "basedata.har", _scale("VDPP", -1.0)))


def test_a_value_that_is_not_a_number_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"VDPP\[SER,ROW\] is not a number"):
        load(_base(tmp_path, "basedata.har", _scale("VDPP", float("nan"))))


def test_labels_in_another_order_than_the_sets(tmp_path: Path) -> None:
    """The reader takes cells by position: swapped regions would load as each other."""

    def edit(headers: dict) -> None:
        reg = headers["REG"]
        headers["REG"] = dataclasses.replace(reg, array=reg.array[::-1].copy())

    with pytest.raises(ValueError, match=r"REG.*sets\.har"):
        load(_base(tmp_path, "sets.har", edit))


@pytest.mark.parametrize("name", ["REG", "COMM", "ENDW", "MARG"])
def test_a_missing_set_is_named(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match=rf"no set {name}"):
        load(_base(tmp_path, "sets.har", _drop(name)))


@pytest.mark.parametrize("header", ["ESBD", "ESBV", "INCP"])
def test_a_missing_elasticity_is_named(tmp_path: Path, header: str) -> None:
    with pytest.raises(ValueError, match=rf"(?s)default\.prm.*no header {header}"):
        load(_base(tmp_path, "default.prm", _drop(header)))


def test_a_negative_elasticity_is_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"ESBM\[.*\] is negative"):
        load(_base(tmp_path, "default.prm", _scale("ESBM", -1.0)))


def test_the_doctor_says_it_without_a_traceback(tmp_path: Path) -> None:
    folder = _base(tmp_path, "basedata.har", _scale("VXSB", 1.01))
    r = CliRunner().invoke(main, ["doctor", "gtap", str(folder)])
    assert r.exit_code == 1
    assert "supply of a commodity" in " ".join(r.output.split())
    assert "Traceback" not in r.output
