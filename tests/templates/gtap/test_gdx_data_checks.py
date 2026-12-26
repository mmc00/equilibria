"""Loading a GTAP v7 base from GDX stops when the data are wrong (MAR-330), as from HAR:
every test breaks one thing in the 9x10 base and asks for the error that names it."""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.babel.gdx.symbols import Parameter, Set
from equilibria.babel.gdx.writer import write_gdx
from equilibria.sources import dataset_dir
from equilibria.templates.gtap.gtap_data_checks import (
    FLOWS,
    GDX_ELASTICITIES,
    GDX_OPTIONAL_ELASTICITIES,
    OPTIONAL_FLOWS,
    check_basedata_gdx,
    check_elasticities_gdx,
)
from equilibria.templates.gtap.gtap_parameters import GTAPParameters
from equilibria.templates.gtap.gtap_sets import GTAPSets

SRC = dataset_dir("9x10")
FLOWS_FILE, ELASTICITIES_FILE = "basedata-9x10.gdx", "default-9x10.gdx"
Values = dict[str, dict[tuple[str, ...], float]]


@pytest.fixture(scope="module")
def sets() -> GTAPSets:
    out = GTAPSets()
    out.load_from_gdx(SRC / FLOWS_FILE)
    return out


def _values(file: str) -> Values:
    data = read_gdx(SRC / file)
    specs = {**FLOWS, **OPTIONAL_FLOWS, **GDX_ELASTICITIES, **GDX_OPTIONAL_ELASTICITIES}
    there = {s["name"] for s in data["symbols"]}
    return {name: read_parameter_values(data, name) for name in specs if name in there}


def _base(tmp_path: Path, sets: GTAPSets, file: str, edit: Callable[[Values], object]):
    """The 9x10 base with ``file`` written again after ``edit``, loaded."""
    values = _values(file)
    edit(values)
    symbols: list = [
        Set(name=name, dimensions=1, elements=[[e] for e in elements])
        for name, elements in (
            ("REG", sets.r), ("COMM", sets.i), ("ACTS", sets.a),
            ("ENDW", sets.f), ("MARG", sets.marg),
        )
    ]  # fmt: skip
    dims = {**FLOWS, **OPTIONAL_FLOWS, **GDX_ELASTICITIES, **GDX_OPTIONAL_ELASTICITIES}
    for name, cells in values.items():
        records = [
            (list(k if isinstance(k, tuple) else (k,)), v) for k, v in cells.items()
        ]
        symbols.append(
            Parameter(
                name=name, dimensions=len(dims[name.upper()].split()), records=records
            )
        )
    for other in (FLOWS_FILE, ELASTICITIES_FILE):
        if other != file:
            shutil.copy(SRC / other, tmp_path)
    write_gdx(tmp_path / file, symbols)
    params = GTAPParameters()
    params.load_from_gdx(tmp_path / FLOWS_FILE)
    return params


def _scale(name: str, factor: float) -> Callable[[Values], None]:
    """The largest cell of ``name`` times ``factor``."""

    def edit(values: Values) -> None:
        cells = values[name]
        cells[max(cells, key=lambda k: abs(cells[k]))] *= factor

    return edit


@pytest.mark.parametrize("file", [FLOWS_FILE, ELASTICITIES_FILE])
def test_a_copy_of_a_good_base_loads(tmp_path: Path, sets: GTAPSets, file: str) -> None:
    """The writer adds nothing of its own, so the failures below come from the edit."""
    params = _base(tmp_path, sets, file, lambda values: None)
    good = GTAPParameters()
    good.load_from_gdx(SRC / FLOWS_FILE)
    assert params.benchmark.evfb == good.benchmark.evfb
    assert params.elasticities.esubd == good.elasticities.esubd


@pytest.mark.parametrize(
    ("name", "identity"),
    [
        ("EVFP", "costs of an activity"),
        ("MAKB", "supply of a commodity"),
        ("VMPB", "imports of a commodity"),
        ("VFOB", "cif value of a trade flow"),
        ("VST", "transport margins"),
        ("VDEP", "saving of the world"),
        ("SAVE", "income of a region"),
    ],
)
def test_one_cell_off_names_the_identity(
    tmp_path: Path, sets: GTAPSets, name: str, identity: str
) -> None:
    with pytest.raises(ValueError, match=identity) as err:
        _base(tmp_path, sets, FLOWS_FILE, _scale(name, 1.01))
    assert FLOWS_FILE in str(err.value)


def test_a_missing_flow_and_a_negative_one_are_named(
    tmp_path: Path, sets: GTAPSets
) -> None:
    def edit(values: Values) -> None:
        del values["VTWR"]
        _scale("VDPP", -1.0)(values)

    with pytest.raises(ValueError, match="no header VTWR") as err:
        _base(tmp_path, sets, FLOWS_FILE, edit)
    assert "VDPP[" in str(err.value)
    assert "is negative" in str(err.value)


def test_a_cell_outside_the_sets_is_named(tmp_path: Path, sets: GTAPSets) -> None:
    def edit(values: Values) -> None:
        values["SAVE"][("Atlantis",)] = 1.0

    with pytest.raises(ValueError, match=r"SAVE\[Atlantis\] is not in the sets"):
        _base(tmp_path, sets, FLOWS_FILE, edit)


def test_a_missing_set_is_named(sets: GTAPSets) -> None:
    without = dataclasses.replace(sets, marg=[])
    with pytest.raises(ValueError, match="no set MARG"):
        check_basedata_gdx(read_gdx(SRC / FLOWS_FILE), without, SRC / FLOWS_FILE)


def test_a_missing_elasticity_is_named(tmp_path: Path, sets: GTAPSets) -> None:
    with pytest.raises(ValueError, match="no header ESUBD") as err:
        _base(tmp_path, sets, ELASTICITIES_FILE, lambda values: values.pop("ESUBD"))
    assert ELASTICITIES_FILE in str(err.value)


def test_a_flow_in_lower_case_is_named(tmp_path: Path, sets: GTAPSets) -> None:
    """The loader looks for the names in capitals, as standard_gtap_7 writes them."""

    def edit(values: Values) -> None:
        values["makb"] = values.pop("MAKB")

    with pytest.raises(ValueError, match="MAKB is written makb"):
        _base(tmp_path, sets, FLOWS_FILE, edit)


def test_a_base_without_its_elasticities_does_not_load(tmp_path: Path) -> None:
    """It used to load with every elasticity empty and no warning."""
    shutil.copy(SRC / FLOWS_FILE, tmp_path)
    with pytest.raises(ValueError, match="no header ESUBVA"):
        GTAPParameters().load_from_gdx(tmp_path / FLOWS_FILE)


@pytest.mark.parametrize(
    ("flows", "elasticities"),
    [(FLOWS_FILE, ELASTICITIES_FILE), ("9x10Dat.gdx", "9x10Prm.gdx")],
)
def test_the_recorded_bases_pass(flows: str, elasticities: str) -> None:
    sets = GTAPSets()
    sets.load_from_gdx(SRC / flows)
    check_basedata_gdx(read_gdx(SRC / flows), sets, SRC / flows)
    check_elasticities_gdx(read_gdx(SRC / elasticities), sets, SRC / elasticities)
