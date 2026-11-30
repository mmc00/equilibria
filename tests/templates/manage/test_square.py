"""MANAGE's assembled 2015 system is square and is GAMS's (no solve).

The free 2015 cells that a row reads are exactly the CONVERT columns of the
recorded run (``gha2015_dict.txt``), 9,452; the active 2015 rows are GAMS's
rows, row by row. Without the reporting rows (``include_reporting=False``:
groups L and M of the design, 609 rows and columns) the core alone is square
at 8,843 against GAMS's rows and columns less those families. MAR-265 (an
equation over a repeated domain losing rows in the Pyomo backend) would show
here as missing rows.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.templates.manage._helpers import gams_cell, stepped

from equilibria.templates.manage.calibration import gams_key
from equilibria.templates.manage.convert import read_dict
from equilibria.templates.manage.template import (
    REPORTING_COLUMNS,
    REPORTING_FAMILIES,
    ManageTemplate,
)

YEAR = "2015"
ALL, CORE = 9452, 8843


@pytest.fixture(scope="module", params=[True, False], ids=["full", "core"])
def template(request, bau_path: Path) -> ManageTemplate:  # noqa: ANN001
    return ManageTemplate(bau_path=bau_path, include_reporting=request.param)


@pytest.fixture(scope="module")
def model(template):  # noqa: ANN001, ANN201
    return stepped(template)


@pytest.fixture(scope="module")
def names(dict_path: Path):  # noqa: ANN201
    return read_dict(dict_path)


def _drop_year(idx: tuple[str, ...]) -> tuple[str, ...]:
    return idx[:-1] if idx and idx[-1] == YEAR else idx


def test_reporting_split(names) -> None:  # noqa: ANN001
    assert len(names.rows) == len(names.cols) == ALL
    core_rows = [r for r in names.rows if r[0] not in REPORTING_FAMILIES]
    core_cols = [c for c in names.cols if c[0] not in REPORTING_COLUMNS]
    assert len(core_rows) == len(core_cols) == CORE


def test_reporting_is_on_by_default(bau_path: Path) -> None:
    template = ManageTemplate(bau_path=bau_path)
    assert template.include_reporting
    assert set(template.families()) >= REPORTING_FAMILIES


def test_square(model, template, names) -> None:  # noqa: ANN001
    """Free cells read by an active 2015 row == GAMS's columns; active 2015
    rows == GAMS's rows; 9,452 each (8,843 for the core alone)."""
    full = template.include_reporting

    def kept(fam: str, families: frozenset[str]) -> bool:
        return full or fam not in families

    gams_cols = {
        (f.lower(), _drop_year(i)) for f, i in names.cols if kept(f, REPORTING_COLUMNS)
    }
    ours_cols = {
        (name.lower(), gams_cell(name, key))
        for name, key in template.free_read(model, YEAR)
    }
    assert sorted(ours_cols - gams_cols)[:10] == []
    assert sorted(gams_cols - ours_cols)[:10] == []
    gams_rows = {
        (f, _drop_year(i)) for f, i in names.rows if kept(f, REPORTING_FAMILIES)
    }
    ours_rows = set()
    for fam in template.families():
        for key in model.active_rows(f"{fam}_con", YEAR):
            plain = tuple(str(k) for k in key)
            ours_rows.add((fam, gams_key(fam, plain)))
    assert sorted(ours_rows - gams_rows)[:10] == []
    assert sorted(gams_rows - ours_rows)[:10] == []
    size = ALL if full else CORE
    assert len(ours_cols) == len(ours_rows) == size


def test_only_2015_rows_are_active(model) -> None:  # noqa: ANN001
    for name in model.row_names():
        assert model.active_rows(name, "2014") == frozenset(), name
