"""MANAGE's SAM from GTAP 9, against the program of the World Bank in GAMS (MAR-409).

Ghana and Costa Rica were used to write the code. The others were not: Colombia has a
government that borrows, El Salvador a household that spends more than its income, Bulgaria a
foreign debt that falls, and Panama no debt data."""

from __future__ import annotations

from pathlib import Path

import pytest

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.sam_tools import GTAPDatabase
from equilibria.templates.manage.build import sam as build

DATA = Path(__file__).resolve().parents[3] / "data/manage"
REGIONS = ("GHA", "CRI", "COL", "SLV", "BGR", "PAN")
LABELS = {
    "t-stx": build.SALES,
    "t-prodtax": build.OUTPUT,
    "t-dirtax": build.INCOME,
    "t-imp": build.IMPORTS,
    "t-exp": build.EXPORTS,
    "h-hhold": build.HOUSEHOLD,
    "g-govt": build.GOVERNMENT,
    "e-ent": build.ENTERPRISE,
    "i-cgds": build.INVESTMENT,
    "w-ww_world": build.WORLD,
    "debt": build.DEBT,
}
KINDS = {"a": "ACT", "c": "COM", "f": "FAC"}


def _account(label: str) -> tuple[str, str]:
    label = label.lower().removesuffix("_i")
    if label in LABELS:
        return LABELS[label]
    kind, _, name = label.partition("-")
    return ("TAX", f"factor {name}") if kind == "t" else (KINDS[kind], name)


def _gams(region: str, stage: str) -> build.Flows:
    path = DATA / f"gtap9_sam_stages/{region}_{stage}.gdx"
    return {
        (_account(row), _account(col)): value
        for (row, col, _), value in read_parameter_values(
            read_gdx(path), "samFin"
        ).items()
        if value
    }


def _lower(flows: build.Flows) -> build.Flows:
    return {
        ((r, row.lower()), (c, col.lower())): v
        for ((r, row), (c, col)), v in flows.items()
    }


@pytest.fixture(scope="module")
def adapted() -> dict[str, build.Flows]:
    gtap9 = GTAPDatabase(DATA / "gams/dat/gtapData9.gdx")
    debt = DATA / "gams/dat/debtData.gdx"
    return {
        region: _lower(build.adapt(gtap9, region, build.foreign_debt(debt, region)))
        for region in REGIONS
    }


@pytest.mark.parametrize("region", REGIONS)
def test_every_cell_before_the_balancing_is_the_one_of_gams(adapted, region) -> None:
    ours, gams = adapted[region], _gams(region, "pre")
    assert ours.keys() == gams.keys()
    assert len(ours) > 2000
    wrong = {k for k in ours if abs(ours[k] - gams[k]) > 1e-9 * abs(gams[k])}
    assert not wrong


def _distance(flows: build.Flows, start: build.Flows) -> float:
    return sum(((flows[k] - v) / (v + 1e-6)) ** 2 for k, v in start.items())


@pytest.mark.parametrize("region", REGIONS)
def test_the_balanced_sam_is_the_closest_one(adapted, region) -> None:
    start = adapted[region]
    ours, gams = build.balance(start), _gams(region, "post")
    for account in {a for key in ours for a in key}:
        received = sum(v for (row, _), v in ours.items() if row == account)
        paid = sum(v for (_, col), v in ours.items() if col == account)
        assert received == pytest.approx(paid, abs=1e-6), account
    assert all((ours[k] > 0) == (v > 0) for k, v in start.items())
    # never further than GAMS, up to the tolerance GAMS solves the limits to
    assert _distance(ours, start) <= _distance(gams, start) + 5e-3
    if region in ("GHA", "CRI", "SLV", "PAN"):
        # GAMS stops short of the optimum in Bulgaria and Colombia; with a tighter
        # tolerance it gives this table for Bulgaria
        far = {
            k
            for k, v in gams.items()
            if abs(v) > 1e-2 and abs(ours[k] - v) > 3e-4 * abs(v)
        }
        assert not far


def test_debt_that_is_not_defined_is_an_error() -> None:
    debt = DATA / "gams/dat/debtData.gdx"
    with pytest.raises(ValueError, match="debt of IRQ in 2010 is not defined"):
        build.foreign_debt(debt, "IRQ", "2010")
    assert build.foreign_debt(debt, "PAN") == build.ForeignDebt()
