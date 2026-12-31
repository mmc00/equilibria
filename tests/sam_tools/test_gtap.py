"""``sam_from_gtap``: a region's SAM from any GTAP database (MAR-410)."""

from __future__ import annotations

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.sam_tools import GTAPDatabase, sam_from_gtap

DATA = Path(__file__).resolve().parents[2] / "data"
HAR = sorted(
    f"{path.parent.parent.name}/{path.parent.name}"
    for path in DATA.glob("gtap[67]/*/basedata.har")
)
GTAP9 = DATA / "manage/gams/dat/gtapData9.gdx"
RAW = DATA / "manage/gtap9_raw_sam"
LABELS = {
    "t-stx": ("TAX", "sales"),
    "t-prodtax": ("TAX", "output"),
    "t-dirtax": ("TAX", "income"),
    "t-imp": ("TAX", "imports"),
    "t-exp": ("TAX", "exports"),
    "h-hhold": ("HHD", "household"),
    "g-govt": ("GOV", "government"),
    "i-cgds": ("INV", "investment"),
    "w-ww_world": ("ROW", "world"),
}
KINDS = {"a": "ACT", "c": "COM", "f": "FAC"}


def _cells(sam) -> dict:
    """The SAM's cells other than zero, with the names in lower case."""
    keys = [(kind, name.lower()) for kind, name in sam.row_keys]
    return {(keys[i], keys[j]): sam.matrix[i, j] for i, j in np.argwhere(sam.matrix)}


@pytest.fixture(scope="module")
def gtap9() -> GTAPDatabase:
    return GTAPDatabase(GTAP9)


@pytest.mark.parametrize("dataset", HAR)
def test_every_region_balances_and_saves_what_the_database_says(dataset: str) -> None:
    data = GTAPDatabase(DATA / dataset / "basedata.har")
    for region in data.regions:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error"
            )  # a warning is an account that does not balance
            sam = sam_from_gtap(data, region)
        cells = _cells(sam)
        # the saving is not read for the SAM: it is what each account has left
        saved = sum(
            value
            for (row, col), value in cells.items()
            if row[0] == "INV" and col[0] in ("HHD", "GOV")
        )
        said = sum(sum(data.flow(n, region).values()) for n in ("save", "vdep"))
        assert saved == pytest.approx(said, rel=2e-5), region


def test_the_classic_and_the_new_names_give_the_same_economy() -> None:
    old, new = (
        _cells(sam_from_gtap(DATA / f"gtap{v}/gtap{v}_3x3/basedata.har", "USA"))
        for v in (6, 7)
    )
    for part in ("HHD", "GOV", "INV", "ROW"):
        for side in (0, 1):
            a, b = (
                sum(v for key, v in cells.items() if key[side][0] == part)
                for cells in (old, new)
            )
            assert a == pytest.approx(b, rel=1e-6), part


def test_a_gdx_and_a_har_give_the_same_sam() -> None:
    folder = DATA / "gtap7/9x10"
    har = _cells(sam_from_gtap(folder / "basedata.har", "Oceania"))
    gdx = _cells(sam_from_gtap(folder / "basedata-9x10.gdx", "oceania"))
    assert har.keys() == gdx.keys()
    assert max(abs(har[k] - gdx[k]) for k in har) < 1e-6


@pytest.mark.parametrize("region", ["GHA", "CRI"])
def test_gtap9_has_the_cells_of_manage(gtap9: GTAPDatabase, region: str) -> None:
    """GAMS's SAM before MANAGE's own changes. What differs is what its program had
    already cleaned: inputs under 0.01 % of the buyer's, activities under 3 million, and
    up to 1 % of the factor costs moved to capital where it has almost none."""
    with pytest.warns(UserWarning, match="ACT.OAP"):
        ours = _cells(sam_from_gtap(gtap9, region, land_zones=True))
    gams = {}
    raw = read_parameter_values(read_gdx(RAW / f"{region}_raw_sam.gdx"), "samFin")
    for (row, col, _), value in raw.items():
        key = []
        for label in (row.removesuffix("_i"), col.removesuffix("_i")):
            kind, _, name = label.lower().partition("-")
            tax = ("TAX", f"factor {name}")
            other = tax if kind == "t" else (KINDS.get(kind, kind), name)
            key.append(LABELS.get(label, other))
        if value:
            gams[tuple(key)] = value

    bought, sold, cost, capital = (defaultdict(float) for _ in range(4))
    for (row, col), value in ours.items():
        if row[0] == "COM":
            bought[col] += value
        if row[0] == "ACT":
            sold[row] += value
        if row[0] == "FAC":
            cost[col] += value
            if row[1] == "capital":
                capital[col] += value
    small = {a for a, value in sold.items() if value <= 3}
    small |= {("ACT", c[1]) for c in bought if c[0] == "ACT" and c not in sold}
    moved = {
        a for a in cost if capital[a] <= 1e-2 * cost[a] or capital[a] <= 5e-4 * sold[a]
    } | small

    dropped: dict = defaultdict(float)
    checked = 0
    for key in ours.keys() | gams.keys():
        row, col = key
        mine, theirs = ours.get(key, 0.0), gams.get(key, 0.0)
        if row[0] == "COM" and theirs == 0:
            assert col in small or mine < 1e-4 * bought[col], key
            dropped[row] += mine if col[0] != "ROW" else 0.0
            continue
        if row[0] == "INV" or ("TAX", "sales") in key or ("TAX", "income") in key:
            continue  # below, or not in GAMS's file yet
        if {row, col} & moved or col[0] == "FAC" or row == ("GOV", "government"):
            continue  # the totals of what was moved
        if row[0] == "TAX" and col[0] == "COM" and ("ACT", col[1]) in small:
            continue  # GAMS sends no exports of what it does not make
        assert mine == pytest.approx(theirs, rel=1e-6, abs=1e-9), key
        checked += 1
    assert checked > 1500
    # GAMS does not tax the income of the land when it is split among zones
    paid = {
        name: sum(v for (row, _), v in cells.items() if row[0] == "FAC")
        for name, cells in (("ours", ours), ("gams", gams))
    }
    land = sum(v for (f, _), v in gtap9.flow("vfm", region).items() if f == "Land")
    kept = gtap9.flow("evoa", region)[("Land",)]
    income = (("TAX", "income"), ("HHD", "household"))
    assert ours[income] - gams[income] == pytest.approx(
        land - kept + paid["ours"] - paid["gams"], abs=1e-3
    )
    # the sales tax falls by the inputs that were dropped
    for (row, col), value in ours.items():
        if row == ("TAX", "sales"):
            assert gams[row, col] == pytest.approx(value - dropped[col], abs=1e-4), col


def test_gtap9_gap_is_a_move_among_the_farm_activities(gtap9: GTAPDatabase) -> None:
    with pytest.warns(UserWarning, match="the database does not"):
        sam = sam_from_gtap(gtap9, "cri")
    gaps = dict(zip(sam.row_keys, sam.matrix.sum(1) - sam.matrix.sum(0), strict=True))
    farm = {a for (f, a) in gtap9.flow("vfm", "CRI") if f == "Land"} | {"OAP"}
    assert abs(gaps["ACT", "OAP"]) > 50
    assert abs(sum(v for (_, name), v in gaps.items() if name in farm)) < 0.01
    assert max(abs(v) for (_, name), v in gaps.items() if name not in farm) < 0.01


def test_land_is_not_counted_twice(gtap9: GTAPDatabase) -> None:
    with pytest.warns(UserWarning):
        land = _cells(sam_from_gtap(gtap9, "GHA"))
        zones = _cells(sam_from_gtap(gtap9, "GHA", land_zones=True))
    income = [
        sum(v for (row, col), v in cells.items() if row[0] == "HHD" and col[0] == "FAC")
        for cells in (land, zones)
    ]
    assert income[0] == pytest.approx(income[1], rel=1e-6)
    assert ("FAC", "land") in {row for row, _ in land}
    assert ("FAC", "land") not in {row for row, _ in zones}


def test_what_it_cannot_read_is_an_error() -> None:
    folder = DATA / "gtap7/gtap7_3x3"
    with pytest.raises(ValueError, match="no region 'CRI'.*USA"):
        sam_from_gtap(folder / "basedata.har", "CRI")
    with pytest.raises(ValueError, match="is not a GTAP database"):
        GTAPDatabase(folder / "sets.har")
    with pytest.raises(FileNotFoundError, match="no GTAP database at"):
        GTAPDatabase(folder / "nothing.har")
    with pytest.raises(ValueError, match="no agro-ecological zones"):
        sam_from_gtap(folder / "basedata.har", "USA", land_zones=True)
    with pytest.raises(ValueError, match="has no EVOA"):
        GTAPDatabase(folder / "basedata.har").flow("evoa", "USA")
