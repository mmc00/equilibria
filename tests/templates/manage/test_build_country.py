"""``build_country``: MANAGE's base year made in Python, against GAMS (MAR-409).

Two comparisons. From the SAM of GAMS, everything the model reads is the same number
(``*_inventories.gdx``, where the gases are converted to CO2 equivalent, which the program
does not do: ``data/manage/gtap9_build/run_build.sh``). From GTAP, the whole chain, the only
difference is the balancing: Colombia was never used to write the code."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from equilibria.manage import build_country, load
from equilibria.sam_tools import GTAPDatabase
from equilibria.templates.manage.build import country
from equilibria.templates.manage.build.bridge import Bridge, bridge
from equilibria.templates.manage.build.demand import fit_cde
from equilibria.templates.manage.build.emissions import (
    HOUSEHOLDS,
    allocate,
    read_emissions,
)
from equilibria.templates.manage.build.initial import calibrate_country
from equilibria.templates.manage.build.sam import (
    SAMOptions,
    adapt,
    balance,
    foreign_debt,
)
from equilibria.templates.manage.calibration import Calibration, calibrate
from equilibria.templates.manage.data import MANAGEData
from equilibria.templates.manage.vintages import NEW

DATA = Path(__file__).resolve().parents[3] / "data/manage"
GAMS = DATA / "gams/dat"
COL_VINTAGES = DATA / "col_gtap9_vintages/gams_mcp_baseline_y2019_nlpec-ipopt/COL_BaU.gdx"  # fmt: skip
# GAMS stops the fit of the demand parameters at any level of eh: only proportions count
LEVEL_FREE = {"eh", "cdeint", "consscale", "uh", "p_akf"}
CONSTANT = {"walras"}


@pytest.fixture(autouse=True)
def cache(tmp_path_factory, monkeypatch) -> Path:
    folder = tmp_path_factory.getbasetemp() / "manage"
    monkeypatch.setenv("EQUILIBRIA_MANAGE_CACHE", str(folder))
    return folder


def _bridge(region: str) -> Bridge:
    data, options = GTAPDatabase(GAMS / "gtapData9.gdx"), SAMOptions()
    debt = foreign_debt(GAMS / "debtData.gdx", region)
    adapted = adapt(data, region, debt, options)
    settings = DATA / "gtap9_settings"
    return bridge(data, region, adapted, balance(adapted), debt, GAMS, settings)


def _lower(cells) -> dict:
    return {tuple(e.lower() for e in k): v for k, v in cells.items() if v}


def _wrong(ours, gams, rel: float, floor: float = 0.0) -> dict:
    """The cells further than ``rel``, or than ``floor`` times the largest one."""
    a, b = _lower(ours), _lower(gams)
    least = floor * max(map(abs, b.values()), default=0.0)
    return {
        k: (a.get(k, 0.0), b.get(k, 0.0))
        for k in a.keys() | b.keys()
        if abs(a.get(k, 0.0) - b.get(k, 0.0)) > max(rel * abs(b.get(k, 0.0)), least)
    }


@pytest.fixture(scope="module", params=["GHA", "CRI"])
def pair(request) -> tuple[MANAGEData, MANAGEData]:
    """Python's calibration of GAMS's own SAM, and GAMS's."""
    gams = load(DATA / f"gtap9_build/{request.param}_inventories.gdx")
    params = {k.lower(): v for k, v in gams.params.items()}
    sam = {k: v / gams.scale["inScale"] for k, v in params["sam"].items()}
    default = {k.lower(): v for (k,), v in params["defpar"].items()}
    given = replace(_bridge(request.param), sam=sam, default=default)
    ours = calibrate_country(
        given, GAMS / "gtapData9.gdx", GAMS / "ghg.gdx", 2015, "wtr"
    )
    return ours, gams


@pytest.mark.parametrize("kind", ["params", "base"])
def test_the_calibration_of_the_same_sam_is_the_one_of_gams(pair, kind) -> None:
    ours, gams = pair
    theirs = {k.lower(): v for k, v in getattr(gams, kind).items()}
    seen, wrong = 0, {}
    for name, cells in getattr(ours, kind).items():
        if name.lower() in LEVEL_FREE | CONSTANT | {"carbcnt"}:
            continue
        found = _wrong(cells, theirs.get(name.lower(), {}), 1e-5, 1e-6)
        seen += len(cells)
        if found:
            wrong[name] = found
    assert not wrong
    assert seen > 3000


def _cells(cal: Calibration, name: str, domains: tuple[str, ...]) -> dict:
    """The cells of an array that are not 0, by their labels: each run has its order."""
    values = cal.values[name]
    return {
        tuple(cal.sets[d][i] for d, i in zip(domains, at, strict=True)): values[at]
        for at in zip(*np.nonzero(values), strict=True)
    }


def from_sam_of(path: Path, region: str, last_year: int) -> MANAGEData:
    """Python's calibration, with old and new capital, of the SAM of a GAMS run."""
    gams = load(path)
    params = {k.lower(): v for k, v in gams.params.items()}
    sam = {k: v / gams.scale["inScale"] for k, v in params["sam"].items()}
    default = {k.lower(): v for (k,), v in params["defpar"].items()}
    return calibrate_country(
        replace(_bridge(region), sam=sam, default=default),
        GAMS / "gtapData9.gdx", GAMS / "ghg.gdx", last_year, "wtr", vintages=True,
    )  # fmt: skip


def test_old_and_new_capital_are_the_ones_of_gams() -> None:
    """Colombia. The emissions are left out: GAMS takes the gases in tonnes of the gas."""
    ours, gams = from_sam_of(COL_VINTAGES, "COL", 2019), load(COL_VINTAGES)
    assert ours.vintages and gams.vintages
    wrong, seen = set(), set()
    for kind in ("params", "base"):
        theirs = {k.lower(): v for k, v in getattr(gams, kind).items()}
        for name, cells in getattr(ours, kind).items():
            if _wrong(cells, theirs.get(name.lower(), {}), 1e-5, 1e-6):
                wrong.add(name)
            seen.add(name)
    wrong -= {n for n in wrong if n.lower() in LEVEL_FREE | CONSTANT | {"carbcnt"}}
    # GAMS leaves the shares of the old capital of its last year: compared below
    wrong.discard("p_alphaXfac")
    emissions = ("emi", "chiEmi", "p_rhoEmi", "p_phiEmi", "p_ghg", "reEscale")
    assert {n for n in wrong if not n.startswith(emissions)} == set()
    assert {f"p_sigmaXFac{NEW}", f"p_alphaXfac{NEW}", f"pxfac{NEW}", "rrat", "p_invElas"} <= seen  # fmt: skip
    sets = {k.lower(): set(v) for k, v in gams.sets.items()}
    for name in ("fmNestFmp", "fmNesting", "flagXfac"):
        assert set(ours.sets[name]) == sets[name.lower()], name
    # the shares of both trees in the base year, with no floor: a small share counts too
    a, b = calibrate(ours), calibrate(gams)
    for name in ("p_alphaXfac", f"p_alphaXfac{NEW}"):
        mine, theirs = (_cells(c, name, ("fpNest", "fpPar", "a")) for c in (a, b))
        assert len(mine) > 2000 and mine == pytest.approx(theirs, rel=1e-5), name


def test_the_demand_has_the_proportions_of_gams(pair) -> None:
    ours, gams = pair
    a, b = _lower(ours.base["eh"]), _lower(gams.base["eh"])
    shares = {k: v for k, v in _lower(ours.base["xakShr"]).items() if k in a}
    for k in a:
        mine = a[k] / sum(shares[j] * a[j] for j in shares)
        theirs = b[k] / sum(shares[j] * b[j] for j in shares)
        assert mine == pytest.approx(theirs, rel=1e-5, abs=1e-5)


def test_the_closure_is_the_one_of_gams(pair) -> None:
    ours, gams = pair
    theirs = {k.lower(): v for k, v in gams.fixed.items()}
    for name, cells in ours.fixed.items():
        a = {tuple(e.lower() for e in k) for k in cells if k[-1] == "2015"}
        b = {tuple(e.lower() for e in k) for k in theirs[name.lower()] if k[-1] == "2015"}  # fmt: skip
        assert a == b, name


def test_carbon_is_the_one_of_gams_where_there_is_land(pair) -> None:
    ours, gams = pair
    theirs = _lower(gams.params["carbCnt"])
    mine = _lower(ours.params["carbCnt"])
    assert mine and mine == pytest.approx({k: theirs[k] for k in mine}, rel=1e-6)


def test_the_whole_chain_gives_colombia() -> None:
    ours, gams = build_country("COL", 2019), load(DATA / "gtap9_build/COL_BaU.gdx")
    assert ours.years == gams.years
    # the balancing of GAMS stops short of the optimum here (test_build_sam)
    theirs = {k.lower(): v for k, v in gams.base.items()}
    for name in ("xp", "xa", "xe", "xm", "xfac", "yh", "xfd", "pa", "paf", "debtStk", "bh"):  # fmt: skip
        assert not _wrong(ours.base[name], theirs[name.lower()], 1e-2, 1e-4), name
    for name in ("p_GDP", "p_popT"):
        assert not _wrong(ours.params[name], gams.params[name], 1e-4)


@pytest.mark.parametrize("region", ["PAN", "BGR", "USA"])
def test_a_country_with_other_debt_or_subsidies_has_a_sound_base(region) -> None:
    # Panama has no debt data, Bulgaria pays back more than it borrows, and in the United
    # States a subsidy is all of a payment that is rounding. Loading checks the SAM.
    data = build_country(region, 2015)
    sam = data.params["sam"]
    assert not sam.get(("debt", "w-ww_world"))
    assert bool(sam.get(("w-ww_world", "debt"))) == (region == "BGR")


def test_a_country_is_made_once(cache, monkeypatch) -> None:
    first = build_country("COL", 2019)
    assert first.path is not None and first.path.parent == cache

    def never(*_args, **_kwargs):
        raise AssertionError("it was made again")

    monkeypatch.setattr(country, "calibrate_country", never)
    assert build_country("col", 2019).base == first.base
    with pytest.raises(AssertionError, match="made again"):
        build_country("COL", 2019, SAMOptions(debt_interest=6.0))
    with pytest.raises(AssertionError, match="made again"):
        build_country("COL", 2019, vintages=True)


def test_what_cannot_be_made_says_why() -> None:
    with pytest.raises(ValueError, match="last_year"):
        build_country("COL", 2014)
    with pytest.raises(ValueError, match="population"):
        build_country("XSM", 2015)
    with pytest.raises(ValueError, match="nowhere"):
        build_country("nowhere")
    with pytest.raises(ValueError, match="waste"):
        build_country("COL", 2015, waste="omn")


def test_a_download_that_is_not_the_file_is_refused(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "ghg.gdx").write_bytes(b"other")
    monkeypatch.setattr(country, "URL", source.as_uri() + "/")
    with pytest.raises(OSError, match="not the file"):
        country._download("ghg.gdx", country.FILES["ghg.gdx"], tmp_path)
    with pytest.raises(OSError, match="could not be downloaded"):
        country._download("unPop.gdx", country.FILES["unPop.gdx"], tmp_path)
    assert not list(tmp_path.glob("*.gdx*"))


def test_the_data_are_the_ones_the_code_expects() -> None:
    from equilibria.sources import sha256_file

    assert {n: sha256_file(GAMS / n) for n in country.FILES} == country.FILES


def test_a_demand_that_can_be_met_is_met() -> None:
    """With the elasticities of a known CDE system the fit is exact."""
    s, e, b = (np.array(v) for v in ([0.3, 0.7], [0.8, 1.2], [0.5, 0.4]))
    income = (e * b - s @ (e * b)) / (s @ e) - (b - 1) + s @ b
    price = (1 - b) * (s - 1) - s * (b + income - s @ b)
    goods = ("x", "y")
    found = fit_cde(
        *(dict(zip(goods, map(float, v), strict=True)) for v in (s, income, price))
    )
    e, b = (np.array([f[g] for g in goods]) for f in found)
    met = (e * b - s @ (e * b)) / (s @ e) - (b - 1) + s @ b
    assert met == pytest.approx(income, abs=1e-6)
    assert (1 - b) * (s - 1) - s * (b + met - s @ b) == pytest.approx(price, abs=1e-6)


def test_the_inventory_is_met_where_gtap_has_emissions() -> None:
    bought = {
        ("ch4", "gas", "ely"): 2.0,
        ("ch4", "gas", HOUSEHOLDS): 1.0,
    }
    inventory = {("ElecHeat", "ch4"): 5.0, ("Build", "ch4"): 3.0}
    shares = allocate(bought, inventory)
    for (who, gas), total in inventory.items():
        reached = math.fsum(
            v * bought[cell]
            for (i, cell), v in shares.items()
            if (i, cell[0]) == (who, gas)
        )
        assert reached == pytest.approx(total)


def test_the_gases_are_converted_to_co2_equivalent() -> None:
    """The file has 419 Mt of methane and 10.3 of nitrous oxide in the world (GTAP's
    memorandum of version 10A, figure G.1, in Gg): in Ghana 0.8925 and 0.0223."""
    cells, _ = read_emissions(GAMS / "gtapData9.gdx", "GHA")
    total = {g: sum(v for c, v in cells.items() if c[0] == g) for g in ("ch4", "n2o")}
    assert total["ch4"] == pytest.approx(21 * 0.8925, rel=1e-3)
    assert total["n2o"] == pytest.approx(310 * 0.0223, rel=1e-3)


def test_waste_is_in_the_sector_where_gtap_has_its_methane() -> None:
    """Public services by default, or the program's choice, water; the total is the same."""
    ours, program = (build_country("COL", 2015, waste=w) for w in ("osg", "wtr"))

    def methane(data: MANAGEData) -> dict[str, float]:
        out = {}
        for (inventory, gas), v in data.base["emiInv"].items():
            if gas == "ch4":
                out[inventory] = v * data.scale["reEscale"]
        return out

    assert methane(ours) == pytest.approx(methane(program), rel=1e-6)

    def waste(data: MANAGEData) -> set[str]:
        shares = data.params["p_ghgInvAlloc"]
        return {k[-1] for k, v in shares.items() if k[:2] == ("Waste", "ch4") and v}

    assert waste(ours) == {"a-osg"}
    assert waste(program) == {"a-wtr"}
