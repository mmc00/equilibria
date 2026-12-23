"""The cmf reader: the closure and the shocks of every recorded GEMSIM run."""

from __future__ import annotations

import pytest

from equilibria.templates.horridge_simple.cmf import (
    experiments,
    read_cmf,
    run_cmf,
)
from equilibria.templates.horridge_simple.data import DATASETS, load_simple

SMALL = "horridge_simple"


def test_the_27_runs_are_recorded() -> None:
    runs = [(d, e) for d in DATASETS for e in experiments(d)]
    assert len(runs) == 27
    assert set(experiments(SMALL)) >= {"fixcap", "mobcap", "tariff10"}


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_run_reads(dataset: str) -> None:
    data = load_simple(dataset)
    for exp in experiments(dataset):
        run = read_cmf(run_cmf(dataset, exp), data)
        closure = "mobcap" if exp == "mobcap" or exp.endswith("_mobcap") else "fixcap"
        assert run.closure == closure, exp
        assert run.shocks, exp


def test_small_dataset_shocks() -> None:
    data = load_simple(SMALL)
    got = {e: read_cmf(run_cmf(SMALL, e), data).shocks for e in experiments(SMALL)}
    assert got["prod_fixcap"] == {"afac": {("Labor", "srv"): -10.0}}
    assert got["fixcap"] == got["prod_fixcap"]  # "Srv" in the old cmf
    assert got["pfimp_mobcap"] == {"pfimp": {("mnf",): 10.0}}
    assert got["fqexp_fixcap"] == {"fqexp": {("agr",): 10.0}}
    assert got["ftot_mobcap"] == {"ftot": {("Gov",): 5.0}}
    assert got["tariff10"] == {"pfimp": {(c,): 10.0 for c in data.coms}}


def test_big_dataset_uniform_over_a_set() -> None:
    data = load_simple("horridge_simple_d050")
    run = read_cmf(run_cmf("horridge_simple_d050", "prod_mobcap"), data)
    assert run.shocks == {"afac": {("Labor", i): -2.0 for i in data.inds}}
    run = read_cmf(run_cmf("horridge_simple_d050", "ftot_fixcap"), data)
    assert run.shocks == {"ftot": {("Gov",): 0.5}}


def test_unknown_closure_is_an_error(tmp_path) -> None:  # noqa: ANN001
    data = load_simple(SMALL)
    text = run_cmf(SMALL, "prod_fixcap").read_text()
    bad = tmp_path / "bad.cmf"
    bad.write_text(text.replace("Exogenous      fqexp", "Exogenous      xexp"))
    with pytest.raises(ValueError, match="closure"):
        read_cmf(bad, data)


# the 5-sector dataset's elements, typed from simdata.har (not from the reader)
INDS = ("agr", "min", "mnf", "rsd", "srv")
FACS = ("Capital", "Labor")
COMMON = {
    *(("afac", (f, i)) for f in FACS for i in INDS),
    *(("fqexp", (c,)) for c in INDS),
    *(("pfimp", (c,)) for c in INDS),
    *(("ftot", (u,)) for u in ("Hou", "Gov", "Inv")),
    ("phi", ()),
}
# mobcap: the TABMate closure as listed (afac ffac fqexp ftot pfimp phi xfac_i)
MOBCAP = {
    *COMMON,
    *(("ffac", (f, i)) for f in FACS for i in INDS),
    ("xfac_i", ("Capital",)),
    ("xfac_i", ("Labor",)),
}
# fixcap: swap xfac("capital",IND) = ffac("capital",IND) fixes xfac(Capital,i)
# and frees ffac(Capital,i); swap ffac_i("capital") = xfac_i("capital") fixes
# ffac_i(Capital) and frees xfac_i(Capital)
FIXCAP = {
    *COMMON,
    *(("ffac", ("Labor", i)) for i in INDS),
    *(("xfac", ("Capital", i)) for i in INDS),
    ("xfac_i", ("Labor",)),
    ("ffac_i", ("Capital",)),
}


@pytest.mark.parametrize(
    ("experiment", "expected"),
    [("prod_mobcap", MOBCAP), ("mobcap", MOBCAP), ("prod_fixcap", FIXCAP),
     ("fixcap", FIXCAP), ("tariff10", FIXCAP)],
)  # fmt: skip
def test_closure_cells_after_swaps(experiment: str, expected: set) -> None:
    run = read_cmf(run_cmf(SMALL, experiment), load_simple(SMALL))
    assert set(run.exogenous) == expected


def test_swaps_move_the_capital_cells() -> None:
    data = load_simple(SMALL)
    fix = read_cmf(run_cmf(SMALL, "prod_fixcap"), data).exogenous
    mob = read_cmf(run_cmf(SMALL, "prod_mobcap"), data).exogenous
    for i in INDS:
        assert ("xfac", ("Capital", i)) in fix and ("xfac", ("Capital", i)) not in mob
        assert ("ffac", ("Capital", i)) in mob and ("ffac", ("Capital", i)) not in fix
        assert ("ffac", ("Labor", i)) in fix and ("ffac", ("Labor", i)) in mob
    assert ("ffac_i", ("Capital",)) in fix and ("ffac_i", ("Capital",)) not in mob
    assert ("xfac_i", ("Capital",)) in mob and ("xfac_i", ("Capital",)) not in fix
    assert ("xfac_i", ("Labor",)) in fix and ("xfac_i", ("Labor",)) in mob
    assert len(fix) == len(mob) == 36


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_run_of_a_closure_has_the_same_cells(dataset: str) -> None:
    data = load_simple(dataset)
    by_closure: dict[str, set] = {}
    for exp in experiments(dataset):
        run = read_cmf(run_cmf(dataset, exp), data)
        by_closure.setdefault(run.closure, set()).add(run.exogenous)
    assert {k: len(v) for k, v in by_closure.items()} == {"fixcap": 1, "mobcap": 1}


def test_swap_of_an_endogenous_cell_is_an_error(tmp_path) -> None:  # noqa: ANN001
    data = load_simple(SMALL)
    text = run_cmf(SMALL, "prod_fixcap").read_text()
    bad = tmp_path / "bad.cmf"
    # z is endogenous: it cannot leave the exogenous list
    bad.write_text(text.replace('ffac("capital",IND);', "z(IND);"))
    with pytest.raises(ValueError, match="not exogenous"):
        read_cmf(bad, data)


def test_shock_on_an_endogenous_cell_is_an_error(tmp_path) -> None:  # noqa: ANN001
    data = load_simple(SMALL)
    text = run_cmf(SMALL, "prod_mobcap").read_text()
    bad = tmp_path / "bad.cmf"
    bad.write_text(text.replace('afac("Labor", "srv")', 'xfac("Labor", "srv")'))
    with pytest.raises(ValueError, match="endogenous"):
        read_cmf(bad, data)


def _bad_shock(tmp_path, line: str):  # noqa: ANN001, ANN202
    text = run_cmf(SMALL, "prod_mobcap").read_text()
    bad = tmp_path / "bad.cmf"
    bad.write_text(text.replace('shock afac("Labor", "srv") = -10;', line))
    return bad


def test_a_cell_shocked_twice_is_an_error(tmp_path) -> None:  # noqa: ANN001
    bad = _bad_shock(
        tmp_path,
        'shock afac("Labor", "srv") = -10; shock afac("Labor", IND) = uniform -2;',
    )
    with pytest.raises(ValueError, match="shocked twice"):
        read_cmf(bad, load_simple(SMALL))


def test_one_value_over_many_cells_needs_uniform(tmp_path) -> None:  # noqa: ANN001
    bad = _bad_shock(tmp_path, 'shock afac("Labor", IND) = -2;')
    with pytest.raises(ValueError, match="uniform"):
        read_cmf(bad, load_simple(SMALL))
