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
