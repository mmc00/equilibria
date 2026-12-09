"""results() of the gtap6 door: Richardson by default, the same numbers as the
parity harness, and a shock() that checks the cells against the closure."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pytest

from equilibria.core.exercise import Exercise
from equilibria.gtap6._results import Gtap6Results, results, shock
from equilibria.templates.gtap6.cmf import load_run
from equilibria.templates.gtap6.data import load_gtap6
from equilibria.templates.gtap6.parity import richardson_run
from equilibria.templates.gtap6.recipe import gtap6_path
from equilibria.templates.gtap6.reports import percent
from equilibria.templates.gtap6.template import Gtap6, levels_shock

# every test solves the model: Newton with MUMPS on the ASL evaluator
pytestmark = [pytest.mark.needs_asl, pytest.mark.needs_mumps]

DATASET, RUN = "gtap6_3x3", "tariff_std"


def _exercise(
    steps: int = 2, divisia: Literal["tornqvist", "fisher"] = "tornqvist"
) -> Exercise:
    run = load_run(DATASET, RUN)
    return Exercise(
        Gtap6(dataset=DATASET, closure=run.closure, divisia=divisia),
        gtap6_path(steps=steps),
        shock=levels_shock(run.shocks),
    )


@pytest.fixture(scope="module")
def solved() -> Exercise:
    ex = _exercise()
    ex.run()
    return ex


def test_results_before_run_raises() -> None:
    with pytest.raises(RuntimeError, match=r"ex\.run\(\)"):
        results(_exercise())


def test_default_equals_the_parity_harness(solved: Exercise, caplog) -> None:  # noqa: ANN001
    """The door's default is the K/2K Richardson combination: the numbers the
    parity tests compare with GEMSIM."""
    with caplog.at_level(logging.INFO):
        r = results(solved)
    assert any("2K=4" in m for m in caplog.messages)
    ref, _ = richardson_run(DATASET, RUN, steps=(2, 4))
    for name in ("qo", "pm", "qxs", "EV", "qgdp"):
        kind, raw = ref[name]
        want = np.asarray(percent(kind, np.asarray(raw))).ravel()
        got = r.tables[name].iloc[:, 0].to_numpy()
        # two solves of the same path agree to ~1e-10 (the Newton tolerance)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, err_msg=name)


def test_single_path_runs_no_second_path(solved: Exercise, caplog) -> None:  # noqa: ANN001
    with caplog.at_level(logging.INFO):
        one = results(solved, richardson=False)
    assert not any("2K=" in m for m in caplog.messages)
    both = results(solved)
    # the levels are the same on any path; the sums along the path (the welfare
    # decomposition) carry the K path's step error, which Richardson removes
    level = np.abs(one.tables["qo"].to_numpy() - both.tables["qo"].to_numpy()).max()
    path_sum = np.abs(
        one.tables["EV_ALT"].to_numpy() - both.tables["EV_ALT"].to_numpy()
    )
    assert level < 1e-8 and path_sum.max() > 1.0


def test_tables_and_summary(solved: Exercise) -> None:
    r = results(solved, richardson=False)
    assert isinstance(r, Gtap6Results)
    qxs = r.tables["qxs"]
    assert list(qxs.index.names) == ["TRAD_COMM", "REG", "REG"]
    assert ("Food", "EU_28", "ROW") in qxs.index
    assert list(r.summary.index) == ["USA", "EU_28", "ROW"]
    assert {"EV", "qgdp"} <= set(r.summary.columns)


def test_fisher_cannot_take_richardson() -> None:
    ex = _exercise(steps=1, divisia="fisher")
    ex.run()
    with pytest.raises(ValueError, match="richardson=False"):
        results(ex)


def test_shock_checks_names_and_cells() -> None:
    d = load_gtap6(DATASET)
    cells: dict[str, dict[tuple[str, ...], float]] = {
        "tms": {("Food", "EU_28", "ROW"): -10.0}
    }
    assert shock(cells, d, "std") == levels_shock(cells)
    with pytest.raises(ValueError, match="tmz"):
        shock({"tmz": {("Food", "EU_28", "ROW"): -10.0}}, d, "std")
    with pytest.raises(ValueError, match=r"qo\(Food,USA\).*std"):
        shock({"qo": {("Food", "USA"): 1.0}}, d, "std")


def test_shock_accepts_what_the_template_accepts() -> None:
    """A one-index cell as a plain string, the ClosureConfig itself and any case
    in the variable name, as Gtap6 and levels_shock take them."""
    from equilibria.templates.gtap6.closure import Gtap6ClosureConfig

    d = load_gtap6(DATASET)
    pop: dict[str, dict[tuple[str, ...], float]] = {"pop": {("USA",): 1.0}}
    assert shock({"pop": {"USA": 1.0}}, d, "std") == levels_shock(pop)
    tms: dict[tuple[str, ...], float] = {("Food", "EU_28", "ROW"): -10.0}
    assert shock({"tms": tms}, d, Gtap6ClosureConfig.std()) == levels_shock(
        {"tms": tms}
    )
    assert shock({"TMS": tms}, d, "std") == levels_shock({"tms": tms})


def test_a_wrong_label_is_named_as_a_label() -> None:
    d = load_gtap6(DATASET)
    with pytest.raises(ValueError, match="'food'.*TRAD_COMM"):
        shock({"tms": {("food", "EU_28", "ROW"): -10.0}}, d, "std")
