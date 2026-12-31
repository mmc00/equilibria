"""``equilibria.gtap.welfare_decomposition`` against GEMPACK's ``decomp.har``.

GEMPACK adds the contributions up along the path of the shock (Gragg 8-16-32); here the
shock is solved in four steps. The bound is on each cell's gap over the region's income:
measured on 2026-12-30 over the 34 recorded runs of ``nus333`` the door can run and the
+10 % tariff run of five sizes, the worst is 2.8e-5 (TBL65B, investment-saving), which
comes from the EV itself. On the sizes it is 4.2e-6 with GEMPACK's default closure and
4.4e-6 with its fixed investment shares (RORDELTA = 0, ``capShrFix``)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pandas as pd
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.gtap import (
    GTAP,
    ClosureConfig,
    Exercise,
    WelfareDecomposition,
    WelfarePath,
    gtap_static,
    load,
    shock,
    welfare_decomposition,
)
from equilibria.gtap._replicate import SHOCK_STEPS, recorded_exercise
from equilibria.sources import dataset_dir
from equilibria.templates.gtap.cmf import run_dir
from equilibria.templates.gtap.welfare_decomp import COLUMNS

INCOME = 4e-5  # of the region's income, every cell

# One run per contribution: tariff, output tax, capital, labour, technology of each type.
IN_CI = ("tbl46a", "tbl67", "tbl55", "tbl45a", "tbl78", "tbl79", "tbl93", "me7b")
REST = (
    "closures", "me3a", "me3b", "me3c", "me5", "me8", "tbl45b", "tbl45c", "tbl46b",
    "tbl46c", "tbl53", "tbl54a", "tbl54b", "tbl62a", "tbl62b", "tbl62c", "tbl63a",
    "tbl63b", "tbl64", "tbl65a", "tbl65b", "tbl66", "tbl75a", "tbl75b", "tbl77",
    "tbl813",
)  # fmt: skip
CLOSURES = (("capFlex", "capflex"), ("capShrFix", "capfix"))  # ours, the record's name
SIZES = ("gtap7_3x3", "gtap7_3x4", "gtap7_5x5", "gtap7_10x7", "gtap7_15x10")


def _tables(d: WelfareDecomposition) -> Iterator[tuple[str, pd.DataFrame]]:
    """Our tables under GEMPACK's header and column names."""
    yield "A", d.summary[list(COLUMNS)].rename(columns=COLUMNS)
    yield "A2", d.taxes
    yield "C1", d.technology


def _gempack(path: Any, header: str) -> pd.DataFrame:
    h = read_har(str(path))[header]
    rows, columns = ([str(x).strip() for x in s] for s in h.set_elements)
    return pd.DataFrame(h.array * 1e-6, index=rows, columns=columns)


def _worst(ex: Exercise, d: WelfareDecomposition, har: Any) -> tuple[float, str]:
    assert ex.model is not None
    income = pd.Series(
        {r: ex.model.value("regy", (r,), "check") for r in d.summary.index}
    )
    worst = (0.0, "")
    for header, ours in _tables(d):
        theirs = _gempack(har, header).loc[ours.index, ours.columns]
        gap = (ours - theirs).abs().div(income, axis=0).stack()
        worst = max(worst, (float(gap.max()), f"{header} {gap.idxmax()}"))
    return worst


def _recorded(exp: str, backend: Any) -> tuple[Exercise, WelfarePath]:
    path = WelfarePath()
    ex = recorded_exercise("nus333", exp, backend=backend, camera=path)
    ex.run()
    return ex, path


@pytest.mark.integration
@pytest.mark.parametrize(
    "exp", [*IN_CI, *(pytest.param(e, marks=pytest.mark.slow) for e in REST)]
)
def test_matches_gempack(exp: str) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("mumps")
    ex, path = _recorded(exp, "family")
    d = welfare_decomposition(ex, path)
    gap, where = _worst(ex, d, run_dir("nus333", exp) / "decomp.har")
    assert gap < INCOME, where


def _uniform_tariff(dataset: str, savf: Any, record: str, backend: Any) -> None:
    """The +10 % tariff on every route, against the recorded run of that closure."""
    p, path = load(dataset), WelfarePath()
    closure = ClosureConfig.gtap_default(savf_flag=savf)
    tariffs = {(i, r): 10.0 for i in p.sets.i for r in p.sets.r}
    ex = Exercise(
        GTAP(p, closure, residual_region=list(p.sets.r)[-1], backend=backend),
        gtap_static("gtap", solve_check=True, shock_steps=SHOCK_STEPS),
        shock=shock({"tm": tariffs}, p, closure),
        camera=path,
    )
    ex.run()
    d = welfare_decomposition(ex, path)
    har = dataset_dir(dataset) / f"gempack_tm10_s8-16-32_{record}" / "decomp.har"
    gap, where = _worst(ex, d, har)
    assert gap < INCOME, where


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(("savf", "record"), CLOSURES)
@pytest.mark.parametrize("dataset", SIZES)
def test_matches_gempack_on_larger_bases(dataset: str, savf: str, record: str) -> None:
    pytest.importorskip("jax")
    pytest.importorskip("mumps")
    _uniform_tariff(dataset, savf, record, "family")


@pytest.mark.integration
def test_fixed_shares_match_gempack_on_pyomo() -> None:
    _uniform_tariff("gtap7_3x3", "capShrFix", "capfix", "pyomo")


@pytest.fixture(scope="module")
def tariff() -> tuple[Exercise, WelfarePath]:
    """TBL46C on Pyomo: a tariff with a large allocative effect."""
    return _recorded("tbl46c", "pyomo")


@pytest.mark.integration
def test_on_pyomo(tariff: tuple[Exercise, WelfarePath]) -> None:
    ex, path = tariff
    d = welfare_decomposition(ex, path)
    assert d.steps == 4
    gap, where = _worst(ex, d, run_dir("nus333", "tbl46c") / "decomp.har")
    assert gap < INCOME, where


@pytest.mark.integration
def test_steps_shrink_the_residual(tariff: tuple[Exercise, WelfarePath]) -> None:
    ex, path = tariff
    two_ends = welfare_decomposition(ex)
    steps = welfare_decomposition(ex, path)
    assert two_ends.steps == 1
    assert steps.summary["EV"].equals(two_ends.summary["EV"])
    ratio = (
        two_ends.summary["residual"].abs().max() / steps.summary["residual"].abs().max()
    )
    assert ratio == pytest.approx(16, rel=0.25)  # the error is O(1/N²)


@pytest.mark.integration
def test_the_path_does_not_change_the_solution(
    tariff: tuple[Exercise, WelfarePath],
) -> None:
    plain = recorded_exercise("nus333", "tbl46c")
    plain.run()
    watched = tariff[0].model
    assert watched is not None and plain.model is not None
    for var in ("regy", "xw", "pd", "u"):
        seen = watched.values(var, "shock")
        for idx, x in plain.model.values(var, "shock").items():
            assert seen[idx] == pytest.approx(x, rel=1e-9), (var, idx)


@pytest.mark.integration
def test_to_har_is_read_back(
    tariff: tuple[Exercise, WelfarePath], tmp_path: Any
) -> None:
    d = welfare_decomposition(*tariff)
    d.to_har(tmp_path / "decomp.har")
    for header, ours in _tables(d):
        theirs = _gempack(tmp_path / "decomp.har", header)
        pd.testing.assert_frame_equal(
            ours, theirs, check_names=False, check_dtype=False, rtol=1e-6, atol=1e-12
        )


@pytest.mark.integration
def test_refuses_a_path_of_another_run(tariff: tuple[Exercise, WelfarePath]) -> None:
    with pytest.raises(ValueError, match="did not watch"):
        welfare_decomposition(tariff[0], WelfarePath())


def test_refuses_an_exercise_not_run() -> None:
    with pytest.raises(RuntimeError, match="run the exercise first"):
        welfare_decomposition(recorded_exercise("nus333", "tbl46c"))
