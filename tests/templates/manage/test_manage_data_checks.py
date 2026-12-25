"""A MANAGE base with wrong data does not load (MAR-330): one thing is broken per test."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from equilibria.babel.gdx.symbols import Parameter
from equilibria.babel.gdx.writer import write_gdx
from equilibria.sources import reference
from equilibria.templates.manage import data as data_module
from equilibria.templates.manage.data import ManageData, load_bau, load_manage
from equilibria.templates.manage.data_checks import check_manage
from equilibria.templates.manage.shocks import SHOCKS

HERE = Path("base.gdx")
Edit = Callable[[dict[tuple[str, ...], float]], None]


@pytest.fixture(scope="module")
def good() -> ManageData:
    return load_manage()


def broken(data: ManageData, part: str, name: str, edit: Edit) -> ManageData:
    table = dict(getattr(data, part))
    table[name] = dict(table[name])
    edit(table[name])
    return replace(data, **{part: table})


def times(key: tuple[str, ...], factor: float) -> Edit:
    def edit(cells: dict[tuple[str, ...], float]) -> None:
        cells[key] = cells[key] * factor

    return edit


def put(key: tuple[str, ...], value: float) -> Edit:
    return lambda cells: cells.__setitem__(key, value)


def message(data: ManageData) -> str:
    with pytest.raises(ValueError) as error:
        check_manage(data, HERE)
    return str(error.value)


def test_the_base_passes(good: ManageData) -> None:
    check_manage(good, HERE)


def test_the_bases_of_the_shock_runs_pass() -> None:
    folder = reference("gha_gtap9", "gams", form="mcp", task="baseline", year=2015,
                       mcp_solver="nlpec-ipopt").parents[1]  # fmt: skip
    runs = sorted((folder / "gha_gtap9_shocks").glob("*/GHA_BaU.gdx"))
    assert len(runs) == len(SHOCKS)
    for run in runs:
        load_bau(run)


def test_one_wrong_cell_of_the_sam_is_named(good: ManageData) -> None:
    text = message(broken(good, "params", "sam", times(("c-ofd", "h-hhold"), 1.01)))
    assert "c-ofd does not balance" in text
    assert "h-hhold does not balance" in text
    assert "one wrong cell explains both: c-ofd <- h-hhold is too large" in text


def test_a_negative_purchase_is_named(good: ManageData) -> None:
    text = message(broken(good, "params", "sam", times(("c-ofd", "h-hhold"), -1)))
    assert "c-ofd <- h-hhold is a household purchase and is negative" in text


def test_a_negative_tax_is_a_subsidy_and_passes(good: ManageData) -> None:
    assert any(v < 0 and k[0].startswith("t-") for k, v in good.params["sam"].items())


def test_a_cell_that_is_not_a_number_is_named(good: ManageData) -> None:
    text = message(
        broken(good, "params", "sam", put(("c-ofd", "h-hhold"), float("nan")))
    )
    assert "the cell c-ofd <- h-hhold is not a number" in text


def test_an_account_out_of_the_set_is_named(good: ManageData) -> None:
    text = message(broken(good, "params", "sam", put(("c-new", "h-hhold"), 1.0)))
    assert "c-new is in the SAM and not in the set of accounts" in text


def test_an_empty_sam_is_told(good: ManageData) -> None:
    assert "its SAM is empty" in message(broken(good, "params", "sam", dict.clear))


@pytest.mark.parametrize(
    ("name", "key", "said"),
    [
        ("xa", ("c-ofd", "h-hhold"), "purchases (xa, pa, tpaf) of c-ofd <- h-hhold"),
        ("pa", ("c-ofd",), "purchases (xa, pa, tpaf) of c-ofd <- "),
        ("facty", ("f-AEZ3",), "factor income (facty) of f-AEZ3"),
        ("pxfac_pretax", ("f-AEZ3", "a-pdr", ""), "of f-AEZ3 <- a-pdr"),
        ("xp", ("a-pdr",), "costs of an activity (xp, pp) of a-pdr"),
        ("xm", ("c-pdr",), "imports (xm, pwm, er) of c-pdr"),
        ("transfers", ("h-hhold", "g-govt"), "(transfers) of h-hhold <- g-govt"),
        ("yh", ("h-hhold",), "household income (yh) of h-hhold"),
        ("savh", ("h-hhold",), "household saving (savH) of h-hhold"),
        ("entry", ("e-ent",), "enterprise income (entrY) of e-ent"),
        ("debtnew", ("w-ww_world",), "new debt (debtNew) of w-ww_world"),
        ("debtpay", ("w-ww_world",), "interest received (debtPay) of w-ww_world"),
        ("gdpmp", (), "GDP (gdpmp): the 2014 level is 100,010 and the SAM has 100,000"),
    ],
)
def test_a_level_that_is_not_the_one_of_the_sam_is_named(
    good: ManageData, name: str, key: tuple[str, ...], said: str
) -> None:
    spelled = next(n for n in good.base if n.lower() == name)
    text = message(broken(good, "base", spelled, times(key, 1.0001)))
    assert said in text


def test_a_level_that_is_not_a_number_is_named(good: ManageData) -> None:
    text = message(broken(good, "base", "pa", put(("c-ofd",), float("inf"))))
    assert "the 2014 level of pa(c-ofd) is not a number" in text


def test_an_infinite_elasticity_passes_and_a_nan_does_not(good: ManageData) -> None:
    key = next(iter(good.params["p_sigmaS"]))
    assert good.params["p_sigmaS"][key] == float("inf")
    text = message(broken(good, "params", "p_sigmaS", put(key, float("nan"))))
    assert f"the parameter p_sigmaS({key[0]}) is not a number" in text


def test_a_gdx_of_another_model_names_what_it_lacks(tmp_path: Path) -> None:
    path = tmp_path / "GHA_BaU.gdx"
    write_gdx(
        path,
        [Parameter(name="sam", sym_type="parameter", dimensions=2, description="",
                   records=[(["a", "b"], 1.0)])],
    )  # fmt: skip
    with pytest.raises(ValueError, match=re.escape(str(path.resolve()))) as error:
        load_manage(tmp_path)
    assert "it has no set is" in str(error.value)
    assert "it has no parameter reScale" in str(error.value)
    assert "it has no variable xa" in str(error.value)
    assert "it has no parameter sam" not in str(error.value)


def test_loading_a_file_runs_the_checks(
    good: ManageData, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(data_module, "check_manage", lambda _, path: seen.append(path))
    assert good.path is not None
    load_bau(good.path)
    assert seen == [good.path]
