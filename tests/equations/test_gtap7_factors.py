"""Supply, factors and closure of GTAP v7 print the equations they solve (MAR-329)."""

import pytest

from equilibria.equations import EquationError, show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7
from equilibria.equations.tree import Const, Formula, Op, Ref
from equilibria.gtap import ClosureConfig, load

BLOCKS = {
    "supply": ["eq_xds", "eq_xet", "eq_xseq"],
    "factors": [
        "eq_xft", "eq_xfeq", "eq_xfteq", "eq_pfeq",
        "eq_pfteq", "eq_pfaeq", "eq_pfyeq", "eq_kstock",
    ],
    "closure": [
        "eq_mfr_bs", "eq_mfr_sb", "eq_mfr_ss", "eq_pfact",
        "eq_mfw_bs", "eq_mfw_sb", "eq_mfw_ss", "eq_pwfact", "eq_pnum", "eq_walras",
    ],
}  # fmt: skip
CLOSURES = [ClosureConfig.gtap_default(if_sub=sub) for sub in (False, True)]


def latex_of(block, equation, case="ordinary", closure=None):
    return to_latex(gtap7.describe(block, case, closure)[equation])


@pytest.mark.parametrize("block", BLOCKS)
def test_the_equations_of_each_block(block):
    assert [e.name for e in show(f"gtap7:{block}").equations] == BLOCKS[block]


@pytest.mark.parametrize("closure", CLOSURES, ids=["plain", "ifsub"])
@pytest.mark.parametrize("case", list(gtap7.CASES))
@pytest.mark.parametrize("block", BLOCKS)
def test_formulas_equal_the_model_on_the_sample(block, case, closure):
    what, equations = block, BLOCKS[block]
    if (block, case) == ("factors", "specific"):  # its supply has no equation
        what, equations = "eq_pfeq", ["eq_pfeq"]
    gaps = gtap7.check(what, gtap7.sample(case), closure)
    assert list(gaps) == equations
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


@pytest.mark.parametrize("closure", CLOSURES, ids=["plain", "ifsub"])
@pytest.mark.parametrize("dataset", ["nus333", "9x10"])
@pytest.mark.parametrize("block", BLOCKS)
def test_formulas_equal_the_model_on_real_data(block, dataset, closure):
    gaps = gtap7.check(block, load(dataset), closure)
    assert list(gaps) == BLOCKS[block]
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


def test_the_transformation_between_markets():
    assert latex_of("supply", "eq_xds") == (r"\mathit{pd}_{r,i} = \mathit{ps}_{r,i}")
    assert latex_of("supply", "eq_xds", "transformed") == (
        r"\mathit{xds}_{r,i} = \mathit{gd\_share}_{r,i}\, \mathit{xs}_{r,i}\, "
        r"\left(\frac{\mathit{pd}_{r,i}}{\mathit{ps}_{r,i}}\right)"
        r"^{\mathit{omegax}_{r,i}}"
    )


def test_the_three_kinds_of_factor():
    assert latex_of("factors", "eq_pfeq") == (
        r"\mathit{pfy}_{r,f,a} = \mathit{pft}_{r,f}"
    )
    assert r"\mathit{etrae}_{r,f}" in latex_of("factors", "eq_pfeq", "sluggish")
    assert r"^{\mathit{etaff}_{r,f,a}}" in latex_of("factors", "eq_pfeq", "specific")


def test_an_elasticity_of_0_keeps_its_name():
    assert latex_of("factors", "eq_xfteq").endswith(r"^{\mathit{etaf}_{r,f}}")


def test_the_capital_stock_is_a_sum_over_the_capital_factors():
    assert latex_of("factors", "eq_kstock") == (
        r"\frac{\sum_{\mathit{cap}} \mathit{aft0}_{r,\mathit{cap}}}{\mathit{vkb}_{r}}"
        r"\, \mathit{kstock}_{r} = \sum_{\mathit{cap}} \mathit{xft}_{r,\mathit{cap}}"
    )
    (shown,) = show("gtap7:eq_kstock").equations
    assert any("cap is a capital factor" in n for n in shown.notes)


def test_walras_is_written_for_the_residual_region():
    text = latex_of("closure", "eq_walras")
    assert r"\mathit{yi}_{\mathit{res}}" in text
    assert "ROW" not in text
    (shown,) = show("gtap7:eq_walras").equations
    assert any("res is the residual region" in n for n in shown.notes)


def test_a_market_with_no_flow_says_so():
    notes = {e.name: e.notes for e in show("gtap7:supply").equations}
    said = "the quantity is 0 where the data has no flow"
    assert said in notes["eq_xds"]
    assert said in notes["eq_xet"]
    assert said not in notes["eq_xseq"]


def test_the_data_with_no_exports_of_a_good():
    params = gtap7.sample()
    cell = (params.sets.r[0], params.sets.i[0])
    params.shares.p_ge[cell] = 0.0
    assert gtap7.check("supply", params)["eq_xet"] < 1e-9


def test_a_small_number_is_explained():
    (shown,) = show("gtap7:eq_xfteq").equations
    assert any("keeps a division from being by 0" in n for n in shown.notes)
    (plain,) = show("gtap7:eq_pfyeq").equations
    assert plain.notes == []


def test_the_substituted_tax_is_the_one_of_the_data():
    (shown,) = show("gtap7:eq_pfeq", closure=CLOSURES[1]).equations
    assert r"\mathit{kappaf\_activity}_{r,f,a}" in shown.latex
    assert any("kappaf_activity is the rate in the data" in n for n in shown.notes)


def test_a_number_with_no_name_is_an_error():
    lost = Formula(Ref("a", ()), Op("mul", (Const(0.37), Ref("b", ()))))
    with pytest.raises(EquationError, match=r"eq_x: 0\.37 has no name"):
        gtap7._no_lost_names("eq_x", lost)
    power = Formula(Ref("a", ()), Op("pow", (Ref("b", ()), Const(0.0))))
    with pytest.raises(EquationError, match="eq_x: an exponent of 0 has no name"):
        gtap7._no_lost_names("eq_x", power)
