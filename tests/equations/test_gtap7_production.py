"""The production block of GTAP v7 prints the equations it solves (MAR-329).

The oracle is the block itself: its ``build_expression`` recorded with plain numbers. The
printed formula, evaluated from the names it shows, has to give the same residual in every
cell at levels away from the benchmark.
"""

import hashlib
import math

import pytest

from equilibria.equations import EquationError, show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7
from equilibria.equations.tree import Formula, Index, Ref
from equilibria.gtap import ClosureConfig, load

TEN = [
    "eq_nd", "eq_va", "eq_pxeq", "eq_pndeq", "eq_pvaeq",
    "eq_x", "eq_po", "eq_pp_rai", "eq_peq", "eq_xs",
]  # fmt: skip
BEFORE = "6f4263f0361e09381f392e39dfd57dcb76e27eace000ec43595d8a3ae20f16ef"
DEFAULT = ClosureConfig.gtap_default()
SUBSTITUTED = ClosureConfig.gtap_default(if_sub=True)


def latex_of(equation, case="ordinary", closure=None):
    return to_latex(gtap7.describe("production", case, closure)[equation])


def test_the_ten_equations_are_described():
    assert [e.name for e in show("gtap7:production").equations] == TEN


def test_value_added():
    assert latex_of("eq_va") == (
        r"\mathit{va}_{r,a} = \mathit{ava\_param}_{r,a}\, \mathit{xp}_{r,a}\, "
        r"\left(\frac{\mathit{px}_{r,a}}{\mathit{pva}_{r,a}}\right)"
        r"^{\mathit{sigmap}_{r,a}}\, "
        r"\left(\mathit{axp}_{r,a}\, \mathit{lambdava}_{r,a}\right)"
        r"^{\mathit{sigmap}_{r,a} - 1}"
    )


def test_total_supply_is_a_sum_over_activities():
    assert latex_of("eq_xs", "infinite") == (
        r"\mathit{xs}_{r,i} = \sum_{a} \mathit{x}_{r,a,i}"
    )


def test_the_unit_case_is_in_logs_with_named_weights():
    assert latex_of("eq_pndeq", "unit") == (
        r"\log\left(\mathit{pnd}_{r,a}\right) = \mathit{c}_{r,a} + "
        r"\sum_{i} \mathit{w}_{r,i,a}\, "
        r"\log\left(\frac{\mathit{pa}_{r,i,a}}{\mathit{lambdaio}_{r,i,a}}\right)"
    )


@pytest.mark.parametrize("closure", [DEFAULT, SUBSTITUTED], ids=["plain", "ifsub"])
@pytest.mark.parametrize("case", list(gtap7.CASES))
def test_formulas_equal_the_model_on_the_sample(case, closure):
    gaps = gtap7.check("production", gtap7.sample(case), closure)
    assert list(gaps) == TEN
    assert all(gap < 1e-9 for gap in gaps.values())


@pytest.mark.parametrize("dataset", ["nus333", "9x10"])
def test_formulas_equal_the_model_on_real_data(dataset):
    gaps = gtap7.check("production", load(dataset), DEFAULT)
    assert list(gaps) == TEN
    assert all(gap < 1e-9 for gap in gaps.values())


def test_a_wrong_index_is_caught():
    right = gtap7.describe("production", "infinite")["eq_xs"]
    r, i = Index("r", None, "r"), Index("i", None, "i")
    wrong = Formula(right.lhs, Ref("x", (r, Index("a", "aMFG"), i)))
    gaps = gtap7.check(
        "production",
        gtap7.sample("infinite"),
        DEFAULT,
        replace_formulas={"eq_xs": wrong},
    )
    assert gaps["eq_xs"] > 1e-3


def test_another_closure_gives_its_own_form():
    assert "pp" in latex_of("eq_peq", closure=DEFAULT)
    substituted = latex_of("eq_peq", closure=SUBSTITUTED)
    assert r"\mathit{prdtx\_rai}" in substituted
    assert r"pp\_rai" not in substituted
    peq = next(
        e
        for e in show("gtap7:production", closure=SUBSTITUTED).equations
        if e.name == "eq_peq"
    )
    assert peq.latex == substituted


def test_the_1_01_closure_has_no_unit_case():
    gams = ClosureConfig.gtap_default(unit_sigma="gams")
    pnd = next(
        e
        for e in show("gtap7:production", closure=gams).equations
        if e.name == "eq_pndeq"
    )
    assert gtap7.CASES["unit"] not in pnd.cases


def test_the_other_cases_are_only_those_with_another_form():
    by_name = {e.name: e for e in show("gtap7:production").equations}
    assert by_name["eq_pp_rai"].cases == {}
    assert set(by_name["eq_xs"].cases) == {
        gtap7.CASES["unit"],
        gtap7.CASES["infinite"],
    }


def test_the_report_equation_says_it_is_substituted():
    by_name = {
        e.name: e for e in show("gtap7:production", closure=SUBSTITUTED).equations
    }
    assert by_name["eq_pp_rai"].notes == ["substituted into the other equations"]


def test_the_sample_has_no_shared_label_and_every_activity_makes_every_good():
    p = gtap7.sample("ordinary")
    assert not set(p.sets.a) & set(p.sets.i)
    for r in p.sets.r:
        assert all(p.benchmark.makb[(r, a, i)] > 0 for a in p.sets.a for i in p.sets.i)
        assert all(p.benchmark.evfb[(r, f, a)] > 0 for f in p.sets.f for a in p.sets.a)
    before = load("nus333").benchmark.makb
    after = p.benchmark.makb
    for r in p.sets.r:
        for i in p.sets.i:
            old = sum(before.get((r, a, i), 0.0) for a in p.sets.i)
            new = sum(after[(r, a, i)] for a in p.sets.a)
            assert math.isclose(old, new, rel_tol=1e-5)


def test_the_parameters_of_the_user_are_not_changed():
    params = load("nus333")
    before = dict(params.elasticities.sigmap)
    gtap7.check("production", params, DEFAULT)
    assert type(params.elasticities.sigmap) is dict
    assert params.elasticities.sigmap == before


@pytest.mark.parametrize("what", ["gtap7:prod", "gtap8:production", "production"])
def test_an_unknown_block_or_model_lists_the_valid_ones(what):
    with pytest.raises(EquationError, match="gtap7:production"):
        show(what)


def test_the_weights_of_the_unit_case_are_explained():
    by_name = {e.name: e for e in show("gtap7:production", cases="all").equations}
    text = " ".join(by_name["eq_pndeq"].notes)
    assert "w is the share parameter over the sum of the share parameters" in text
    assert "c is the constant that makes the equation hold at the base prices" in text
    assert by_name["eq_nd"].notes == []


TWO = ["eq_xfeq", "eq_xaa_activity"]


def test_one_equation_is_the_one_of_its_block():
    block = {e.name: e for e in show("gtap7:production").equations}
    assert show("gtap7:eq_va").equations == [block["eq_va"]]


def test_the_view_of_the_block_did_not_change():
    """The text of step 1 (2610cce0): the new case and equations leave it as it was."""
    text = str(show("gtap7:production", cases="all"))
    assert hashlib.sha256(text.encode()).hexdigest() == BEFORE


@pytest.mark.parametrize("closure", [DEFAULT, SUBSTITUTED], ids=["plain", "ifsub"])
@pytest.mark.parametrize("case", list(gtap7.CASES))
@pytest.mark.parametrize("equation", TWO)
def test_the_demands_inside_the_nests_equal_the_model(equation, case, closure):
    gaps = gtap7.check(equation, gtap7.sample(case), closure)
    assert list(gaps) == [equation]
    assert gaps[equation] < 1e-9


@pytest.mark.parametrize("dataset", ["nus333", "9x10"])
@pytest.mark.parametrize("equation", TWO)
def test_the_demands_inside_the_nests_on_real_data(equation, dataset):
    assert gtap7.check(equation, load(dataset), DEFAULT)[equation] < 1e-9


def test_the_demand_for_an_input_has_a_form_with_no_substitution():
    (xaa,) = show("gtap7:eq_xaa_activity").equations
    assert gtap7.CASES["zero"] == "elasticity equal to 0"
    assert "elasticity equal to 0" in xaa.cases


def test_a_wrong_equation_lists_the_valid_ones():
    with pytest.raises(EquationError, match="gtap7:eq_xfeq"):
        show("gtap7:eq_nope")


def test_no_substitution_with_technology_shifters():
    params = gtap7.sample("shifters")
    cells = params.elasticities.sigmand
    params.elasticities.sigmand = dict.fromkeys(cells, 0.0)
    assert gtap7.check("eq_xaa_activity", params, DEFAULT)["eq_xaa_activity"] < 1e-9
