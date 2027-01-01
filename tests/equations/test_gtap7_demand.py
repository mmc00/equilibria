"""Demand, utility, saving and investment of GTAP v7 print what they solve (MAR-329)."""

import pytest

from equilibria.equations import EquationError, show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7
from equilibria.gtap import ClosureConfig, load
from tests.equations.test_check_catches import wrong_formulas

EQUATIONS = [
    "eq_xc", "eq_xg", "eq_xi", "eq_xiagg", "eq_zcons", "eq_xcshr", "eq_phip", "eq_phi",
    "eq_pcons", "eq_pi", "eq_uh", "eq_pg", "eq_xg_agg", "eq_ug", "eq_psave", "eq_us",
    "eq_u", "eq_chisave", "eq_pigbl", "eq_xigbl", "eq_savf", "eq_chif", "eq_capAcct",
    "eq_kapEnd", "eq_arent", "eq_rorc", "eq_rore", "eq_rorg",
]  # fmt: skip
SAVING = ["capFlex", "capFix", "capShrFix", "capSFix", "capFixDp"]


def closure_of(saving, **options):
    return ClosureConfig.gtap_default(savf_flag=saving, **options)


def equations_of(saving):
    """Where the returns are equal, the world return has no equation of its own."""
    return EQUATIONS[:-1] if saving == "capFlex" else EQUATIONS


def latex_of(equation, case="ordinary", saving="capFlex"):
    return to_latex(gtap7.describe("demand", case, closure_of(saving))[equation])


@pytest.mark.parametrize("saving", SAVING)
def test_the_equations_of_the_block(saving):
    shown = show("gtap7:demand", closure=closure_of(saving)).equations
    assert [e.name for e in shown] == equations_of(saving)
    assert all(e.description and e.original for e in shown)


@pytest.mark.parametrize("saving", SAVING)
@pytest.mark.parametrize("case", ["ordinary", "unit", "cobb_douglas"])
def test_formulas_equal_the_model_on_the_sample(case, saving):
    gaps = gtap7.check("demand", gtap7.sample(case), closure_of(saving))
    assert list(gaps) == equations_of(saving)
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


@pytest.mark.parametrize(
    "closure",
    [*map(closure_of, SAVING), closure_of("capFlex", unit_sigma="gams")],
    ids=[*SAVING, "gams"],
)
@pytest.mark.parametrize("dataset", ["nus333", "9x10"])
def test_formulas_equal_the_model_on_real_data(dataset, closure):
    gaps = gtap7.check("demand", load(dataset), closure)
    assert list(gaps) == equations_of(closure.savf_flag)
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


@pytest.mark.parametrize(
    ("saving", "equation"),
    [
        ("capFix", "eq_savf"),
        ("capFix", "eq_rorg"),
        ("capShrFix", "eq_savf"),
        ("capSFix", "eq_savf"),
        ("capSFix", "eq_chif"),
        ("capFixDp", "eq_savf"),
        ("capFixDp", "eq_u"),
    ],
)
def test_every_wrong_formula_of_a_closure_is_caught(saving, equation):
    closure, params = closure_of(saving), gtap7.sample("shifters")
    form = gtap7.describe(equation, "shifters", closure)[equation]
    names = {
        r
        for f in gtap7.describe("demand", "shifters", closure).values()
        for side in (f.lhs, f.rhs)
        for r in gtap7.refs(side)
    }
    labels = {"r": params.sets.r[-1], "i": params.sets.i[0]}
    wrong = list(wrong_formulas(form, sorted(names, key=str), labels))
    assert len(wrong) > 5
    missed = [
        to_latex(w)
        for w in wrong
        if gtap7.check(equation, params, closure, {equation: w})[equation] < 1e-6
    ]
    assert missed == []


def test_the_elasticity_of_investment_keeps_its_name():
    assert latex_of("eq_xi").endswith(r"^{\mathit{esubi}_{r}}")
    assert r"^{1 - \mathit{esubi}_{r}}" in latex_of("eq_pi")
    assert latex_of("eq_pi", "unit").startswith(r"\log\left(\mathit{pi}_{r}\right)")


def test_cobb_douglas_private_demand():
    assert latex_of("eq_zcons", "cobb_douglas") == (
        r"\mathit{zcons}_{r,i} = \mathit{alphaa\_hhd}_{r,i}"
    )
    assert latex_of("eq_uh", "cobb_douglas") == (
        r"\mathit{uh}_{r} = \mathit{auh}_{r}\, \left(\prod_{i} "
        r"{\mathit{xaa}_{r,i,\text{hhd}}}^{\mathit{alphaa\_hhd}_{r,i}}\right)"
    )


def test_each_closure_of_the_capital_account():
    assert latex_of("eq_savf") == (
        r"\mathit{risk}_{r}\, \mathit{rore}_{r} = \mathit{rorg}"
    )
    assert latex_of("eq_savf", saving="capFix") == (
        r"\mathit{savf}_{r} = \mathit{pigbl}\, \mathit{savf\_bar}_{r}"
    )
    assert latex_of("eq_savf", saving="capShrFix").endswith(
        r"= \mathit{chiInv}_{r}\, \mathit{xigbl}"
    )
    assert latex_of("eq_chif", saving="capSFix") == (
        r"\mathit{chif}_{r} = \mathit{chif0}_{r}"
    )


def test_the_region_left_out_is_said():
    said = "the residual region has no such equation: eq_capAcct closes its account"
    for saving in SAVING:
        (shown,) = show("gtap7:eq_savf", closure=closure_of(saving)).equations
        assert (said in shown.notes) == (saving in ("capFix", "capShrFix", "capSFix"))


def test_the_saving_share_in_utility_is_said():
    for saving in ("capFlex", "capFixDp"):
        (shown,) = show("gtap7:eq_u", closure=closure_of(saving)).equations
        said = any("betas is its value at the start" in n for n in shown.notes)
        assert said == (saving == "capFixDp")


def test_the_price_of_saving_after_the_base_is_said():
    (shown,) = show("gtap7:eq_chisave").equations
    assert any("after the base" in n and "Tornqvist" in n for n in shown.notes)


def test_an_equation_the_closure_does_not_have():
    with pytest.raises(EquationError, match="eq_rorg: the closure does not have it"):
        show("gtap7:eq_rorg")
    with pytest.raises(EquationError, match="eq_rorg: the closure does not have it"):
        gtap7.check("eq_rorg", gtap7.sample())


def test_an_elasticity_of_1_in_the_1_01_closure_is_said():
    gams = closure_of("capFlex", unit_sigma="gams")
    notes = {e.name: e.notes for e in show("gtap7:demand", closure=gams).equations}
    for name in ("eq_xg", "eq_xi", "eq_pg", "eq_pi"):
        assert "an elasticity equal to 1 is solved as 1.01" in notes[name]


def test_gams_writes_the_agent_of_each_demand():
    shown = {e.name: e for e in show("gtap7:demand", names="gams").equations}
    assert shown["eq_xg"].latex.startswith(
        r"\mathit{xa}_{r,i,\text{gov}} = \mathit{alphaa}_{r,i,\text{gov}}\, "
        r"\mathit{xg}_{r}"
    )
    assert shown["eq_xcshr"].latex.startswith(r"\mathit{xcshr}_{r,i,\text{hhd}}")


def test_gempack_has_one_price_name_for_each_agent():
    shown = {e.name: e.latex for e in show("gtap7:demand", names="gempack").equations}
    assert shown["eq_xc"] == (
        r"\mathit{PPA}_{r,i}\, \mathit{QPA}_{r,i} = "
        r"\mathit{CONSHR}_{r,i}\, \mathit{YP}_{r}"
    )
    assert r"\mathit{PGA}_{r,i}" in shown["eq_xg"]
    assert r"\mathit{PIA}_{r,i}" in shown["eq_xi"]
