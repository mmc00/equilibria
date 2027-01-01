"""The production of MANAGE prints the equations it solves (MAR-329)."""

import itertools
import re

import pytest

from equilibria.equations import EquationError, show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import ces_tree, manage
from equilibria.equations.tree import refs
from equilibria.manage import load
from equilibria.sources import dataset_dir
from equilibria.templates.manage.blocks import PRODUCTION_FAMILIES
from equilibria.templates.manage.blocks.production import production_tree
from tests.equations.test_check_catches import wrong_formulas

INC = dataset_dir("gha_gtap9").parent / "gams/inc/model.inc"
LABELS = {"fpNest": "i1", "fpPar": "p1", "a": "o1", "i": "i1", "em": "e1"}


def by_name(**options):
    return {e.name: e for e in show("manage:production", **options).equations}


def test_the_ten_equations_in_the_order_of_the_block():
    assert tuple(by_name()) == PRODUCTION_FAMILIES


def test_one_equation():
    assert show("manage:e_px").equations == [by_name()["e_px"]]


@pytest.mark.parametrize("dataset", ["gha_gtap9", "cri_gtap9"])
def test_formulas_equal_the_model_on_real_data(dataset):
    gaps = manage.check("production", load(dataset))
    assert tuple(gaps) == PRODUCTION_FAMILIES
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


def test_formulas_equal_the_block_on_the_sample():
    gaps = manage.check("production", manage.sample())
    assert tuple(gaps) == PRODUCTION_FAMILIES
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


def test_the_unit_cost_adds_the_top_nests():
    assert by_name()["e_px"].latex == (
        r"\mathit{px}_{a}\, \mathit{xp}_{a} = \sum_{\mathit{fpNest}} "
        r"\mathit{xfac}_{\mathit{fpNest},a}\, \mathit{pxfac}_{\mathit{fpNest},a}"
    )


def test_every_wrong_formula_is_caught():
    model, forms = manage.sample(), manage.describe("production")
    names = sorted(
        {r for f in forms.values() for r in refs(f.lhs) + refs(f.rhs)}, key=str
    )
    wrong = [
        [(eq, w) for w in wrong_formulas(f, names, LABELS)]
        for eq, f in forms.items()
        if eq not in ("e_xfac", "e_pxfac", "e_pxfacInd")  # test_ces_tree
    ]
    tried, missed = 0, []
    for row in itertools.zip_longest(*wrong):
        one = dict(x for x in row if x)
        gaps = manage.check("production", model, replace_formulas=one)
        tried += len(one)
        missed += [to_latex(one[eq]) for eq in one if gaps[eq] < 1e-6]
    assert tried > 80
    assert missed == []


def test_the_notes_say_when_each_factor_enters():
    notes = " ".join(by_name()["e_lambdaxfac"].notes)
    for name in (
        "chixFacL",
        "chixFacK",
        "chixFacKL",
        "chixFacFP",
        "chixFacNRG",
        "aagr",
    ):
        assert name in notes
    assert "top nest" in " ".join(by_name()["e_xfac"].notes)
    assert "p_alphaXfac" in " ".join(by_name()["e_pxfac"].notes)


def test_the_cases_of_the_tree():
    price = by_name()["e_pxfac"].cases
    assert "elasticity equal to 0" in price
    assert "elasticity equal to 1" in price
    assert "an additive nest" in price


def test_the_names_of_the_code_are_those_of_gams():
    code, gams = by_name(), by_name(names="gams")
    assert {n: e.latex for n, e in code.items()} == {
        n: e.latex for n, e in gams.items()
    }
    text = INC.read_text(encoding="latin-1").lower()
    used = {
        r.name
        for case in manage.CASES
        for f in manage.describe("production", case).values()
        for r in refs(f.lhs) + refs(f.rhs)
    }
    ours = {n for n in used if not re.search(rf"\b{n.lower()}\b", text)}
    assert ours == {"xfac_t0", "xp_t0"}
    assert gams["e_xpNew"].untranslated == ["xfac_t0", "xp_t0"]
    assert all(e.description and e.original == f"GAMS {n}" for n, e in code.items())


def test_there_is_no_gempack_original():
    with pytest.raises(EquationError, match="MANAGE has no GEMPACK"):
        show("manage:production", names="gempack")


def test_a_closure_is_not_for_this_model():
    with pytest.raises(EquationError, match="closure"):
        show("manage:production", closure=object())


def test_the_sample_needs_the_variables_the_model_declares():
    model = manage.composed(load("gha_gtap9"))
    variables = model.variable_manager
    for name, domains in manage.USED.items():
        assert tuple(variables.get(name).domains) == domains, name


def test_old_and_new_capital_is_not_printed_yet():
    with pytest.raises(EquationError, match="one capital"):
        manage.check("production", load("gha_gtap9_vintages"))


def test_a_tree_whose_shares_move_is_not_printed_yet():
    with pytest.raises(EquationError, match="shares move"):
        ces_tree.describe(production_tree(vintages=True), "ordinary")
