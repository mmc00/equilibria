"""Two models side by side: which equations pair, and what is said of each pair (MAR-329)."""

import shutil
from dataclasses import replace
from typing import Any

import pytest

from equilibria.blocks.production import CESTree
from equilibria.equations import EquationError, compare, show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7, manage
from equilibria.equations.roles import Roles
from equilibria.equations.side_by_side import same_solution
from equilibria.equations.tree import Formula, Op, Ref, refs
from tests.equations.test_ces_tree import NAMES
from tests.equations.test_check_catches import wrong_formulas

GTAP = ["gtap7:production", "gtap7:eq_xfeq", "gtap7:eq_xaa_activity"]
SAME = "same equation, solved for another term"


@pytest.fixture(scope="module")
def view():
    return compare(GTAP, "manage:production")


def pairs(view):
    return {(p.left.name, p.right.name): p.differences for p in view.pairs}


def test_the_pairs(view):
    assert list(pairs(view)) == [
        ("eq_nd", "e_xfac"),
        ("eq_va", "e_xfac"),
        ("eq_xfeq", "e_xfac"),
        ("eq_xaa_activity", "e_xfac"),
        ("eq_pxeq", "e_pxfac"),
        ("eq_pndeq", "e_pxfac"),
        ("eq_pvaeq", "e_pxfac"),
        ("eq_pp_rai", "e_pp"),
    ]


def test_the_demands_differ_in_the_indices_and_in_what_is_a_parameter(view):
    """In GTAP v7 a shock moves lambdava, lambdaf and axp, which are variables."""
    kind = "λ is a parameter in GTAP v7{} and a variable in MANAGE"
    said = {
        "eq_nd": [kind.format(" (lambdand)")],
        "eq_va": [],
        "eq_xfeq": [],
        "eq_xaa_activity": [kind.format("")],
    }
    for equation, more in said.items():
        assert pairs(view)[equation, "e_xfac"] == [
            "index r only in GTAP v7",
            "sum over p only in MANAGE",
            *more,
        ]


def test_the_prices_are_the_same_equation(view):
    for equation in ("eq_pndeq", "eq_pvaeq"):
        assert pairs(view)[equation, "e_pxfac"][-1] == SAME
    assert "sum over c only in MANAGE" in pairs(view)["eq_pxeq", "e_pxfac"]
    assert "sum over" not in " ".join(pairs(view)["eq_pndeq", "e_pxfac"])


def test_the_price_with_tax_has_more_terms_in_manage(view):
    said = pairs(view)["eq_pp_rai", "e_pp"]
    assert "index i only in GTAP v7" in said
    assert "term tpsb only in MANAGE" in said
    assert "term tPhn only in MANAGE" in said
    emissions = "tEmi·emical·p_phiEmiXP·chiEmiXP·p_rhoEmiXP"
    assert f"term {emissions} only in MANAGE" in said
    assert SAME not in said


def test_the_equations_with_no_pair_say_where_the_partner_is(view):
    assert {a.equation.name: a.partner for a in view.only_left} == {
        "eq_x": "e_x, in the block make of MANAGE",
        "eq_po": "e_xp, in the block make of MANAGE",
        "eq_peq": "e_p, in the block make of MANAGE",
        "eq_xs": "e_xs, in the block make of MANAGE",
    }
    assert [a.equation.name for a in view.only_right] == [
        "e_pxfacInd", "e_xap", "e_pap", "e_lambdaxfac", "e_px", "e_xpNew", "e_yieldLnd",
    ]  # fmt: skip
    assert all(a.partner is None for a in view.only_right)


def test_a_partner_that_was_not_asked_for_is_named():
    one = compare("gtap7:eq_pp_rai", "manage:e_xfac")
    assert one.pairs == []
    assert one.only_left[0].partner == "manage:e_pp"
    assert one.only_right[0].partner == (
        "gtap7:eq_nd, gtap7:eq_va, gtap7:eq_xfeq, gtap7:eq_xaa_activity"
    )


def test_the_sides_can_be_swapped(view):
    other = compare("manage:production", GTAP)
    assert {(b, a) for a, b in pairs(other)} == set(pairs(view))
    assert pairs(other)["e_xfac", "eq_xaa_activity"] == [
        "sum over p only in MANAGE",
        "index r only in GTAP v7",
        "λ is a variable in MANAGE and a parameter in GTAP v7",
    ]


def test_an_equation_named_twice_is_one_row():
    twice = compare(["gtap7:eq_va", "gtap7:eq_va"], "manage:e_xfac")
    assert len(twice.pairs) == 1


def test_nothing_in_common_is_not_an_error():
    view = compare("gtap7:eq_xs", "manage:e_px")
    assert view.pairs == []
    assert "Only in GTAP v7" in str(view)


def test_a_wrong_side_lists_the_valid_ones():
    with pytest.raises(EquationError, match="manage:production"):
        compare("gtap7:production", "manage:prod")
    with pytest.raises(EquationError, match="symbols, code"):
        compare("gtap7:production", "manage:production", names="gams")
    with pytest.raises(EquationError, match="nothing to compare"):
        compare([], "manage:production")


def test_the_names_of_each_code():
    (pair,) = compare("gtap7:eq_va", "manage:e_xfac", names="code").pairs
    assert r"\mathit{ava\_param}" in pair.left.latex
    assert r"\mathit{p\_alphaXfac}" in pair.right.latex


@pytest.mark.parametrize("equation", ["eq_pxeq", "eq_pndeq", "eq_pvaeq", "eq_va"])
def test_a_wrong_formula_is_never_the_same_equation(equation):
    """A formula changed in one operation has another solution."""
    right = "e_xfac" if equation == "eq_va" else "e_pxfac"
    left, other = Roles.load("gtap7"), Roles.load("manage")
    good = gtap7.describe(equation)[equation]
    partner = manage.describe(right)[right]
    assert same_solution((left, equation, good), (other, right, partner))
    wrong = list(wrong_formulas(good, [], {}))
    assert len(wrong) > 3
    for formula in wrong:
        assert not same_solution((left, equation, formula), (other, right, partner))


def test_an_unlike_formula_is_said():
    left, right = Roles.load("gtap7"), Roles.load("manage")
    good = gtap7.describe("eq_va")["eq_va"]
    assert isinstance(good.lhs, Ref)
    fixed = Op("mul", (Ref("ava_param", good.lhs.index), Ref("xp", good.lhs.index)))
    assert not same_solution(
        (left, "eq_va", Formula(good.lhs, fixed)),
        (right, "e_xfac", manage.describe("e_xfac")["e_xfac"]),
    )


def test_two_trees_of_your_own():
    names: dict[str, Any] = {**NAMES, "quantity": "x", "price": "px"}
    one, two = CESTree(name="Mine", **NAMES), CESTree(name="Yours", **names)
    view = compare(one, two)
    assert list(pairs(view)) == [("e_q", "e_x"), ("e_p", "e_px"), ("e_pind", "e_pind")]
    assert all(d == ["no difference"] for d in pairs(view).values())
    assert "Mine" in view.title and "Yours" in view.title


def test_a_model_against_itself():
    view = compare("gtap7:production", "gtap7:production")
    alike = [p for p in view.pairs if p.left.name == p.right.name]
    assert len(alike) == 10
    assert all(p.differences == ["no difference"] for p in alike)


def test_it_writes_what_it_shows(view, tmp_path):
    text, page = str(view), view.to_html(tmp_path / "c.html").read_text("utf-8")
    source = view.to_latex(tmp_path / "c.tex").read_text("utf-8")
    for out in (text, page, source):
        assert SAME in out
        assert r"\alpha_{\text{va},\text{xp},r,a}" in out
        assert "make of MANAGE" in out
    assert text.count("the sum over p covers the nests above the input") == 1
    assert "share of an input" in text  # what each symbol is, and its names
    assert view._repr_html_().count("<h2>") == 1


def test_the_rows_do_not_change_with_replace(view):
    assert replace(view, pairs=[]).only_left == view.only_left


# --- found in the review ---


def tree(name: str, **changes: Any) -> CESTree:
    names: dict[str, Any] = {**NAMES, **changes}
    return CESTree(name=name, **names)


@pytest.mark.parametrize(
    "changes",
    [
        {"alpha": "share"},
        {"node_set": "node"},
        {"parent_set": "nest"},
        {"owner_set": "h"},
    ],
)
def test_other_code_names_are_not_another_functional_form(changes):
    view = compare(tree("Mine"), tree("Yours", **changes))
    assert len(view.pairs) == 3
    for pair in view.pairs:
        assert "another functional form" not in pair.differences
        if "owner_set" not in changes:
            assert pair.differences == ["no difference"]


def test_with_the_names_of_the_code_the_differences_use_them_too():
    view = compare(GTAP, "manage:production", names="code")
    assert pairs(view)["eq_nd", "e_xfac"] == [
        "index r only in GTAP v7",
        "sum over fpPar only in MANAGE",
        "lambdand is a parameter in GTAP v7 and lambdaxfac is a variable in MANAGE",
    ]
    said = " ".join(d for p in view.pairs for d in p.differences)
    assert not set("αλσ") & set(said)


@pytest.mark.parametrize("owner", ["c", "p"])
def test_a_set_of_the_user_never_shares_a_letter_with_the_nests(owner):
    # the price of NAMES is p too, and a name cannot be a set and a price
    view = compare(tree("Mine", owner_set=owner, price="cost"), tree("Yours"))
    for pair in view.pairs:
        assert f"_{{{owner},{owner}" not in pair.left.latex
        assert f",{owner},{owner}}}" not in pair.left.latex
        assert pair.differences == [f"index {owner} in Mine is a in Yours"]


def test_an_equation_with_no_pair_keeps_its_notes(view, tmp_path):
    note = "the sum covers the top nest"
    alone = {a.equation.name: a.equation for a in view.only_right}
    assert any(note in n for n in alone["e_px"].notes)
    page = view.to_html(tmp_path / "c.html").read_text("utf-8")
    for out in (str(view), page, view.to_latex(tmp_path / "c.tex").read_text("utf-8")):
        assert note in out


def test_a_share_written_as_a_complement_is_said(view):
    """GTAP v7 writes the second share of the top nest as 1 minus the first."""
    said = "same equation if the shares of a nest add up to 1, solved for another term"
    assert pairs(view)["eq_pxeq", "e_pxfac"][-1] == said
    assert pairs(view)["eq_pvaeq", "e_pxfac"][-1] == SAME


def test_two_trees_with_one_name_in_a_side_are_an_error():
    mine = tree("Mine")
    with pytest.raises(EquationError, match="two trees are named Mine"):
        compare([mine, tree("Mine", alpha="share")], "manage:production")
    assert len(compare([mine, mine], "manage:e_xfac").pairs) == 1


LABELS = {"r": "USA", "a": "aAGR", "i": "iAGR", "f": "cap"}


@pytest.mark.parametrize(
    "equation",
    ["eq_nd", "eq_va", "eq_xfeq", "eq_xaa_activity", "eq_pndeq", "eq_pvaeq", "eq_pxeq"],
)
def test_a_wrong_name_or_index_is_never_the_same_equation(equation):
    left, right = Roles.load("gtap7"), Roles.load("manage")
    partner = right.equations["e_xfac"].role == left.equations[equation].role
    other = "e_xfac" if partner else "e_pxfac"
    known = [
        f
        for what in ("production", "eq_xfeq", "eq_xaa_activity")
        for f in gtap7.describe(what).values()
    ]
    names = {r for f in known for r in refs(f.lhs) + refs(f.rhs)}
    good = gtap7.describe(equation)[equation]
    add_up = equation == "eq_pxeq"  # it writes a share as 1 minus the other
    same = []
    for wrong in wrong_formulas(good, sorted(names, key=str), LABELS):
        sides = (left, equation, wrong), (right, other, manage.describe(other)[other])
        if same_solution(*sides, add_up=add_up):
            same.append(to_latex(wrong))
    # with shares that add up to 1, and_param and nd_share are one number
    assert len(same) == (2 if add_up else 0), same
    assert all("and\\_param" in s for s in same)


def test_the_partner_is_about_the_same_input():
    view = compare("gtap7:eq_nd", "gtap7:eq_va")
    assert view.pairs == []
    assert view.only_left[0].partner == "gtap7:eq_nd"
    assert view.only_right[0].partner == "gtap7:eq_va"


@pytest.mark.parametrize("side", [None, 3, ["gtap7:production", 3]])
def test_a_side_of_another_type_says_what_it_can_be(side):
    with pytest.raises(
        EquationError, match="a block, an equation, a CESTree or a list"
    ):
        compare("gtap7:production", side)


def test_a_closure_of_another_type_says_what_it_can_be():
    with pytest.raises(EquationError, match="ClosureConfig"):
        show("gtap7:production", closure="mcp")


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="needs pdflatex")
def test_a_greek_letter_in_a_name_compiles(tmp_path):
    view = compare(tree("Mine σ·Ω", sigma="ε", quantity="Χ"), tree("Yours"))
    assert view.to_pdf(tmp_path / "c.pdf").stat().st_size > 1000


def test_a_name_that_is_also_an_english_word_stays_a_word_in_the_notes():
    view = compare(tree("Mine", alpha="share", shifter="shifter"), tree("Yours"))
    text = str(view)
    assert "those with a share in α" in text
    assert "the shifter λ of a nest enters only if it is the top nest" in text


def test_a_term_uses_the_symbol_of_its_part():
    view = compare(tree("Mine"), tree("Yours", shifter=None, top=None))
    assert "term λ only in Mine" in pairs(view)["e_q", "e_q"]
    code = compare(tree("Mine"), tree("Yours", shifter=None, top=None), names="code")
    assert "term lam only in Mine" in pairs(code)["e_q", "e_q"]


def test_the_shifter_of_the_nest_is_said():
    one, two = tree("Mine"), tree("Yours", top=None)
    assert pairs(compare(one, two))["e_q", "e_q"] == ["λ of the nest only in Mine"]
    assert pairs(compare(two, one))["e_q", "e_q"] == ["λ of the nest only in Mine"]
    code = compare(one, two, names="code")
    assert pairs(code)["e_q", "e_q"] == ["lam of the nest only in Mine"]


def test_the_other_forms_are_said_once(view, tmp_path):
    form = "e_xfac of MANAGE has another form with: elasticity equal to 0"
    page = view.to_html(tmp_path / "c.html").read_text("utf-8")
    for out in (str(view), page, view.to_latex(tmp_path / "c.tex").read_text("utf-8")):
        assert out.replace(r"\_", "_").count(form) == 1


def test_the_same_index_with_another_letter_is_one_difference():
    view = compare(tree("Mine"), tree("Yours", owner_set="h"))
    for pair in view.pairs:
        assert pair.differences == ["index a in Mine is h in Yours"]
