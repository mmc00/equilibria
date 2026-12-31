"""Every name of a described block has a part, and every part one symbol (MAR-329)."""

import pytest

from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7, manage
from equilibria.equations.roles import OWN, Roles, meanings
from equilibria.equations.tree import refs

SINGLE = ("eq_xfeq", "eq_xaa_activity")
COVERED = [(gtap7, w) for w in ("production", *SINGLE)] + [(manage, "production")]
OF = {gtap7: "gtap7", manage: "manage"}


def described(module, what):
    for case in module.CASES:
        yield from module.describe(what, case).items()


@pytest.mark.parametrize(("module", "what"), COVERED)
def test_every_name_and_equation_has_a_role(module, what):
    roles = Roles.load(OF[module])
    for name, formula in described(module, what):
        assert name in roles.equations
        used = {r.name for r in refs(formula.lhs) + refs(formula.rhs)}
        assert used - {"w", "w1", "w2", "c"} <= set(roles.names)


@pytest.mark.parametrize("module", [gtap7, manage])
def test_every_name_of_the_file_is_in_the_model(module):
    roles = Roles.load(OF[module])
    formulas = [x for m, w in COVERED if m is module for x in described(m, w)]
    used = {r.name for _, f in formulas for r in refs(f.lhs) + refs(f.rhs)}
    assert set(roles.names) <= used
    assert set(roles.equations) == {name for name, _ in formulas}


def test_two_roles_never_share_a_symbol():
    symbols = [symbol for symbol, _ in meanings().values()]
    assert len(set(symbols)) == len(symbols)
    for model in OF.values():
        used = {n.role for n in Roles.load(model).names.values()}
        assert used <= set(meanings()) | {OWN}


def test_a_nest_is_an_index_in_both_models():
    gtap = Roles.load("gtap7").symbolize("eq_va", gtap7.describe("eq_va")["eq_va"])
    assert to_latex(gtap) == (
        r"Q_{\text{va},r,a} = \alpha_{\text{va},\text{xp},r,a}\, Q_{\text{xp},r,a}\, "
        r"\left(\frac{P_{\text{xp},r,a}}{P_{\text{va},r,a}}\right)"
        r"^{\sigma_{\text{xp},r,a}}\, "
        r"\left(\lambda_{\text{xp},r,a}\, \lambda_{\text{va},r,a}\right)"
        r"^{\sigma_{\text{xp},r,a} - 1}"
    )
    xfac = manage.describe("e_xfac")["e_xfac"]
    assert to_latex(Roles.load("manage").symbolize("e_xfac", xfac)) == (
        r"Q_{c,a} = \sum_{p} \alpha_{c,p,a}\, Q_{p,a}\, "
        r"\left(\lambda_{c,a}\, \lambda_{p,a}\right)^{\sigma_{p,a} - 1}\, "
        r"\left(\frac{P_{p,a}}{P_{c,a}}\right)^{\sigma_{p,a}}"
    )
