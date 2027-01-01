"""The LaTeX of a formula, character by character (MAR-329)."""

from equilibria.equations.latex import code_symbol, to_latex
from equilibria.equations.tree import Bound, Const, Formula, Index, Op, Ref, Sum


def ref(name, *letters):
    return Ref(name, tuple(Index(x, None, x) for x in letters))


A, B, C = ref("a"), ref("b"), ref("c")


def rhs(tree):
    return to_latex(Formula(ref("y"), tree)).removeprefix(r"\mathit{y} = ")


def test_a_ces_demand():
    ratio = Op("div", (ref("px", "r", "a"), ref("pva", "r", "a")))
    share = Op("mul", (ref("ava_param", "r", "a"), ref("xp", "r", "a")))
    power = Op("pow", (ratio, ref("sigmap", "r", "a")))
    f = Formula(ref("va", "r", "a"), Op("mul", (share, power)))
    assert to_latex(f) == (
        r"\mathit{va}_{r,a} = \mathit{ava\_param}_{r,a}\, \mathit{xp}_{r,a}\, "
        r"\left(\frac{\mathit{px}_{r,a}}{\mathit{pva}_{r,a}}\right)"
        r"^{\mathit{sigmap}_{r,a}}"
    )


def test_a_sum():
    f = Formula(ref("xs", "r", "i"), Sum((Bound("a", "a"),), ref("x", "r", "a", "i")))
    assert to_latex(f) == r"\mathit{xs}_{r,i} = \sum_{a} \mathit{x}_{r,a,i}"


def test_a_label_is_text_and_escaped():
    assert rhs(Ref("x", (Index("i", "R_D&M"),))) == r"\mathit{x}_{\text{R\_D\&M}}"


def test_a_sum_in_a_product_has_parentheses():
    total = Sum((Bound("a", "a"),), ref("x", "a"))
    assert rhs(Op("mul", (A, total))) == (
        r"\mathit{a}\, \left(\sum_{a} \mathit{x}_{a}\right)"
    )


def test_a_sum_before_another_term_has_parentheses():
    total = Sum((Bound("a", "a"),), ref("x", "a"))
    shown = r"\sum_{a} \mathit{x}_{a}"
    assert rhs(Op("add", (total, B))) == rf"\left({shown}\right) + \mathit{{b}}"
    assert rhs(Op("add", (B, total))) == rf"\mathit{{b}} + {shown}"
    assert rhs(Op("sub", (Op("add", (B, total)), C))) == (
        rf"\left(\mathit{{b}} + {shown}\right) - \mathit{{c}}"
    )


def test_a_minus_b_plus_c_keeps_its_value():
    assert rhs(Op("sub", (A, Op("add", (B, C))))) == (
        r"\mathit{a} - \left(\mathit{b} + \mathit{c}\right)"
    )


def test_powers_and_signs():
    assert rhs(Op("pow", (A, Op("sub", (Const(1.0), B))))) == (
        r"{\mathit{a}}^{1 - \mathit{b}}"
    )
    assert rhs(Op("pow", (Op("neg", (A,)), Const(2.0)))) == (
        r"\left(-\mathit{a}\right)^{2}"
    )
    assert rhs(Op("mul", (A, Op("neg", (B,))))) == (
        r"\mathit{a}\, \left(-\mathit{b}\right)"
    )
    assert rhs(Op("mul", (A, Const(-2.0)))) == r"\mathit{a}\, \left(-2\right)"


def test_functions_and_numbers():
    assert rhs(Op("log", (A,))) == r"\log\left(\mathit{a}\right)"
    assert rhs(Op("sqrt", (A,))) == r"\sqrt{\mathit{a}}"
    assert rhs(Op("abs", (A,))) == r"\left|\mathit{a}\right|"
    assert rhs(Const(1e-12)) == r"10^{-12}"
    assert rhs(Const(2.5e-7)) == r"2.5 \times 10^{-7}"
    assert rhs(Const(0.25)) == "0.25"


def test_a_name_with_symbols_is_escaped():
    assert code_symbol("and_param") == r"\mathit{and\_param}"


def test_a_product_and_an_index_with_a_long_name():
    price = Ref("p", (Index("fpNest", None, "fpNest"),))
    tree = Sum((Bound("fpNest", "fpNest", "alpha"),), price, product=True)
    assert to_latex(Formula(Ref("P", ()), tree)) == (
        r"\mathit{P} = \prod_{\mathit{fpNest}} \mathit{p}_{\mathit{fpNest}}"
    )
