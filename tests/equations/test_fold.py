"""From the terms of one cell to the formula of every cell (MAR-329)."""

import pytest

from equilibria.equations.fold import generalize
from equilibria.equations.tree import (
    Bound,
    Const,
    EquationError,
    Formula,
    Index,
    Op,
    Ref,
    Sum,
)

SETS = {
    "r": ["USA", "ROW"],
    "a": ["a1", "a2", "a3"],
    "i": ["i1", "i2"],
    "aa": ["a1", "a2", "a3", "hhd", "gov"],
}


def ref(name, **labels):
    return Ref(name, tuple(Index(s, e) for s, e in labels.items()))


def gen(name, *letters, sets=None):
    sets = sets or letters
    return Ref(
        name, tuple(Index(s, None, x) for s, x in zip(sets, letters, strict=True))
    )


def add(*terms):
    tree = terms[0]
    for t in terms[1:]:
        tree = Op("add", (tree, t))
    return tree


def test_terms_that_differ_in_one_index_are_a_sum():
    rhs = add(*(ref("x", r="USA", a=a, i="i1") for a in SETS["a"]))
    got = generalize(
        Formula(ref("xs", r="USA", i="i1"), rhs), {"r": "USA", "i": "i1"}, SETS
    )
    assert got == Formula(
        gen("xs", "r", "i"), Sum((Bound("a", "a"),), gen("x", "r", "a", "i"))
    )


def test_the_equation_index_is_a_letter_also_in_a_larger_set():
    f = Formula(ref("nd", r="USA", a="a1"), ref("xscale", r="USA", aa="a1"))
    assert generalize(f, {"r": "USA", "a": "a1"}, SETS) == Formula(
        gen("nd", "r", "a"), gen("xscale", "r", "a", sets=("r", "aa"))
    )


def test_two_unlike_terms_stay_two_terms():
    s, p, q = ref("s", a="a1"), ref("p", a="a1"), ref("q", a="a1")
    rhs = add(Op("mul", (s, p)), Op("mul", (Op("sub", (Const(1.0), s)), q)))
    got = generalize(Formula(ref("y", a="a1"), rhs), {"a": "a1"}, SETS)
    assert isinstance(got.rhs, Op)
    assert got.rhs.kind == "add"
    assert got.rhs.args[0] == Op("mul", (gen("s", "a"), gen("p", "a")))


def test_a_sum_inside_a_power():
    rhs = Op("pow", (add(ref("x", i="i1"), ref("x", i="i2")), Const(2.0)))
    got = generalize(Formula(ref("y", a="a1"), rhs), {"a": "a1"}, SETS)
    assert got.rhs == Op("pow", (Sum((Bound("i", "i"),), gen("x", "i")), Const(2.0)))


def test_indices_that_move_together_share_a_letter():
    terms = [Op("mul", (ref("s", i=i), ref("x", i=i))) for i in SETS["i"]]
    got = generalize(Formula(ref("y", a="a1"), add(*terms)), {"a": "a1"}, SETS)
    assert got.rhs == Sum((Bound("i", "i"),), Op("mul", (gen("s", "i"), gen("x", "i"))))


def test_two_indices_give_a_double_sum():
    terms = [ref("x", a=a, i=i) for a in SETS["a"] for i in SETS["i"]]
    got = generalize(Formula(ref("y", r="USA"), add(*terms)), {"r": "USA"}, SETS)
    assert got.rhs == Sum((Bound("a", "a"), Bound("i", "i")), gen("x", "a", "i"))


def test_a_sum_over_the_smaller_set_that_the_labels_make():
    terms = [ref("xscale", aa=a) for a in SETS["a"]]
    got = generalize(Formula(ref("y", r="USA"), add(*terms)), {"r": "USA"}, SETS)
    assert got.rhs == Sum((Bound("a", "a"),), gen("xscale", "a", sets=("aa",)))


def test_a_letter_already_taken_gets_a_prime():
    rhs = add(ref("x", r="USA"), ref("x", r="ROW"))
    got = generalize(Formula(ref("y", r="USA"), rhs), {"r": "USA"}, SETS)
    assert got.rhs == Sum((Bound("r'", "r"),), gen("x", "r'", sets=("r",)))


def test_a_partial_sum_is_an_error():
    rhs = add(ref("x", a="a1"), ref("x", a="a2"))
    with pytest.raises(EquationError, match=r"x\[.*a1, a2.*\ba\b"):
        generalize(Formula(ref("y", r="USA"), rhs), {"r": "USA"}, SETS)


def test_a_label_of_its_own_stays():
    f = Formula(ref("y", r="USA"), ref("pa", r="USA", aa="hhd"))
    assert generalize(f, {"r": "USA"}, SETS).rhs == Ref(
        "pa", (Index("r", None, "r"), Index("aa", "hhd"))
    )


CHILDREN = {"r": ["USA"], "nest": ["top", "n1", "n2", "n3"], "par": ["top"]}


def children(labels):
    return lambda _where, _set, _cell: labels


def test_a_sum_over_the_cells_of_an_array_says_which():
    rhs = add(*(ref("p", nest=n) for n in ("n1", "n3")))
    f = Formula(ref("P", nest="top"), rhs)
    got = generalize(
        f, {"par": "top"}, CHILDREN, {"nest": "alpha"}, children(["n1", "n3"])
    )
    assert got.rhs == Sum((Bound("nest", "nest", "alpha"),), gen("p", "nest"))


def test_a_sum_that_misses_a_cell_of_the_array_is_an_error():
    f = Formula(ref("P", nest="top"), add(*(ref("p", nest=n) for n in ("n1", "n3"))))
    with pytest.raises(EquationError, match="alpha"):
        generalize(
            f, {"par": "top"}, CHILDREN, {"nest": "alpha"}, children(["n1", "n2", "n3"])
        )


def test_a_product_over_the_cells_of_an_array():
    terms = [Op("pow", (ref("p", nest=n), ref("alpha", nest=n))) for n in ("n1", "n2")]
    f = Formula(ref("P", nest="top"), Op("mul", tuple(terms)))
    got = generalize(
        f, {"par": "top"}, CHILDREN, {"nest": "alpha"}, children(["n1", "n2"])
    )
    body = Op("pow", (gen("p", "nest"), gen("alpha", "nest")))
    assert got.rhs == Sum((Bound("nest", "nest", "alpha"),), body, product=True)


def test_a_product_over_a_whole_set_has_to_be_asked_for():
    factors = Op("mul", (ref("x", a="a1"), ref("x", a="a2")))
    f = Formula(ref("y", r="USA"), factors)
    whole = {"r": ["USA"], "a": ["a1", "a2"]}
    assert isinstance(generalize(f, {"r": "USA"}, whole).rhs, Op)
    got = generalize(f, {"r": "USA"}, whole, products=True)
    assert got.rhs == Sum((Bound("a", "a"),), gen("x", "a"), product=True)


def test_two_factors_that_are_not_all_the_cells_stay_two_factors():
    f = Formula(
        ref("P", nest="top"), Op("mul", (ref("l", nest="n1"), ref("l", nest="top")))
    )
    got = generalize(
        f, {"par": "top"}, CHILDREN, {"nest": "alpha"}, children(["n1", "n2"])
    )
    assert isinstance(got.rhs, Op)
