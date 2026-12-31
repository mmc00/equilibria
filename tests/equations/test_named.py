"""Numbers that remember their name (MAR-329): the pieces a formula is built from."""

import numpy as np
import pyomo.environ as pe

from equilibria.equations.named import (
    DescribingModel,
    Named,
    NamedDict,
    named_intrinsics,
)
from equilibria.equations.tree import (
    Bound,
    Const,
    Formula,
    Index,
    Op,
    Ref,
    Sum,
    evaluate,
)


def named(name, value, variable=False):
    return Named(Ref(name, ()), value, variable)


def test_value_keeps_the_name():
    share = Named(Ref("and_param", (Index("r", "USA"),)), 0.4, False)
    assert pe.value(share) is share
    assert share > 0.0
    assert share == 0.4
    assert float(share) == 0.4


def test_a_named_one_is_not_dropped():
    share, x = named("gx_param", 1.0), named("x", 2.0, True)
    assert (share * x).tree == Op("mul", (Ref("gx_param", ()), Ref("x", ())))
    assert (1.0 * x).tree == Ref("x", ())
    assert (x + 0.0).tree == Ref("x", ())
    assert (0.0 * x).tree == Const(0.0)


def test_equality_with_a_variable_is_a_formula():
    assert (named("x", 2.0, True) == 3.0) == Formula(Ref("x", ()), Const(3.0))


def test_python_sum_and_powers():
    x, y = named("x", 2.0, True), named("y", 3.0, True)
    total = sum([x, y]) ** (1.0 - named("s", 3.0))
    assert total.value == 5.0**-2.0
    assert total.tree.kind == "pow"
    assert total.tree.args[0] == Op("add", (Ref("x", ()), Ref("y", ())))


def test_a_named_dict_gives_named_values_and_the_default():
    d = NamedDict("sigmap", ("r", "a"), {("USA", "aMFG"): 0.5})
    assert float(d.get(("USA", "aMFG"), 1.0)) == 0.5
    missing = d.get(("USA", "aSER"), 1.0)
    assert missing.value == 1.0
    assert missing.tree == Ref("sigmap", (Index("r", "USA"), Index("a", "aSER")))
    assert ("USA", "aMFG") in d
    assert bool(d)


def test_the_model_gives_named_cells_at_the_levels():
    m = DescribingModel(
        {"r": ["USA", "ROW"]},
        {"share": (("r",), np.array([0.1, 0.9]))},
        {"x": (("r",), np.array([1.0, 2.0])), "walras": ((), np.array(0.0))},
        levels={"x": np.array([5.0, 6.0])},
    )
    assert list(m.r) == ["USA", "ROW"]
    assert m.share["ROW"].value == 0.9
    assert not m.share["ROW"].is_variable
    assert m.x["ROW"].value == 6.0
    assert m.x["ROW"].is_variable
    assert m.walras.tree == Ref("walras", ())
    assert not hasattr(m, "absent")


def test_logs_are_named_while_describing():
    x = named("x", 2.0, True)
    with named_intrinsics():
        row = pe.log(x)
    assert row.tree == Op("log", (Ref("x", ()),))
    assert row.value == np.log(2.0)


def test_evaluate_a_sum():
    body = Op("mul", (Const(2.0), Ref("x", (Index("a", None, "a"),))))

    def look(name, idx):
        return {"p": 1.0, "q": 2.0}[idx[0]]

    tree = Sum((Bound("a", "a"),), body)
    assert evaluate(tree, {}, look, {"a": ["p", "q"]}) == 6.0


def test_evaluate_the_cell_and_a_label():
    tree = Op(
        "sub",
        (Ref("x", (Index("a", None, "a"),)), Ref("x", (Index("a", "q"),))),
    )

    def look(name, idx):
        return {"p": 1.0, "q": 2.0}[idx[0]]

    assert evaluate(tree, {"a": "p"}, look, {}) == -1.0
