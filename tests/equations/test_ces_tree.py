"""The formulas of a nested CES tree are the equations it solves (MAR-329).

The tree of a dataset mixes its cases: one parent is additive, another is Leontief, and one
input can be under both. So the check adds the term of each parent in the form of its case.
"""

import itertools
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from equilibria.blocks.production import CESTree
from equilibria.core.sets import Set
from equilibria.equations import EquationError
from equilibria.equations.latex import to_latex
from equilibria.equations.models import ces_tree
from equilibria.equations.tree import Const, Op, Ref, Sum, refs
from equilibria.model import Model
from tests.equations.test_check_catches import wrong_formulas

NAMES: dict[str, Any] = {
    "quantity": "q", "price": "p", "index_price": "pind", "shifter": "lam",
    "node_set": "n", "parent_set": "m", "owner_set": "a", "alpha": "alpha",
    "sigma": "sigma", "additive": "add", "top": "top", "lower": -float("inf"),
}  # fmt: skip
NODES, PARENTS, OWNERS = ["t", "v", "x1", "x2", "x3"], ["t", "v"], ["a1", "a2"]


def tree(**values):
    return CESTree(name="Tree", **NAMES, values=values)


def model_of(block, nodes=NODES, parents=PARENTS):
    model = Model(name="tree")
    for name, elements in (("n", nodes), ("m", parents), ("a", OWNERS)):
        model.add_sets([Set(name=name, elements=elements)])
    model.add_block(block)
    return model


def mixed(sigma=((0.5, 0.0), (0.0, 0.7)), additive=(0, 1), top=(1, 0)):
    """``x2`` is under both parents; ``t`` and ``v`` are in different cases."""
    rng = np.random.default_rng(3)
    alpha = np.zeros((5, 2, 2))
    alpha[[1, 2, 3], 0] = rng.uniform(0.2, 0.6, (3, 2))
    alpha[[3, 4], 1] = rng.uniform(0.2, 0.6, (2, 2))
    alpha /= alpha.sum(0)
    names = ("q", "p", "lam", "pind")
    start = {n: rng.uniform(0.7, 1.4, (5 if n != "pind" else 2, 2)) for n in names}
    values = {
        "alpha": alpha, "sigma": np.array(sigma), "add": np.array(additive),
        "top": np.array(top),
    }  # fmt: skip
    return CESTree(name="Tree", **NAMES, values=values, start=start)


def test_the_demand_of_an_input():
    got = to_latex(ces_tree.describe(tree(), "ordinary")["e_q"])
    assert got == (
        r"\mathit{q}_{n,a} = \sum_{m} \mathit{alpha}_{n,m,a}\, \mathit{q}_{m,a}\, "
        r"\left(\mathit{lam}_{n,a}\, \mathit{lam}_{m,a}\right)"
        r"^{\mathit{sigma}_{m,a} - 1}\, "
        r"\left(\frac{\mathit{p}_{m,a}}{\mathit{p}_{n,a}}\right)^{\mathit{sigma}_{m,a}}"
    )


def test_the_price_of_a_nest():
    got = to_latex(ces_tree.describe(tree(), "ordinary")["e_p"])
    assert got == (
        r"\mathit{p}_{m,a}\, \mathit{lam}_{m,a} = \left(\sum_{n} "
        r"\mathit{alpha}_{n,m,a}\, {\mathit{p}_{n,a}}^{1 - \mathit{sigma}_{m,a}}\, "
        r"{\mathit{lam}_{n,a}}^{\mathit{sigma}_{m,a} - 1}\right)"
        r"^{\frac{1}{1 - \mathit{sigma}_{m,a}}}"
    )


def test_the_price_of_a_cobb_douglas_nest_is_a_product():
    assert r"\prod_{n}" in to_latex(ces_tree.describe(tree(), "unit")["e_p"])


TREES: dict[str, dict[str, Any]] = {
    "two cases by owner": {},
    "ordinary": {"sigma": ((0.5, 0.3), (0.4, 0.7)), "additive": (0, 0)},
    "zero": {"sigma": ((0.0, 0.0), (0.0, 0.0)), "additive": (0, 0)},
    "unit": {"sigma": ((1.0, 1.0), (1.0, 1.0)), "additive": (0, 0)},
    "additive": {"sigma": ((0.5, 0.3), (0.4, 0.7)), "additive": (1, 1)},
    "additive_zero": {"sigma": ((0.0, 0.0), (0.0, 0.0)), "additive": (1, 1)},
    "additive with 1": {"sigma": ((1.0, 0.3), (0.4, 1.0)), "additive": (1, 1)},
    "all top": {"sigma": ((0.5, 0.3), (0.4, 0.7)), "top": (1, 1)},
}


@pytest.mark.parametrize("which", list(TREES))
def test_formulas_equal_the_block(which):
    block = mixed(**TREES[which])
    gaps = ces_tree.check(block, model_of(block))
    assert {"e_q", "e_p"} <= set(gaps)
    assert all(gap < 1e-9 for gap in gaps.values()), gaps


# How many changes give the same number: with every elasticity 0, the elasticity of another
# cell, and in the additive demand any change of what is raised to it.
SAME_NUMBER = {"zero": 2, "additive_zero": 11}


def at_zero(tree):
    """``tree`` with every elasticity 0, and with no power to 0."""
    if isinstance(tree, Ref):
        return Const(0) if tree.name == "sigma" else tree
    if isinstance(tree, Sum):
        return replace(tree, body=at_zero(tree.body))
    if not isinstance(tree, Op):
        return tree
    args = tuple(at_zero(a) for a in tree.args)
    if args == (Const(0),) and tree.kind == "neg":
        return Const(0)
    if tree.kind == "pow" and args[1] == Const(0):
        return Const(1)
    if tree.kind in ("mul", "div") and args[1] == Const(1):
        return args[0]
    return replace(tree, args=args)


ORDER = ["ordinary", "additive", "zero", "unit", "additive_zero"]


@pytest.mark.parametrize("case", ORDER)
def test_every_wrong_formula_is_caught(case):
    block = mixed(**(TREES[case] | {"top": (1, 1)}))
    model = model_of(block)
    before = [ces_tree.describe(block, c) for c in ORDER[: ORDER.index(case)]]
    forms = {
        eq: f
        for eq, f in ces_tree.describe(block, case).items()
        if all(b.get(eq) != f for b in before)
    }
    names = {r for f in forms.values() for r in refs(f.lhs) + refs(f.rhs)}
    labels = {"n": "x1", "m": "t", "a": "a1"}
    wrong = [
        [(eq, w) for w in wrong_formulas(f, sorted(names, key=str), labels)]
        for eq, f in forms.items()
    ]
    tried, missed = 0, []
    for row in itertools.zip_longest(*wrong):
        one = dict(x for x in row if x)
        gaps = ces_tree.check(block, model, replace_formulas=one)
        tried += len(one)
        missed += [(eq, one[eq]) for eq in one if gaps[eq] < 1e-6]
    assert tried > 15
    assert len(missed) == SAME_NUMBER.get(case, 0), [to_latex(f) for _, f in missed]
    for eq, f in missed:  # each one is the same formula once the elasticities are 0
        assert at_zero(f.lhs) == at_zero(forms[eq].lhs)
        assert at_zero(f.rhs) == at_zero(forms[eq].rhs)


def test_a_tree_whose_parents_are_the_nodes():
    names = {
        k: v for k, v in NAMES.items() if k not in ("parent_set", "additive", "top")
    }
    block = CESTree(name="Tree", **names)
    got = to_latex(ces_tree.describe(block, "ordinary")["e_q"])
    assert r"\sum_{n'} \mathit{alpha}_{n,n',a}\, \mathit{q}_{n',a}" in got
    assert list(ces_tree.cases(block)) == ["ordinary", "zero", "unit"]


def test_a_tree_with_leaves_is_an_error():
    leaves: dict[str, Any] = {
        "leaf_set": "i", "leaf_alpha": "la", "leaf_quantity": "xa", "leaf_price": "pa",
        "leaf_coef": "co",
    }  # fmt: skip
    with pytest.raises(EquationError, match="leaves"):
        ces_tree.describe(CESTree(name="Demand", **NAMES, **leaves), "ordinary")
