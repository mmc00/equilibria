"""The check of the printed formulas fails on every wrong formula (MAR-329).

Each formula of each case is changed in one place: a name for another with the same
indices, an index for one label of its set, or an operation for its opposite. The check has
to see all of them, in data where the elasticities and the shifters differ by cell.
"""

import itertools
from dataclasses import replace

import pytest

from equilibria.equations import EquationError, show
from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7
from equilibria.equations.tree import Formula, Index, Op, Ref, Sum, refs
from equilibria.gtap import ClosureConfig

OPPOSITE = {"add": "sub", "sub": "add", "mul": "div", "div": "mul"}
# "shifters" first: there every name of the ordinary formulas has its own value
ORDER = ["shifters", "ordinary", "unit", "infinite"]


def changed(tree, names, labels):
    """Every tree that differs from ``tree`` in one place."""
    if isinstance(tree, Ref):
        for other in names:
            if other.name != tree.name and other.index == tree.index:
                yield replace(tree, name=other.name)
        for n, i in enumerate(tree.index):
            if i.letter in labels and tree.name != "c":  # c is 0 with base prices of 1
                one = Index(i.set, labels[i.letter])
                yield replace(tree, index=(*tree.index[:n], one, *tree.index[n + 1 :]))
    elif isinstance(tree, Sum):
        for body in changed(tree.body, names, labels):
            yield replace(tree, body=body)
    elif isinstance(tree, Op):
        if tree.kind in OPPOSITE:
            yield replace(tree, kind=OPPOSITE[tree.kind])
        for n, a in enumerate(tree.args):
            for new in changed(a, names, labels):
                yield replace(tree, args=(*tree.args[:n], new, *tree.args[n + 1 :]))


def wrong_formulas(formula, names, labels):
    for lhs in changed(formula.lhs, names, labels):
        yield Formula(lhs, formula.rhs)
    for rhs in changed(formula.rhs, names, labels):
        yield Formula(formula.lhs, rhs)


def unit_with_shifters():
    params = gtap7.sample("shifters")
    el = params.elasticities
    for name in ("sigmap", "sigmand", "sigmav", "sigmas"):
        setattr(el, name, dict.fromkeys(getattr(el, name), 1.0))
    return params


def new_forms(case):
    """The forms of ``case`` that no case before it in ORDER has."""
    before = [gtap7.describe("production", c) for c in ORDER[: ORDER.index(case)]]
    forms = gtap7.describe("production", case)
    return {eq: f for eq, f in forms.items() if all(b[eq] != f for b in before)}


@pytest.mark.parametrize("case", ORDER)
def test_every_wrong_formula_is_caught(case):
    params = unit_with_shifters() if case == "unit" else gtap7.sample(case)
    s = params.sets
    labels = {"r": s.r[0], "a": s.a[0], "i": s.i[0], "f": s.f[0]}
    names = {
        r
        for form in gtap7.describe("production", case).values()
        for r in refs(form.lhs) + refs(form.rhs)
        if r.name not in ("w", "w1", "w2", "c")
    }
    queues = [
        [(eq, w) for w in wrong_formulas(form, sorted(names, key=str), labels)]
        for eq, form in new_forms(case).items()
    ]
    missed, tried = [], 0
    for row in itertools.zip_longest(*queues):
        wrong = dict(x for x in row if x)
        gaps = gtap7.check("production", params, replace_formulas=wrong)
        tried += len(wrong)
        missed += [to_latex(wrong[eq]) for eq in wrong if gaps[eq] < 1e-6]
    assert tried > 50
    # eq_pxeq and eq_pndeq have their ordinary form only with no shifters: there lambdand and
    # lambdaio are 1, so dividing by them, or by another cell of them, is the same number.
    # It is 1 + 2 changes of lambdand and 1 + 3 of lambdaio.
    same_number = 7 if case == "ordinary" else 0
    assert len(missed) == same_number, missed


def test_unit_elasticities_with_shifters():
    gaps = gtap7.check("production", unit_with_shifters())
    assert all(gap < 1e-9 for gap in gaps.values())


def test_an_equation_the_data_does_not_have_is_not_a_pass():
    gams = ClosureConfig.gtap_default(unit_sigma="gams")
    with pytest.raises(EquationError, match="eq_xs: no cell"):
        gtap7.check("production", gtap7.sample("unit"), gams)


def test_the_1_01_closure_says_what_it_does_at_1():
    gams = ClosureConfig.gtap_default(unit_sigma="gams")
    notes = {e.name: e.notes for e in show("gtap7:production", closure=gams).equations}
    assert notes["eq_xs"] == [
        "with an elasticity equal to 1 the equation is not written"
    ]
    assert notes["eq_pndeq"][0] == "an elasticity equal to 1 is solved as 1.01"
    assert notes["eq_pvaeq"] == ["an elasticity equal to 1 is solved as 1.01"]
    assert notes["eq_x"] == []


def test_the_elasticity_among_inputs_says_where_it_comes_from():
    notes = {e.name: e.notes for e in show("gtap7:production").equations}
    assert notes["eq_pndeq"] == [
        "sigmand takes the value of sigmap (ESUBT) when the data is loaded from HAR "
        "files: ESUBC is not read"
    ]
