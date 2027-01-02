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
from equilibria.equations.tree import Const, Formula, Index, Op, Ref, Sum, refs
from equilibria.gtap import ClosureConfig

OPPOSITE = {"add": "sub", "sub": "add", "mul": "div", "div": "mul"}
# "shifters" first: there every name of the ordinary formulas has its own value
ORDER = [
    "shifters", "ordinary", "unit", "infinite", "zero",
    "transformed", "sluggish", "specific",
    "cobb_douglas", "destinations", "no_margin",
]  # fmt: skip
# What to break, and how many changes of its ordinary form give the same number. eq_pxeq and
# eq_pndeq have their ordinary form only with no shifters: there lambdand and lambdaio are
# 1, so dividing by them, or by another cell of them, changes nothing. It is 1 + 2 changes
# of lambdand and 1 + 3 of lambdaio.
WHAT = {
    "production": 7, "eq_xaa_activity": 0, "supply": 0, "factors": 0, "closure": 0,
    "demand": 0, "trade": 0,
}  # fmt: skip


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
        if tree.kind in OPPOSITE and Const(1e-12) not in tree.args:  # too small to see
            yield replace(tree, kind=OPPOSITE[tree.kind])
        for n, a in enumerate(tree.args):
            for new in changed(a, names, labels):
                yield replace(tree, args=(*tree.args[:n], new, *tree.args[n + 1 :]))


def wrong_formulas(formula, names, labels):
    for lhs in changed(formula.lhs, names, labels):
        yield Formula(lhs, formula.rhs)
    for rhs in changed(formula.rhs, names, labels):
        yield Formula(formula.lhs, rhs)


def with_shifters(elasticity):
    """The sample with shifters and every elasticity of substitution equal to a number."""
    params = gtap7.sample("shifters")
    el = params.elasticities
    for name in ("sigmap", "sigmand", "sigmav", "sigmas"):
        setattr(el, name, dict.fromkeys(getattr(el, name), elasticity))
    return params


def unit_with_shifters():
    return with_shifters(1.0)


def described(what, case):
    """The forms as the check reads them: eq_xaa_activity takes its share from another
    array when there are shifters, and here there always are."""
    forms = gtap7.describe(what, case)
    return {
        eq: gtap7._renamed(f, {"p_io": "io_param"}) if eq == "eq_xaa_activity" else f
        for eq, f in forms.items()
    }


def new_forms(what, case):
    """The forms of ``case`` that no case before it in ORDER has."""
    before = [described(what, c) for c in ORDER[: ORDER.index(case)]]
    return {
        eq: f
        for eq, f in described(what, case).items()
        if all(b.get(eq) != f for b in before)
    }


@pytest.mark.parametrize(
    ("what", "case"), [(w, c) for w in WHAT for c in ORDER if new_forms(w, c)]
)
def test_every_wrong_formula_is_caught(what, case):
    same = {"unit": 1.0, "zero": 0.0}
    params = with_shifters(same[case]) if case in same else gtap7.sample(case)
    s = params.sets
    labels = {"r": s.r[0], "a": s.a[0], "i": s.i[0], "f": s.f[0]}
    labels |= {"rp": s.r[0], "aa": s.a[0], "m": s.i[0]}
    names = {
        r
        for form in described(what, case).values()
        for r in refs(form.lhs) + refs(form.rhs)
        if r.name not in ("w", "w1", "w2", "c")
    }
    queues = [
        [(eq, w) for w in wrong_formulas(form, sorted(names, key=str), labels)]
        for eq, form in new_forms(what, case).items()
    ]
    alone = {("factors", "specific"): "eq_pfeq", ("trade", "no_margin"): "eq_ptmg"}
    asked = alone.get((what, case), what)
    missed, tried = [], 0
    for row in itertools.zip_longest(*queues):
        wrong = dict(x for x in row if x)
        gaps = gtap7.check(asked, params, replace_formulas=wrong)
        tried += len(wrong)
        missed += [to_latex(wrong[eq]) for eq in wrong if gaps[eq] < 1e-6]
    fewest = {"production": 50}.get(what, 5)
    assert tried > (1 if case == "no_margin" else fewest)  # ptmg = pnum, only
    same_number = WHAT[what] if case == "ordinary" else 0
    assert len(missed) == same_number, "\n".join(missed)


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
    assert notes["eq_pndeq"] == ["an elasticity equal to 1 is solved as 1.01"]
    assert notes["eq_pvaeq"] == ["an elasticity equal to 1 is solved as 1.01"]
    assert notes["eq_x"] == []
