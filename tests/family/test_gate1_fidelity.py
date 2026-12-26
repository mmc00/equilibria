"""Gate 1: the family backend reproduces Pyomo's rows, nnz, F and J (eq_pndeq/eq_pvaeq/eq_facty).

Calibrated point and a perturbed point (every primal times 1 + 0.05*U(-1,1), seed 0),
on gtap7_3x3, gtap7_10x7 and gtap7_15x10. The two negative tests prove the comparison
can fail: dropping one cell or nudging one parameter by 1e-9 must trip it.
"""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("pyomo.contrib.pynumero.interfaces.pyomo_nlp")

from equilibria.family.core import FamilySystem  # noqa: E402
from tests.family._data import DATASETS  # noqa: E402
from tests.family._oracle import assert_same, build_oracle, oracle  # noqa: E402


@pytest.mark.parametrize("point", ["calibrated", "perturbed"])
@pytest.mark.parametrize("dataset", DATASETS)
def test_matches_pyomo(dataset, point):
    o = oracle(dataset)
    layout, system = o.system()
    assert_same(system, layout, o, o.point(point))


ROWS, TERMS = 0, 1  # groups of a hand-written family: its row template, its terms


def _group(system, name, which):
    return next(f for f in system.families if f.name == name).groups[which]


def _with_terms(system, name, **changes):
    """``system`` with the term group of family ``name`` changed."""
    fams = []
    for f in system.families:
        if f.name == name:
            groups = list(f.groups)
            groups[TERMS] = dataclasses.replace(groups[TERMS], **changes)
            f = dataclasses.replace(f, groups=groups)
        fams.append(f)
    return FamilySystem(fams, n_cols=system.n_cols, fixed_values=system.fixed_values)


def test_drop_one_cell_fails():
    o = oracle("gtap7_3x3")
    layout, system = o.system()
    g = _group(system, "eq_facty", TERMS)
    broken = _with_terms(
        system,
        "eq_facty",
        rows=g.rows[1:],
        cols=g.cols[1:],
        args={k: v[1:] for k, v in g.args.items()},
    )
    with pytest.raises(AssertionError, match="pattern differs"):
        assert_same(broken, layout, o, o.point("calibrated"))


def test_perturbed_param_fails():
    o = oracle("gtap7_3x3")
    layout, system = o.system()
    g = _group(system, "eq_pndeq", TERMS)
    io = np.array(g.args["io"], copy=True)
    io[0] *= 1.0 + 1e-9
    broken = _with_terms(system, "eq_pndeq", args={**g.args, "io": io})
    with pytest.raises(AssertionError):
        assert_same(broken, layout, o, o.point("perturbed"))


def test_ces_exponent_is_exercised():
    # eq_pndeq is linear on these datasets (sigmand = 0); eq_pvaeq carries the CES power.
    o = oracle("gtap7_15x10")
    _, system = o.system()
    e = np.asarray(_group(system, "eq_pvaeq", ROWS).args["e"])
    assert (np.abs(e - 1.0) > 0.1).all() and (e < 0).any() and (e > 0).any()


def test_calibrated_point_is_order_independent():
    o = oracle("gtap7_3x3")
    x0 = o.point("calibrated")
    o.F_J(o.point("perturbed"))  # leaves the NLP at the perturbed point
    np.testing.assert_array_equal(o.point("calibrated"), x0)


def _fresh_oracle_with_nonunit_fixed(dataset):
    """Uncached oracle whose fixed cells (lambdaf, fixed pa) are moved off 1.0 in Pyomo."""
    rng = np.random.default_rng(1)

    def prepare(pm):
        for v in ("lambdaf", "pa"):
            comp = getattr(pm, v)
            for k in comp:
                if comp[k].fixed:
                    comp[k].fix(float(rng.uniform(0.8, 1.25)))

    return build_oracle(dataset, prepare=prepare)


def test_matches_pyomo_with_nonunit_fixed_cells():
    o = _fresh_oracle_with_nonunit_fixed("gtap7_3x3")
    layout, system = o.system()
    assert (np.abs(layout.fixed_values - 1.0) > 1e-3).sum() > 40
    assert_same(system, layout, o, o.point("perturbed"))


def test_wrong_fixed_values_fail():
    o = _fresh_oracle_with_nonunit_fixed("gtap7_3x3")
    layout, system = o.system()
    shuffled = FamilySystem(
        system.families, n_cols=system.n_cols, fixed_values=layout.fixed_values[::-1]
    )
    with pytest.raises(AssertionError):
        assert_same(shuffled, layout, o, o.point("calibrated"))
