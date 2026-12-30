"""RecordingModel: block rules run against arrays and leave a small expression tree."""

from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")

from pyomo.environ import value  # noqa: E402

from equilibria.family.recorder import (  # noqa: E402
    Node,
    RecordingModel,
    residual_terms,
)


def _rec():
    sets = {"r": ["A", "B"], "i": ["x", "y", "z"]}
    return RecordingModel(
        sets=sets,
        params={
            "share": (("r", "i"), np.array([[0.2, 0.0, 0.8], [0.5, 0.5, 0.0]])),
            "sigma": (("r",), np.array([0.5, 2.0])),
            "scale": ((), np.array(3.0)),
        },
        variables={
            "p": (("r",), np.array([1.1, 0.9])),
            "q": (("r", "i"), np.arange(1.0, 7.0).reshape(2, 3)),
            "t": ((), np.array(4.0)),
        },
    )


def _ces(m, r):
    e = 1.0 - value(m.sigma[r])
    return m.p[r] ** e == sum(
        m.share[r, i] * m.q[r, i] ** e for i in m.i if value(m.share[r, i]) > 0
    )


def test_sets_params_and_vars_look_like_pyomo():
    m = _rec()
    assert list(m.i) == ["x", "y", "z"]
    assert m.share["A", "z"] == 0.8 and m.sigma["B"] == 2.0 and m.scale == 3.0
    assert isinstance(m.q["B", "y"], Node) and isinstance(m.t, Node)
    assert value(m.q["B", "y"]) == 5.0  # build-time level, like Pyomo
    assert hasattr(m, "share") and not hasattr(m, "nope")


def test_residual_is_lhs_minus_rhs_as_signed_terms():
    m = _rec()
    res = _ces(m, "A")
    terms = residual_terms(res)
    # p**0.5 (+), 0.2*q_x**0.5 (-), 0.8*q_z**0.5 (-); q_y skipped by the rule's mask
    assert [s for s, _ in terms] == [1.0, -1.0, -1.0]
    assert res.evaluate() == pytest.approx(1.1**0.5 - 0.2 * 1.0**0.5 - 0.8 * 3.0**0.5)
    leaves = [t.var_leaves() for _, t in terms]
    assert leaves == [[("p", 0)], [("q", 0)], [("q", 2)]]


def test_long_sum_is_flat_and_linear_time():
    m = _rec()
    n = 50_000
    total = sum(m.t * float(k + 1) for k in range(n))
    assert total.op == "add" and len(total.args) == n


def test_zero_coefficients_vanish_like_the_nl_writer():
    m = _rec()
    res = (0.0 * m.p["A"] + m.q["A", "x"] * m.p["B"] * 0.0 + m.t**0.0 + m.p["B"]) == 0.0
    terms = residual_terms(res)
    consts = [t for _, t in terms if not isinstance(t, Node)]
    leaves = [t.var_leaves() for _, t in terms if isinstance(t, Node)]
    assert consts == [1.0] and leaves == [[("p", 1)]]


def test_cancelling_linear_terms_stay_structural():
    m = _rec()
    terms = residual_terms(m.t - m.t == m.p["A"])
    assert sum(len(t.var_leaves()) for _, t in terms if isinstance(t, Node)) == 3


def _toy_system():
    from equilibria.family.layout import VarLayout
    from equilibria.family.recorder import compile_family

    m = _rec()
    records = [(("A",), _ces(m, "A")), (("B",), _ces(m, "B"))]
    values = {v: np.asarray(m._vars[v][1], float) for v in m.var_domains}
    free = {v: np.ones(a.shape, bool) for v, a in values.items()}
    layout = VarLayout.from_state(m.sets, m.var_domains, values, free)
    from equilibria.family.core import FamilySystem

    fam = compile_family("eq_ces", records, layout)
    return records, layout, fam, FamilySystem.from_families([fam], layout)


def test_recorded_family_matches_closed_form():
    records, layout, fam, system = _toy_system()
    z = layout.free_values
    np.testing.assert_allclose(
        system.F(z), [res.evaluate() for _, res in records], rtol=1e-14
    )
    J = system.jac(z).toarray()
    names = layout.col_names
    col = {n: k for k, n in enumerate(names)}
    # Row A: e = 0.5, shares x=0.2, z=0.8 ; Row B: e = -1, shares x=0.5, y=0.5
    p, q = np.array([1.1, 0.9]), np.arange(1.0, 7.0).reshape(2, 3)
    want = np.zeros_like(J)
    want[0, col["p[A]"]] = 0.5 * p[0] ** -0.5
    want[0, col["q[A,x]"]] = -0.2 * 0.5 * q[0, 0] ** -0.5
    want[0, col["q[A,z]"]] = -0.8 * 0.5 * q[0, 2] ** -0.5
    want[1, col["p[B]"]] = -1.0 * p[1] ** -2.0
    want[1, col["q[B,x]"]] = -0.5 * -1.0 * q[1, 0] ** -2.0
    want[1, col["q[B,y]"]] = -0.5 * -1.0 * q[1, 1] ** -2.0
    np.testing.assert_allclose(J, want, rtol=1e-14)
    assert system.row_names == ["eq_ces[A]", "eq_ces[B]"]


def test_group_count_is_distinct_term_shapes():
    _, _, fam, _ = _toy_system()
    # p**e and share*q**e: two shapes, whatever the number of rows or terms per row
    assert len(fam.groups) == 2


def _layout_with_fixed_t(m, t_value):
    from equilibria.family.layout import VarLayout

    values = {v: np.asarray(m._vars[v][1], float).copy() for v in m.var_domains}
    values["t"] = np.array(t_value)
    free = {v: np.ones(a.shape, bool) for v, a in values.items()}
    free["t"] = np.array(False)
    return VarLayout.from_state(m.sets, m.var_domains, values, free)


def _pattern_cols(m, layout, rule):
    from equilibria.family.core import FamilySystem
    from equilibria.family.recorder import compile_family

    fam = compile_family("eq", [(("A",), rule(m))], layout)
    J = FamilySystem.from_families([fam], layout).jac(layout.free_values)
    names = layout.col_names
    return sorted(names[c] for c in J.col)


def test_fixed_zero_factor_drops_the_term_like_the_nl_writer():
    m = _rec()

    def rule(m):  # ytax-like: (instrument + 0) * price * quantity, plus an own term
        return m.p["A"] == (m.t + 0.0) * m.q["A", "x"] * m.q["A", "y"]

    assert _pattern_cols(m, _layout_with_fixed_t(m, 0.0), rule) == ["p[A]"]
    assert _pattern_cols(m, _layout_with_fixed_t(m, 0.1), rule) == [
        "p[A]",
        "q[A,x]",
        "q[A,y]",
    ]


def test_scalar_var_name_has_no_brackets():
    m = _rec()
    layout = _layout_with_fixed_t(m, 1.0)
    free_t = layout.__class__.from_state(
        layout.sets,
        layout.var_domains,
        {"p": np.ones(2), "q": np.ones((2, 3)), "t": np.array(1.0)},
        {"p": np.ones(2, bool), "q": np.ones((2, 3), bool), "t": np.array(True)},
    )
    assert "t" in free_t.col_names


def test_indexed_var_equals_scalar_var_flips_like_pyomo():
    # Pyomo: ScalarVar subclasses VarData, so `q[A,x] == t` dispatches to t.__eq__ first
    # and the body is t - q[A,x]. Expressions and other operand kinds keep their order.
    m = _rec()
    assert (m.q["A", "x"] == m.t).evaluate() == pytest.approx(4.0 - 1.0)
    assert (m.t == m.q["A", "x"]).evaluate() == pytest.approx(4.0 - 1.0)
    assert (m.q["A", "x"] * 1.0 + 0.0 == m.p["A"]).evaluate() == pytest.approx(
        1.0 - 1.1
    )
    assert (2.0 * m.q["A", "x"] == m.t).evaluate() == pytest.approx(2.0 - 4.0)


def test_mutable_param_is_a_live_leaf():
    m = RecordingModel(
        sets={"r": ["A", "B"]},
        params={"flag": (("r",), np.array([1.0, 0.0]), True), "k": ((), np.array(2.0))},
        variables={"p": (("r",), np.array([3.0, 4.0]))},
    )
    leaf = m.flag["A"]
    assert isinstance(leaf, Node) and value(leaf) == 1.0  # build-time value
    assert m.k == 2.0  # immutable: a folded float
    assert m.param_domains == {"flag": ("r",)}
    # var == mutable scalar-like param keeps its order (ParamData is not a VarData)
    assert (m.p["A"] == m.flag["A"]).evaluate() == pytest.approx(3.0 - 1.0)


def _pickled_ces():
    import pickle

    m = _rec()
    res = _ces(m, "A")
    return res, pickle.loads(pickle.dumps(res, protocol=5))


def test_pickled_residual_keeps_the_tree_and_its_value():
    res, back = _pickled_ces()
    assert repr(back.lhs) == repr(res.lhs)
    assert repr(back.rhs) == repr(res.rhs)
    assert back.evaluate() == res.evaluate()
    assert [(s, repr(t)) for s, t in residual_terms(back)] == [
        (s, repr(t)) for s, t in residual_terms(res)
    ]


def test_pickled_nodes_are_rebuilt_by_their_constructor():
    """No per-slot state (BUILD): the warm cache unpickles ~4M nodes, and calling the
    constructor is ~3x faster than setting each slot."""
    import pickle
    import pickletools

    x = Node("v", ("x", 0, 1.5, False))  # plain floats: numpy's dtype has its own BUILD
    res = x * 2.0 + x == 3.0
    ops = {op.name for op, _, _ in pickletools.genops(pickle.dumps(res, protocol=5))}
    assert "BUILD" not in ops


def _wide_term(n_regions):
    """One term with a sum over regions nested in another, like the savings price rule."""
    from equilibria.family.recorder import intrinsic, signature

    log, exp = intrinsic("log"), intrinsic("exp")
    rs = [f"r{k}" for k in range(n_regions)]
    rng = np.random.default_rng(0)
    m = RecordingModel(
        sets={"r": rs},
        params={"w": (("r",), rng.uniform(0.5, 1.5, n_regions))},
        variables={v: (("r",), rng.uniform(0.5, 1.5, n_regions)) for v in "pq"},
    )

    def share(r):
        # the literal child breaks the run: a table and single children in one sum
        total = sum(m.p[s] * m.q[s] for s in m.r) + m.p["r0"] ** 0.5 + 2.0
        return m.w[r] * m.p[r] * m.q[r] / total

    term = exp(sum(share(r) * log(m.p[r] / m.q[r]) for r in m.r)) * m.p["r0"]
    key, leaves, consts = signature(term)
    x = np.array([m._vars[v][1][k] for v, k in leaves])
    return term, key, x, np.array(consts)


@pytest.mark.parametrize("n_regions", [3, 7, 8, 12])
def test_template_equals_the_recorded_tree(n_regions):
    import jax

    from equilibria.family.recorder import template

    jax.config.update("jax_enable_x64", True)
    term, key, x, c = _wide_term(n_regions)
    fn = template(key)
    assert float(fn(x, c, -2.0)) == pytest.approx(-2.0 * term.evaluate(), rel=1e-13)
    # the derivative of every leaf, against central differences of the same tree
    grad = np.asarray(jax.grad(fn)(x, c, 1.0))
    h = 1e-6
    for k in range(0, len(x), max(1, len(x) // 40)):
        e = np.zeros_like(x)
        e[k] = h
        fd = float(fn(x + e, c, 1.0) - fn(x - e, c, 1.0)) / (2 * h)
        assert grad[k] == pytest.approx(fd, rel=1e-6, abs=1e-8)


def test_the_compiled_program_does_not_grow_with_the_sum():
    """Written out leaf by leaf, 50 regions took minutes and gigabytes to compile."""
    import jax

    from equilibria.family.recorder import template

    def count(jaxpr):
        n = len(jaxpr.eqns)
        for eqn in jaxpr.eqns:
            for v in eqn.params.values():
                for sub in v if isinstance(v, (tuple, list)) else (v,):
                    sub = getattr(sub, "jaxpr", sub)
                    n += count(sub) if hasattr(sub, "eqns") else 0
        return n

    def size(n_regions):
        _, key, x, c = _wide_term(n_regions)
        return count(jax.make_jaxpr(jax.grad(template(key)))(x, c, 1.0).jaxpr)

    assert len(_wide_term(20)[2]) > 4 * len(_wide_term(9)[2])
    assert size(20) == size(9)


def _conditional(x, y):
    """A rule with every conditional the recorder knows (Pyomo's names)."""
    import pyomo.environ as pyo

    inner = pyo.Expr_if(IF=x - y <= -1, THEN=y**2, ELSE=x * y)
    kink = pyo.Expr_if(IF=x - y >= 1, THEN=pyo.exp(-x), ELSE=inner)
    return kink + abs(y) + pyo.Expr_if(IF=x > 0, THEN=1, ELSE=0) * y


@pytest.mark.parametrize("point", [(3.0, 1.5), (1.0, 3.0), (1.5, 1.2), (-0.5, -1.0)])
def test_conditionals_give_pyomos_value_and_slope(point):
    import jax
    import pyomo.environ as pyo

    from equilibria.backends.family_backend import _recording_intrinsics
    from equilibria.family.recorder import signature, template

    m: Any = pyo.ConcreteModel()
    m.x, m.y = pyo.Var(initialize=point[0]), pyo.Var(initialize=point[1])
    expected = _conditional(m.x, m.y)
    # Pyomo has no symbolic derivative of Expr_if: central differences of its value
    slope = []
    for v in (m.x, m.y):
        at0, ends = pyo.value(v), []
        for h in (1e-6, -1e-6):
            v.set_value(at0 + h)
            ends.append(pyo.value(expected))
        v.set_value(at0)
        slope.append((ends[0] - ends[1]) / 2e-6)
    leaves = [Node("v", (n, 0, v, True)) for n, v in zip("xy", point, strict=True)]
    with _recording_intrinsics():
        node = _conditional(*leaves)
    assert node.evaluate() == pytest.approx(pyo.value(expected), rel=1e-14)
    key, order, consts = signature(node)
    at = np.array([point["xy".index(n)] for n, _ in order])
    f = template(key)
    assert float(f(at, np.array(consts), 1.0)) == pytest.approx(
        pyo.value(expected), rel=1e-14
    )
    g = np.asarray(jax.grad(lambda z: f(z, np.array(consts), 1.0))(at))
    for i, n in enumerate("xy"):
        assert sum(d for d, (v, _) in zip(g, order, strict=True) if v == n) == (
            pytest.approx(slope[i], rel=1e-8, abs=1e-8)
        )


def test_a_comparison_has_no_truth_value():
    x = Node("v", ("x", 0, 1.0, True))
    with pytest.raises(TypeError, match="Expr_if"):
        max(x, 0.0)


def test_a_condition_on_numbers_takes_its_branch():
    from equilibria.family.recorder import fold_zeros, if_

    x = Node("v", ("x", 0, 1.0, True))
    assert if_(IF=True, THEN=x, ELSE=0.0) is x
    lag = Node("v", ("lag", 0, 0.0, True))
    folded = fold_zeros(
        if_(IF=lag > 0, THEN=1.0, ELSE=x), lambda leaf: leaf[0] == "lag"
    )
    assert folded is x
